import torch
import torch.nn.functional as functional

from amr_cil.engine.trainer import to_signal_batch
from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.finetune import targets_to_head_positions
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


class EWC(ContinualMethod):
    capabilities = MethodCapabilities(families=frozenset({"regularization"}))

    def __init__(self, lambda_ewc: float) -> None:
        if lambda_ewc < 0:
            raise ValueError("lambda_ewc must be non-negative")
        self.lambda_ewc = lambda_ewc
        self.previous_parameters: dict[str, torch.Tensor] = {}
        self.fisher: dict[str, torch.Tensor] = {}

    def parameter_penalty(self, model) -> torch.Tensor:
        zero = next(model.parameters()).new_zeros(())
        penalties = []
        for name, parameter in model.named_parameters():
            if name not in self.previous_parameters:
                continue
            previous = self.previous_parameters[name].to(parameter.device)
            fisher = self.fisher[name].to(parameter.device)
            if parameter.shape == previous.shape:
                overlap = parameter
            elif (
                parameter.ndim == previous.ndim
                and parameter.shape[1:] == previous.shape[1:]
                and parameter.shape[0] >= previous.shape[0]
            ):
                overlap = parameter[: previous.shape[0]]
            else:
                raise ValueError(f"unsupported expanded parameter shape for {name}")
            penalties.append((fisher * (overlap - previous).pow(2)).sum())
        return sum(penalties, zero)

    def compute_loss(self, prepared_batch: PreparedBatch, **context) -> LossResult:
        model = context["model"]
        logits = model(prepared_batch.current.iq)
        targets = targets_to_head_positions(
            prepared_batch.current.targets,
            model.active_class_ids(),
        )
        current_ce = functional.cross_entropy(logits, targets)
        penalty = self.parameter_penalty(model)
        return LossResult(
            total=current_ce + self.lambda_ewc * penalty,
            components={"current_ce": current_ce, "ewc_penalty": penalty},
        )

    def consolidate(self, model, loader, device) -> None:
        fisher = {
            name: torch.zeros_like(parameter)
            for name, parameter in model.named_parameters()
        }
        model.eval()
        batches = 0
        for raw_batch in loader:
            batch = to_signal_batch(raw_batch, device)
            model.zero_grad(set_to_none=True)
            logits = model(batch.iq)
            targets = targets_to_head_positions(
                batch.targets,
                model.active_class_ids(),
            )
            functional.cross_entropy(logits, targets).backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    fisher[name] += parameter.grad.detach().pow(2)
            batches += 1
        if batches == 0:
            raise ValueError("EWC consolidation loader must not be empty")
        self.fisher = {
            name: value.div(batches).detach().clone()
            for name, value in fisher.items()
        }
        self.previous_parameters = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

    def after_task(self, **context) -> None:
        self.consolidate(
            context["model"],
            context["current_train_loader"],
            context["device"],
        )

    def state_dict(self) -> dict:
        return {
            "previous_parameters": self.previous_parameters,
            "fisher": self.fisher,
        }

    def load_state_dict(self, state: dict) -> None:
        self.previous_parameters = state["previous_parameters"]
        self.fisher = state["fisher"]
