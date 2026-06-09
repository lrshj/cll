import torch
import torch.nn.functional as functional

from amr_cil.data.types import SignalBatch
from amr_cil.memory.reservoir import ReplayItem, ReservoirMemory
from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.experience_replay import items_to_batch
from amr_cil.methods.finetune import targets_to_head_positions
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


class DERPP(ContinualMethod):
    capabilities = MethodCapabilities(
        families=frozenset({"replay", "distillation"}),
        uses_memory=True,
        stores_logits=True,
    )

    def __init__(
        self,
        capacity: int,
        replay_batch_size: int,
        alpha: float,
        beta: float,
        seed: int,
    ) -> None:
        if replay_batch_size <= 0:
            raise ValueError("replay_batch_size must be positive")
        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        self.memory = ReservoirMemory(capacity, seed)
        self.replay_batch_size = replay_batch_size
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def prepare_batch(self, current_batch: SignalBatch, **context) -> PreparedBatch:
        model = context["model"]
        current_logits = model(current_batch.iq).detach().cpu()
        current_class_ids = model.active_class_ids()
        items = self.memory.sample_grouped(
            self.replay_batch_size,
            key=lambda item: item.logit_class_ids,
        )
        if not items:
            return PreparedBatch(
                current=current_batch,
                current_logits_to_store=current_logits,
                current_logit_class_ids=current_class_ids,
            )
        logit_class_ids = items[0].logit_class_ids
        if logit_class_ids is None or any(item.logits is None for item in items):
            raise ValueError("DER++ replay items must contain logits and class ids")
        return PreparedBatch(
            current=current_batch,
            replay=items_to_batch(items, current_batch.iq.device),
            replay_logits=torch.stack([item.logits for item in items]).to(
                current_batch.iq.device
            ),
            replay_logit_class_ids=logit_class_ids,
            current_logits_to_store=current_logits,
            current_logit_class_ids=current_class_ids,
        )

    def compute_loss(self, prepared_batch: PreparedBatch, **context) -> LossResult:
        model = context["model"]
        current_output = model(prepared_batch.current.iq)
        current_targets = targets_to_head_positions(
            prepared_batch.current.targets,
            model.active_class_ids(),
        )
        current_ce = functional.cross_entropy(current_output, current_targets)
        replay_ce = current_ce.new_zeros(())
        logit_mse = current_ce.new_zeros(())
        if prepared_batch.replay is not None:
            replay_output = model(prepared_batch.replay.iq)
            replay_targets = targets_to_head_positions(
                prepared_batch.replay.targets,
                model.active_class_ids(),
            )
            replay_ce = functional.cross_entropy(replay_output, replay_targets)
            positions = tuple(
                model.active_class_ids().index(class_id)
                for class_id in prepared_batch.replay_logit_class_ids
            )
            logit_mse = functional.mse_loss(
                replay_output[:, positions],
                prepared_batch.replay_logits,
            )
        total = current_ce + self.beta * replay_ce + self.alpha * logit_mse
        return LossResult(
            total=total,
            components={
                "current_ce": current_ce,
                "replay_ce": replay_ce,
                "logit_mse": logit_mse,
            },
        )

    def after_update(self, prepared_batch: PreparedBatch, **context) -> None:
        if (
            prepared_batch.current_logits_to_store is None
            or prepared_batch.current_logit_class_ids is None
        ):
            raise ValueError("DER++ requires logits captured before the optimizer update")
        for iq, target, snr, sample_id, logits in zip(
            prepared_batch.current.iq,
            prepared_batch.current.targets,
            prepared_batch.current.snrs,
            prepared_batch.current.sample_ids,
            prepared_batch.current_logits_to_store,
        ):
            self.memory.add(
                ReplayItem(
                    iq=iq.detach().cpu().clone(),
                    target=int(target),
                    snr=float(snr),
                    sample_id=int(sample_id),
                    logits=logits.detach().cpu().clone(),
                    logit_class_ids=prepared_batch.current_logit_class_ids,
                )
            )

    def state_dict(self) -> dict:
        return {"memory": self.memory.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.memory.load_state_dict(state["memory"])
