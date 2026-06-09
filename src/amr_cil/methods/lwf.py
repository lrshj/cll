from copy import deepcopy

import torch
import torch.nn.functional as functional

from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.finetune import targets_to_head_positions
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student = functional.log_softmax(student_logits / temperature, dim=1)
    teacher = functional.softmax(teacher_logits / temperature, dim=1)
    return (
        functional.kl_div(student, teacher, reduction="batchmean")
        * temperature**2
    )


class LwF(ContinualMethod):
    capabilities = MethodCapabilities(
        families=frozenset({"distillation"}),
        needs_old_model=True,
    )

    def __init__(self, alpha: float, temperature: float) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.alpha = alpha
        self.temperature = temperature
        self.old_model = None
        self.old_class_ids: tuple[int, ...] = ()

    def compute_loss(self, prepared_batch: PreparedBatch, **context) -> LossResult:
        model = context["model"]
        logits = model(prepared_batch.current.iq)
        targets = targets_to_head_positions(
            prepared_batch.current.targets,
            model.active_class_ids(),
        )
        current_ce = functional.cross_entropy(logits, targets)
        distillation = current_ce.new_zeros(())
        if self.old_model is not None:
            self.old_model.to(prepared_batch.current.iq.device)
            with torch.no_grad():
                teacher_logits = self.old_model(prepared_batch.current.iq)
            student_positions = tuple(
                model.active_class_ids().index(class_id)
                for class_id in self.old_class_ids
            )
            teacher_positions = tuple(
                self.old_model.active_class_ids().index(class_id)
                for class_id in self.old_class_ids
            )
            distillation = distillation_kl(
                logits[:, student_positions],
                teacher_logits[:, teacher_positions],
                self.temperature,
            )
        return LossResult(
            total=current_ce + self.alpha * distillation,
            components={
                "current_ce": current_ce,
                "distillation": distillation,
            },
        )

    def after_task(self, **context) -> None:
        self.old_model = deepcopy(context["model"]).eval()
        for parameter in self.old_model.parameters():
            parameter.requires_grad_(False)
        self.old_class_ids = tuple(context["seen_class_ids"])

    def state_dict(self) -> dict:
        return {
            "old_model": deepcopy(self.old_model),
            "old_class_ids": self.old_class_ids,
        }

    def load_state_dict(self, state: dict) -> None:
        self.old_model = state["old_model"]
        self.old_class_ids = tuple(state["old_class_ids"])
