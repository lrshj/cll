import torch
import torch.nn.functional as functional

from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


def targets_to_head_positions(
    targets: torch.Tensor,
    class_ids: tuple[int, ...],
) -> torch.Tensor:
    """Map global dataset labels to positions in an ordered classifier head."""

    mapping = {class_id: position for position, class_id in enumerate(class_ids)}
    missing = sorted({int(target) for target in targets.tolist()} - set(mapping))
    if missing:
        raise ValueError(f"target classes are not active in classifier head: {missing}")
    return torch.tensor(
        [mapping[int(target)] for target in targets.tolist()],
        dtype=torch.long,
        device=targets.device,
    )


class FineTune(ContinualMethod):
    capabilities = MethodCapabilities(families=frozenset({"baseline"}))

    def compute_loss(self, prepared_batch: PreparedBatch, **context) -> LossResult:
        model = context["model"]
        logits = model(prepared_batch.current.iq)
        targets = targets_to_head_positions(
            prepared_batch.current.targets,
            model.active_class_ids(),
        )
        current_ce = functional.cross_entropy(logits, targets)
        return LossResult(total=current_ce, components={"current_ce": current_ce})
