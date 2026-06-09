from dataclasses import dataclass

import torch

from amr_cil.data.types import SignalBatch


@dataclass(frozen=True)
class MethodCapabilities:
    families: frozenset[str]
    uses_memory: bool = False
    stores_logits: bool = False
    needs_old_model: bool = False
    modifies_gradients: bool = False
    modifies_architecture: bool = False
    can_access_seen_training_data: bool = False


@dataclass
class PreparedBatch:
    current: SignalBatch
    replay: SignalBatch | None = None
    replay_logits: torch.Tensor | None = None
    replay_logit_class_ids: tuple[int, ...] | None = None
    current_logits_to_store: torch.Tensor | None = None
    current_logit_class_ids: tuple[int, ...] | None = None


@dataclass
class LossResult:
    total: torch.Tensor
    components: dict[str, torch.Tensor]
