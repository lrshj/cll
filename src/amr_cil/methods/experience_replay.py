import torch
import torch.nn.functional as functional

from amr_cil.data.types import SignalBatch
from amr_cil.memory.reservoir import ReplayItem, ReservoirMemory
from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.finetune import targets_to_head_positions
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


def items_to_batch(items: list[ReplayItem], device: torch.device) -> SignalBatch:
    if not items:
        raise ValueError("cannot create replay batch from no items")
    return SignalBatch(
        iq=torch.stack([item.iq for item in items]).to(device),
        targets=torch.tensor([item.target for item in items], device=device),
        snrs=torch.tensor([item.snr for item in items], device=device),
        sample_ids=torch.tensor([item.sample_id for item in items], device=device),
    )


class ExperienceReplay(ContinualMethod):
    capabilities = MethodCapabilities(
        families=frozenset({"replay"}),
        uses_memory=True,
    )

    def __init__(
        self,
        capacity: int,
        replay_batch_size: int,
        replay_weight: float,
        seed: int,
    ) -> None:
        if replay_batch_size <= 0:
            raise ValueError("replay_batch_size must be positive")
        if replay_weight < 0:
            raise ValueError("replay_weight must be non-negative")
        self.memory = ReservoirMemory(capacity, seed)
        self.replay_batch_size = replay_batch_size
        self.replay_weight = replay_weight

    def prepare_batch(self, current_batch: SignalBatch, **context) -> PreparedBatch:
        items = self.memory.sample(self.replay_batch_size)
        replay = items_to_batch(items, current_batch.iq.device) if items else None
        return PreparedBatch(current=current_batch, replay=replay)

    def compute_loss(self, prepared_batch: PreparedBatch, **context) -> LossResult:
        model = context["model"]
        current_logits = model(prepared_batch.current.iq)
        current_targets = targets_to_head_positions(
            prepared_batch.current.targets,
            model.active_class_ids(),
        )
        current_ce = functional.cross_entropy(current_logits, current_targets)
        replay_ce = current_ce.new_zeros(())
        if prepared_batch.replay is not None:
            replay_logits = model(prepared_batch.replay.iq)
            replay_targets = targets_to_head_positions(
                prepared_batch.replay.targets,
                model.active_class_ids(),
            )
            replay_ce = functional.cross_entropy(replay_logits, replay_targets)
        total = current_ce + self.replay_weight * replay_ce
        return LossResult(
            total=total,
            components={"current_ce": current_ce, "replay_ce": replay_ce},
        )

    def add_batch_to_memory(self, batch: SignalBatch) -> None:
        for iq, target, snr, sample_id in zip(
            batch.iq,
            batch.targets,
            batch.snrs,
            batch.sample_ids,
        ):
            self.memory.add(
                ReplayItem(
                    iq=iq.detach().cpu().clone(),
                    target=int(target),
                    snr=float(snr),
                    sample_id=int(sample_id),
                )
            )

    def after_update(self, prepared_batch: PreparedBatch, **context) -> None:
        self.add_batch_to_memory(prepared_batch.current)

    def state_dict(self) -> dict:
        return {"memory": self.memory.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.memory.load_state_dict(state["memory"])
