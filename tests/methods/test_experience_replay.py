import torch

from amr_cil.data.types import SignalBatch
from amr_cil.methods.experience_replay import ExperienceReplay


class IdentityModel(torch.nn.Module):
    def forward(self, inputs):
        return inputs

    def active_class_ids(self):
        return (0, 1)


def make_batch(iq, targets, sample_ids) -> SignalBatch:
    return SignalBatch(
        iq=torch.tensor(iq, dtype=torch.float32),
        targets=torch.tensor(targets),
        snrs=torch.zeros(len(targets)),
        sample_ids=torch.tensor(sample_ids),
    )


def test_er_prepares_replay_and_reports_two_losses():
    method = ExperienceReplay(
        capacity=10,
        replay_batch_size=1,
        replay_weight=1.0,
        seed=42,
    )
    old = make_batch([[3.0, 0.0]], [0], [1])
    current = make_batch([[0.0, 3.0]], [1], [2])
    method.add_batch_to_memory(old)

    prepared = method.prepare_batch(current)
    result = method.compute_loss(prepared, model=IdentityModel())

    assert prepared.replay is not None
    assert prepared.replay.targets.tolist() == [0]
    assert set(result.components) == {"current_ce", "replay_ce"}
    assert result.total.item() < 0.2


def test_er_after_update_adds_current_samples_only_once():
    method = ExperienceReplay(
        capacity=10,
        replay_batch_size=1,
        replay_weight=1.0,
        seed=42,
    )
    current = make_batch([[3.0, 0.0]], [0], [5])
    prepared = method.prepare_batch(current)

    method.after_update(prepared)
    method.after_update(prepared)

    assert len(method.memory) == 1
    assert method.memory.seen == 1
