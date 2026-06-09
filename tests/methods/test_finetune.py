import pytest
import torch

from amr_cil.data.types import SignalBatch
from amr_cil.methods.finetune import FineTune, targets_to_head_positions
from amr_cil.methods.types import PreparedBatch


class IdentityModel(torch.nn.Module):
    def forward(self, inputs):
        return inputs

    def active_class_ids(self):
        return (7, 1)


def make_batch() -> SignalBatch:
    return SignalBatch(
        iq=torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        targets=torch.tensor([7, 1]),
        snrs=torch.zeros(2),
        sample_ids=torch.arange(2),
    )


def test_targets_map_from_global_ids_to_head_positions():
    positions = targets_to_head_positions(torch.tensor([8, 7, 1]), (7, 1, 8))

    assert positions.tolist() == [2, 0, 1]


def test_targets_reject_class_missing_from_head():
    with pytest.raises(ValueError, match="not active"):
        targets_to_head_positions(torch.tensor([7, 8]), (7, 1))


def test_finetune_computes_current_cross_entropy():
    method = FineTune()

    result = method.compute_loss(
        PreparedBatch(current=make_batch()),
        model=IdentityModel(),
    )

    assert result.total.item() < 0.1
    assert set(result.components) == {"current_ce"}


def test_default_prepare_batch_keeps_current_batch():
    method = FineTune()
    current = make_batch()

    prepared = method.prepare_batch(current)

    assert prepared.current is current
    assert prepared.replay is None
