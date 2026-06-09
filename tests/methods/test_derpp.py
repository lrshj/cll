import torch

from amr_cil.data.types import SignalBatch
from amr_cil.methods.derpp import DERPP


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


def test_derpp_reports_three_loss_components():
    model = IdentityModel()
    method = DERPP(
        capacity=10,
        replay_batch_size=1,
        alpha=0.5,
        beta=1.0,
        seed=42,
    )
    old = make_batch([[2.0, 0.0]], [0], [1])
    old_prepared = method.prepare_batch(old, model=model)
    method.after_update(old_prepared)
    current = make_batch([[0.0, 2.0]], [1], [2])

    prepared = method.prepare_batch(current, model=model)
    result = method.compute_loss(prepared, model=model)

    assert set(result.components) == {"current_ce", "replay_ce", "logit_mse"}
    assert result.components["logit_mse"].item() == 0.0


def test_derpp_stores_logits_computed_before_optimizer_update():
    model = torch.nn.Linear(2, 2, bias=False)
    model.active_class_ids = lambda: (0, 1)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    method = DERPP(10, 1, alpha=0.5, beta=1.0, seed=42)
    current = make_batch([[2.0, 1.0]], [0], [5])
    prepared = method.prepare_batch(current, model=model)
    expected = prepared.current_logits_to_store.clone()
    with torch.no_grad():
        model.weight.zero_()

    method.after_update(prepared)

    assert torch.equal(method.memory.items[0].logits, expected[0])


def test_derpp_groups_replay_items_by_historical_logit_class_ids():
    model = IdentityModel()
    method = DERPP(10, 10, alpha=0.5, beta=1.0, seed=42)
    first = method.prepare_batch(make_batch([[2.0, 0.0]], [0], [1]), model=model)
    method.after_update(first)
    model.active_class_ids = lambda: (0, 1, 2)
    model.forward = lambda inputs: torch.cat(
        [inputs, torch.zeros((len(inputs), 1))], dim=1
    )
    second = method.prepare_batch(make_batch([[0.0, 2.0]], [1], [2]), model=model)
    method.after_update(second)

    prepared = method.prepare_batch(make_batch([[1.0, 1.0]], [0], [3]), model=model)

    assert prepared.replay is not None
    assert len(prepared.replay.targets) == 1
    assert prepared.replay_logits.shape[1] in {2, 3}
