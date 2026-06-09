import torch

from amr_cil.data.types import SignalBatch
from amr_cil.methods.lwf import LwF, distillation_kl
from amr_cil.methods.types import PreparedBatch


class IdentityModel(torch.nn.Module):
    def forward(self, inputs):
        return inputs

    def active_class_ids(self):
        return (0, 1, 2)


def test_distillation_kl_is_zero_for_identical_logits():
    logits = torch.tensor([[1.0, 2.0]])

    assert torch.isclose(
        distillation_kl(logits, logits, temperature=2.0),
        torch.tensor(0.0),
        atol=1e-6,
    )


def test_lwf_distills_only_classes_seen_when_teacher_was_saved():
    model = IdentityModel()
    method = LwF(alpha=1.0, temperature=2.0)
    method.after_task(model=model, seen_class_ids=(0, 1))
    batch = SignalBatch(
        iq=torch.tensor([[1.0, 2.0, 100.0]]),
        targets=torch.tensor([2]),
        snrs=torch.tensor([0.0]),
        sample_ids=torch.tensor([1]),
    )

    result = method.compute_loss(PreparedBatch(current=batch), model=model)

    assert torch.isclose(
        result.components["distillation"],
        torch.tensor(0.0),
        atol=1e-6,
    )
    assert method.old_class_ids == (0, 1)
