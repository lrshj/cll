import torch
from torch.utils.data import DataLoader, TensorDataset

from amr_cil.engine.evaluator import evaluate
from amr_cil.engine.trainer import train_epoch
from amr_cil.methods.finetune import FineTune


class LinearWithClassIds(torch.nn.Linear):
    def active_class_ids(self):
        return (0, 1)


def make_loader(shuffle=False):
    return DataLoader(
        TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0, 1]),
            torch.tensor([-6.0, 6.0]),
            torch.arange(2),
        ),
        batch_size=2,
        shuffle=shuffle,
    )


def test_train_epoch_updates_model_parameters():
    model = LinearWithClassIds(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model.weight.detach().clone()

    metrics = train_epoch(
        model,
        FineTune(),
        make_loader(),
        optimizer,
        torch.device("cpu"),
    )

    assert not torch.equal(before, model.weight)
    assert metrics["current_ce"] > 0


def test_evaluate_reports_total_and_per_snr_accuracy():
    model = LinearWithClassIds(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))

    metrics = evaluate(model, make_loader(), torch.device("cpu"))

    assert metrics["accuracy"] == 1.0
    assert metrics["per_snr_accuracy"] == {-6.0: 1.0, 6.0: 1.0}
