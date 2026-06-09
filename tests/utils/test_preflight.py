import pytest
from omegaconf import OmegaConf

from amr_cil.utils.preflight import validate_experiment_config, validate_task_classes


def test_preflight_rejects_repeated_task_classes():
    with pytest.raises(ValueError, match="more than one task"):
        validate_task_classes(
            (("BPSK", "QPSK"), ("QPSK", "8PSK")),
            {"BPSK": 0, "QPSK": 1, "8PSK": 2},
        )


def test_preflight_accepts_subset_of_dataset_classes():
    validate_task_classes(
        (("BPSK",), ("QPSK",)),
        {"BPSK": 0, "QPSK": 1, "WBFM": 2},
    )


def make_config():
    return OmegaConf.create(
        {
            "seed": 42,
            "device": "cpu",
            "head": {"name": "fixed"},
            "training": {
                "epochs_per_task": 10,
                "batch_size": 32,
                "num_workers": 0,
                "optimizer": {
                    "name": "adam",
                    "lr": 0.001,
                    "weight_decay": 0.0001,
                },
                "scheduler": {"name": "cosine"},
                "early_stopping": {"enabled": True, "patience": 3},
            },
        }
    )


def test_experiment_preflight_accepts_supported_training_config():
    validate_experiment_config(make_config())


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("training.epochs_per_task", 0, "epochs_per_task"),
        ("training.batch_size", 0, "batch_size"),
        ("training.num_workers", -1, "num_workers"),
        ("training.optimizer.lr", 0.0, "learning rate"),
        ("training.optimizer.weight_decay", -0.1, "weight_decay"),
        ("training.early_stopping.patience", 0, "patience"),
    ],
)
def test_experiment_preflight_rejects_invalid_training_values(path, value, message):
    cfg = make_config()
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=message):
        validate_experiment_config(cfg)


def test_experiment_preflight_rejects_unsupported_head():
    cfg = make_config()
    cfg.head.name = "task_specific"

    with pytest.raises(ValueError, match="head"):
        validate_experiment_config(cfg)
