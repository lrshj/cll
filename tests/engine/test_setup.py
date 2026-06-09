import numpy as np
from omegaconf import OmegaConf

from amr_cil.engine.setup import load_or_create_experiment_data


def test_setup_creates_and_reuses_protocol(tmp_path):
    train_x = np.zeros((16, 8, 2), dtype=np.float32)
    train_y = np.array(
        [[target, snr] for target in [0, 1] for snr in [-6, 6] for _ in range(4)]
    )
    test_x = np.zeros((8, 8, 2), dtype=np.float32)
    test_y = np.array(
        [[target, snr] for target in [0, 1] for snr in [-6, 6] for _ in range(2)]
    )
    for name, array in [
        ("train_x.npy", train_x),
        ("train_y.npy", train_y),
        ("test_x.npy", test_x),
        ("test_y.npy", test_y),
    ]:
        np.save(tmp_path / name, array)
    cfg = OmegaConf.create(
        {
            "dataset": {
                "name": "toy",
                "train_x": str(tmp_path / "train_x.npy"),
                "train_y": str(tmp_path / "train_y.npy"),
                "test_x": str(tmp_path / "test_x.npy"),
                "test_y": str(tmp_path / "test_y.npy"),
                "label_column": 0,
                "snr_column": 1,
                "iq_layout": "NLC",
                "val_ratio": 0.25,
                "split_seed": 42,
                "label_mapping": {"A": 0, "B": 1},
                "snr_levels": [-6, 6],
            },
            "scenario": {
                "name": "class_incremental",
                "tasks": [
                    {"name": "task_1", "classes": ["A"]},
                    {"name": "task_2", "classes": ["B"]},
                ],
            },
        }
    )

    first = load_or_create_experiment_data(cfg, tmp_path / "protocols")
    second = load_or_create_experiment_data(cfg, tmp_path / "protocols")

    assert first.protocol == second.protocol
    assert len(first.train_arrays) == 16
    assert len(first.test_arrays) == 8
    assert (tmp_path / "protocols" / "toy_class_incremental.json").exists()
