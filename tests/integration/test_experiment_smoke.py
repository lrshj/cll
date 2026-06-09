from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from amr_cil.data.protocol import DataProtocol
from amr_cil.data.types import SignalArrays
from amr_cil.engine.experiment import run_cil_experiment
from amr_cil.engine.factories import build_method, build_model
from amr_cil.scenarios.class_incremental import ClassIncrementalScenario


def make_arrays(offset: int) -> SignalArrays:
    rng = np.random.default_rng(42 + offset)
    targets = np.repeat([0, 1, 2, 3], 8)
    iq = rng.normal(size=(32, 2, 16)).astype(np.float32)
    return SignalArrays(
        iq=iq,
        targets=targets,
        snrs=np.tile([-6, 6], 16).astype(np.float32),
        sample_ids=np.arange(offset, offset + 32),
    )


METHOD_FACTORIES = {
    "finetune": {"_target_": "amr_cil.methods.finetune.FineTune"},
    "joint_training": {
        "_target_": "amr_cil.methods.joint_training.JointTraining"
    },
    "experience_replay": {
        "_target_": "amr_cil.methods.experience_replay.ExperienceReplay",
        "capacity": 8,
        "replay_batch_size": 4,
        "replay_weight": 1.0,
        "seed": 42,
    },
    "derpp": {
        "_target_": "amr_cil.methods.derpp.DERPP",
        "capacity": 8,
        "replay_batch_size": 4,
        "alpha": 0.5,
        "beta": 1.0,
        "seed": 42,
    },
    "ewc": {"_target_": "amr_cil.methods.ewc.EWC", "lambda_ewc": 1.0},
    "lwf": {
        "_target_": "amr_cil.methods.lwf.LwF",
        "alpha": 1.0,
        "temperature": 2.0,
    },
}


def make_protocol() -> DataProtocol:
    return DataProtocol(
        train_indices=tuple(index for index in range(32) if index % 8 < 6),
        val_indices=tuple(index for index in range(32) if index % 8 >= 6),
        test_indices=tuple(range(32)),
        train_dataset_size=32,
        test_dataset_size=32,
        class_mapping={"A": 0, "B": 1, "C": 2, "D": 3},
        tasks=(("A", "B"), ("C", "D")),
        dataset_fingerprint="synthetic",
    )


def make_config(method_name: str, head: str):
    return OmegaConf.create(
        {
            "seed": 42,
            "device": "cpu",
            "model": {
                "in_channels": 2,
                "channels": [4],
                "kernel_size": 3,
                "feature_dim": 8,
                "dropout": 0.0,
            },
            "head": {"name": head},
            "method": {"name": method_name, "factory": METHOD_FACTORIES[method_name]},
            "training": {
                "epochs_per_task": 1,
                "batch_size": 8,
                "num_workers": 0,
                "optimizer": {"name": "adam", "lr": 0.001, "weight_decay": 0.0},
                "scheduler": {"name": "cosine"},
                "early_stopping": {"enabled": True, "patience": 2},
            },
        }
    )


def test_two_task_finetune_experiment_writes_core_results(tmp_path):
    protocol = make_protocol()
    scenario = ClassIncrementalScenario(make_arrays(0), make_arrays(32), protocol)
    cfg = make_config("finetune", "dynamic")
    experiences = tuple(scenario.experiences())
    model = build_model(cfg, protocol, experiences[0].new_classes)
    method = build_method(cfg)

    summary = run_cil_experiment(
        cfg,
        experiences,
        model,
        method,
        protocol,
        output_dir=tmp_path,
    )

    assert summary["num_tasks"] == 2
    assert (tmp_path / "accuracy_matrix.csv").exists()
    assert (tmp_path / "protocol.json").exists()
    assert (tmp_path / "environment.json").exists()
    assert (tmp_path / "training_log.csv").exists()
    assert (tmp_path / "task_metrics.json").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "checkpoints" / "final.pt").exists()


@pytest.mark.parametrize("method_name", tuple(METHOD_FACTORIES))
@pytest.mark.parametrize("head", ("fixed", "dynamic"))
def test_all_baselines_complete_two_tasks(method_name, head, tmp_path):
    protocol = make_protocol()
    experiences = tuple(
        ClassIncrementalScenario(
            make_arrays(0),
            make_arrays(32),
            protocol,
        ).experiences()
    )
    cfg = make_config(method_name, head)
    model = build_model(cfg, protocol, experiences[0].new_classes)
    method = build_method(cfg)

    summary = run_cil_experiment(
        cfg,
        experiences,
        model,
        method,
        protocol,
        output_dir=tmp_path / f"{method_name}_{head}",
    )

    assert summary["num_tasks"] == 2
    assert 0 <= summary["final_accuracy"] <= 1
