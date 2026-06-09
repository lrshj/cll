from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from omegaconf import OmegaConf

from amr_cil.data.loader import load_dataset_splits, validate_label_mapping
from amr_cil.data.protocol import (
    DataProtocol,
    fingerprint_files,
    load_protocol,
    save_protocol,
)
from amr_cil.data.splitting import stratified_train_val_split
from amr_cil.data.types import SignalArrays
from amr_cil.scenarios.class_incremental import ClassIncrementalScenario
from amr_cil.utils.errors import DataValidationError
from amr_cil.utils.preflight import validate_task_classes


@dataclass(frozen=True)
class ExperimentData:
    train_arrays: SignalArrays
    test_arrays: SignalArrays
    protocol: DataProtocol
    scenario: ClassIncrementalScenario


def load_or_create_experiment_data(cfg, protocol_root: str | Path) -> ExperimentData:
    dataset = cfg.dataset
    train_arrays, test_arrays = load_dataset_splits(
        dataset.train_x,
        dataset.train_y,
        dataset.test_x,
        dataset.test_y,
        label_column=dataset.label_column,
        snr_column=dataset.snr_column,
        iq_layout=dataset.iq_layout,
    )
    mapping = {
        str(name): int(label)
        for name, label in OmegaConf.to_container(dataset.label_mapping).items()
    }
    validate_label_mapping(mapping, train_arrays.targets)
    validate_label_mapping(mapping, test_arrays.targets)
    expected_snrs = {float(value) for value in dataset.snr_levels}
    for split_name, arrays in (("train", train_arrays), ("test", test_arrays)):
        observed = {float(value) for value in np.unique(arrays.snrs)}
        if observed != expected_snrs:
            raise DataValidationError(
                f"{split_name} SNR levels do not match dataset configuration"
            )

    tasks = tuple(tuple(task.classes) for task in cfg.scenario.tasks)
    validate_task_classes(tasks, mapping)
    fingerprint = _experiment_fingerprint(cfg)
    protocol_path = (
        Path(protocol_root) / f"{dataset.name}_{cfg.scenario.name}.json"
    )
    if protocol_path.exists():
        protocol = load_protocol(protocol_path, expected_fingerprint=fingerprint)
    else:
        train_indices, val_indices = stratified_train_val_split(
            train_arrays.targets,
            train_arrays.snrs,
            val_ratio=dataset.val_ratio,
            seed=dataset.split_seed,
        )
        protocol = DataProtocol(
            train_indices=tuple(int(value) for value in train_indices),
            val_indices=tuple(int(value) for value in val_indices),
            test_indices=tuple(range(len(test_arrays))),
            train_dataset_size=len(train_arrays),
            test_dataset_size=len(test_arrays),
            class_mapping=mapping,
            tasks=tasks,
            dataset_fingerprint=fingerprint,
        )
        save_protocol(protocol, protocol_path)
    scenario = ClassIncrementalScenario(train_arrays, test_arrays, protocol)
    return ExperimentData(train_arrays, test_arrays, protocol, scenario)


def _experiment_fingerprint(cfg) -> str:
    file_fingerprint = fingerprint_files(
        {
            "train_x": cfg.dataset.train_x,
            "train_y": cfg.dataset.train_y,
            "test_x": cfg.dataset.test_x,
            "test_y": cfg.dataset.test_y,
        }
    )
    protocol_settings = {
        "label_mapping": OmegaConf.to_container(cfg.dataset.label_mapping),
        "snr_levels": list(cfg.dataset.snr_levels),
        "val_ratio": float(cfg.dataset.val_ratio),
        "split_seed": int(cfg.dataset.split_seed),
        "tasks": [
            {"name": str(task.name), "classes": list(task.classes)}
            for task in cfg.scenario.tasks
        ],
    }
    digest = sha256()
    digest.update(file_fingerprint.encode())
    digest.update(
        json.dumps(protocol_settings, sort_keys=True, separators=(",", ":")).encode()
    )
    return digest.hexdigest()
