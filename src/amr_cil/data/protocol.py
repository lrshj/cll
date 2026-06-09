import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from os import PathLike
from pathlib import Path

from amr_cil.utils.errors import DataValidationError


@dataclass(frozen=True)
class DataProtocol:
    """Reproducible dataset split and class-incremental task definition."""

    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_dataset_size: int
    test_dataset_size: int
    class_mapping: dict[str, int]
    tasks: tuple[tuple[str, ...], ...]
    dataset_fingerprint: str

    def validate(self) -> None:
        """Validate split isolation, index ranges, mapping, and tasks."""

        _validate_dataset_size("train_dataset_size", self.train_dataset_size)
        _validate_dataset_size("test_dataset_size", self.test_dataset_size)

        train_indices = set(
            _validate_indices(
                "train_indices",
                self.train_indices,
                self.train_dataset_size,
            )
        )
        val_indices = set(
            _validate_indices(
                "val_indices",
                self.val_indices,
                self.train_dataset_size,
            )
        )
        test_indices = set(
            _validate_indices(
                "test_indices",
                self.test_indices,
                self.test_dataset_size,
            )
        )
        if train_indices & val_indices:
            raise DataValidationError(
                "train_indices and val_indices must not overlap."
            )
        if train_indices | val_indices != set(range(self.train_dataset_size)):
            raise DataValidationError(
                "train_indices and val_indices must completely cover the train dataset."
            )
        if test_indices != set(range(self.test_dataset_size)):
            raise DataValidationError(
                "test_indices must completely cover the test dataset."
            )

        _validate_mapping_and_tasks(self.class_mapping, self.tasks)
        if not isinstance(self.dataset_fingerprint, str) or not self.dataset_fingerprint:
            raise DataValidationError("dataset_fingerprint must be a non-empty string.")


def save_protocol(protocol: DataProtocol, path: str | PathLike[str]) -> None:
    """Atomically save a validated protocol as readable JSON."""

    protocol.validate()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(protocol), indent=2, sort_keys=True) + "\n"

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_protocol(
    path: str | PathLike[str],
    expected_fingerprint: str | None = None,
) -> DataProtocol:
    """Load and validate a saved protocol."""

    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)

    protocol = DataProtocol(
        train_indices=tuple(payload["train_indices"]),
        val_indices=tuple(payload["val_indices"]),
        test_indices=tuple(payload["test_indices"]),
        train_dataset_size=payload["train_dataset_size"],
        test_dataset_size=payload["test_dataset_size"],
        class_mapping=dict(payload["class_mapping"]),
        tasks=tuple(tuple(task) for task in payload["tasks"]),
        dataset_fingerprint=payload["dataset_fingerprint"],
    )
    protocol.validate()
    if (
        expected_fingerprint is not None
        and protocol.dataset_fingerprint != expected_fingerprint
    ):
        raise DataValidationError(
            "Saved protocol dataset fingerprint does not match the current dataset."
        )
    return protocol


def fingerprint_files(files: Mapping[str, str | PathLike[str]]) -> str:
    """Hash named file contents in stable key order."""

    digest = hashlib.sha256()
    for name in sorted(files):
        path = Path(files[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_indices(
    name: str,
    indices: Sequence[int],
    dataset_size: int,
) -> tuple[int, ...]:
    normalized: list[int] = []
    for index in indices:
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise DataValidationError(f"{name} must contain integer indices.")
        value = int(index)
        if value < 0:
            raise DataValidationError(f"{name} must contain non-negative indices.")
        if value >= dataset_size:
            raise DataValidationError(
                f"{name} contains index {value} out of range for size {dataset_size}."
            )
        normalized.append(value)
    if len(normalized) != len(set(normalized)):
        raise DataValidationError(f"{name} must not contain duplicate indices.")
    return tuple(normalized)


def _validate_dataset_size(name: str, value: int) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise DataValidationError(f"{name} must be a non-negative integer.")


def _validate_mapping_and_tasks(
    class_mapping: Mapping[str, int],
    tasks: Sequence[Sequence[str]],
) -> None:
    if not class_mapping:
        raise DataValidationError("class_mapping must not be empty.")
    labels = list(class_mapping.values())
    if (
        any(
            not isinstance(name, str) or not name
            or not isinstance(label, Integral)
            or isinstance(label, bool)
            for name, label in class_mapping.items()
        )
        or len(labels) != len(set(labels))
    ):
        raise DataValidationError(
            "class_mapping must map unique non-empty names to unique integer labels."
        )
    if not tasks or any(not task for task in tasks):
        raise DataValidationError("tasks must contain non-empty task definitions.")

    flattened = [class_name for task in tasks for class_name in task]
    if len(flattened) != len(set(flattened)):
        raise DataValidationError("Each class may appear in only one task.")
    unknown_classes = set(flattened) - set(class_mapping)
    if unknown_classes:
        raise DataValidationError(
            f"Tasks contain unknown classes missing from class_mapping: "
            f"{sorted(unknown_classes)}."
        )
