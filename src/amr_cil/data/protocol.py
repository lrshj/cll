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
    class_mapping: dict[str, int]
    tasks: tuple[tuple[str, ...], ...]
    dataset_fingerprint: str

    def validate(self, dataset_size: int | None = None) -> None:
        """Validate split isolation, index ranges, mapping, and tasks."""

        if dataset_size is not None and (
            not isinstance(dataset_size, Integral)
            or isinstance(dataset_size, bool)
            or dataset_size < 0
        ):
            raise DataValidationError("dataset_size must be a non-negative integer.")

        split_sets: dict[str, set[int]] = {}
        for name in ("train_indices", "val_indices", "test_indices"):
            indices = getattr(self, name)
            normalized = _validate_indices(name, indices, dataset_size)
            split_sets[name] = set(normalized)

        split_names = tuple(split_sets)
        for position, left_name in enumerate(split_names):
            for right_name in split_names[position + 1 :]:
                if split_sets[left_name] & split_sets[right_name]:
                    raise DataValidationError(
                        f"{left_name} and {right_name} must not overlap."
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
    dataset_size: int | None = None,
) -> DataProtocol:
    """Load and validate a saved protocol."""

    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)

    protocol = DataProtocol(
        train_indices=tuple(payload["train_indices"]),
        val_indices=tuple(payload["val_indices"]),
        test_indices=tuple(payload["test_indices"]),
        class_mapping=dict(payload["class_mapping"]),
        tasks=tuple(tuple(task) for task in payload["tasks"]),
        dataset_fingerprint=payload["dataset_fingerprint"],
    )
    protocol.validate(dataset_size=dataset_size)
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
    dataset_size: int | None,
) -> tuple[int, ...]:
    normalized: list[int] = []
    for index in indices:
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise DataValidationError(f"{name} must contain integer indices.")
        value = int(index)
        if value < 0:
            raise DataValidationError(f"{name} must contain non-negative indices.")
        if dataset_size is not None and value >= dataset_size:
            raise DataValidationError(
                f"{name} contains index {value} out of range for size {dataset_size}."
            )
        normalized.append(value)
    if len(normalized) != len(set(normalized)):
        raise DataValidationError(f"{name} must not contain duplicate indices.")
    return tuple(normalized)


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
