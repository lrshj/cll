from collections.abc import Mapping, Sequence

from amr_cil.utils.errors import DataValidationError


def validate_experiment_config(cfg) -> None:
    _require_positive_integer(
        "training.epochs_per_task",
        cfg.training.epochs_per_task,
    )
    _require_positive_integer("training.batch_size", cfg.training.batch_size)
    _require_non_negative_integer(
        "training.num_workers",
        cfg.training.num_workers,
    )
    if cfg.training.optimizer.name != "adam":
        raise ValueError("only the adam optimizer is currently supported")
    if cfg.training.optimizer.lr <= 0:
        raise ValueError("optimizer learning rate must be positive")
    if cfg.training.optimizer.weight_decay < 0:
        raise ValueError("optimizer weight_decay must be non-negative")
    if cfg.training.scheduler.name != "cosine":
        raise ValueError("only the cosine scheduler is currently supported")
    if cfg.training.early_stopping.enabled:
        _require_positive_integer(
            "training.early_stopping.patience",
            cfg.training.early_stopping.patience,
        )
    if cfg.head.name not in {"fixed", "dynamic"}:
        raise ValueError("head must be fixed or dynamic")


def validate_task_classes(
    tasks: Sequence[Sequence[str]],
    mapping: Mapping[str, int],
) -> None:
    seen: set[str] = set()
    if not tasks:
        raise DataValidationError("tasks must not be empty")
    for task in tasks:
        if not task:
            raise DataValidationError("tasks must not contain empty tasks")
        for class_name in task:
            if class_name not in mapping:
                raise DataValidationError(f"unknown task class: {class_name}")
            if class_name in seen:
                raise DataValidationError(
                    f"class {class_name} appears in more than one task"
                )
            seen.add(class_name)


def _require_positive_integer(name: str, value) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative_integer(name: str, value) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
