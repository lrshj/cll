from os import PathLike
from pathlib import Path
from numbers import Integral
from collections.abc import Iterable, Mapping

import numpy as np

from amr_cil.data.types import SignalArrays
from amr_cil.utils.errors import DataValidationError


def load_signal_arrays(
    iq_path: str | PathLike[str],
    metadata_path: str | PathLike[str],
    label_column: int = 0,
    snr_column: int = 1,
) -> SignalArrays:
    """Load and validate I/Q samples with their label and SNR metadata."""

    iq = np.load(Path(iq_path), allow_pickle=False)
    metadata = np.load(Path(metadata_path), allow_pickle=False)

    if iq.ndim != 3 or iq.shape[1] != 2:
        raise DataValidationError(
            f"IQ array must have shape (N, 2, L), received {iq.shape}."
        )
    if metadata.ndim != 2:
        raise DataValidationError(
            f"metadata array must be 2-dimensional, received {metadata.shape}."
        )
    if len(iq) != len(metadata):
        raise DataValidationError(
            "IQ and metadata arrays must contain the same number of samples."
        )

    _validate_column(label_column, metadata.shape[1], "label")
    _validate_column(snr_column, metadata.shape[1], "SNR")

    targets = metadata[:, label_column]
    _validate_targets(targets)
    if not np.all(np.equal(targets, np.floor(targets))):
        raise DataValidationError("Label column must contain integer-valued labels.")

    return SignalArrays(
        iq=np.asarray(iq, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.int64),
        snrs=np.asarray(metadata[:, snr_column], dtype=np.float32),
        sample_ids=np.arange(len(iq), dtype=np.int64),
    )


def validate_label_mapping(
    label_mapping: Mapping[str, int],
    observed_targets: Iterable[int] | np.ndarray,
) -> None:
    """Require a one-to-one mapping that exactly covers observed labels."""

    configured_labels = list(label_mapping.values())
    if any(
        not isinstance(label, Integral) or isinstance(label, bool)
        for label in configured_labels
    ):
        raise DataValidationError("Numeric labels in label_mapping must be integers.")
    if len(configured_labels) != len(set(configured_labels)):
        raise DataValidationError("Numeric labels in label_mapping must be unique.")

    configured = set(configured_labels)
    if isinstance(observed_targets, np.ndarray):
        observed = set(observed_targets.reshape(-1).tolist())
    else:
        observed = set(observed_targets)
    missing = observed - configured
    unobserved = configured - observed

    if missing:
        raise DataValidationError(
            f"label_mapping is missing observed numeric labels: {sorted(missing)}."
        )
    if unobserved:
        raise DataValidationError(
            f"label_mapping contains unobserved numeric labels: {sorted(unobserved)}."
        )


def _validate_column(column: int, num_columns: int, name: str) -> None:
    if not isinstance(column, int) or not 0 <= column < num_columns:
        raise DataValidationError(
            f"{name} column index {column!r} is outside metadata with "
            f"{num_columns} columns."
        )


def _validate_targets(targets: np.ndarray) -> None:
    if not np.issubdtype(targets.dtype, np.number) or np.iscomplexobj(targets):
        raise DataValidationError("Label column must contain numeric labels.")

    int64_info = np.iinfo(np.int64)
    if not np.all(np.isfinite(targets)):
        raise DataValidationError(
            "Label column values must be finite and within the int64 range."
        )

    if np.issubdtype(targets.dtype, np.floating):
        in_range = np.all(
            (targets >= float(int64_info.min))
            & (targets < float(2**63))
        )
    else:
        in_range = all(
            int64_info.min <= int(target) <= int64_info.max
            for target in targets
        )

    if not in_range:
        raise DataValidationError(
            "Label column values must be finite and within the int64 range."
        )
