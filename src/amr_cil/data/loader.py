from os import PathLike
from pathlib import Path
from numbers import Integral
from collections.abc import Iterable, Mapping

import numpy as np

from amr_cil.data.types import SignalArrays
from amr_cil.utils.errors import DataValidationError


def load_dataset_splits(
    train_x_path: str | PathLike[str],
    train_y_path: str | PathLike[str],
    test_x_path: str | PathLike[str],
    test_y_path: str | PathLike[str],
    label_column: int = 0,
    snr_column: int = 1,
    iq_layout: str = "NCL",
) -> tuple[SignalArrays, SignalArrays]:
    """Load train and test splits with globally unique sample IDs."""

    train_arrays = load_signal_arrays(
        train_x_path,
        train_y_path,
        label_column=label_column,
        snr_column=snr_column,
        sample_id_offset=0,
        iq_layout=iq_layout,
    )
    test_arrays = load_signal_arrays(
        test_x_path,
        test_y_path,
        label_column=label_column,
        snr_column=snr_column,
        sample_id_offset=len(train_arrays),
        iq_layout=iq_layout,
    )
    return train_arrays, test_arrays


def load_signal_arrays(
    iq_path: str | PathLike[str],
    metadata_path: str | PathLike[str],
    label_column: int = 0,
    snr_column: int = 1,
    sample_id_offset: int = 0,
    iq_layout: str = "NCL",
) -> SignalArrays:
    """Load and validate I/Q samples with their label and SNR metadata."""

    iq = np.load(Path(iq_path), allow_pickle=False)
    metadata = np.load(Path(metadata_path), allow_pickle=False)

    if iq_layout not in {"NCL", "NLC"}:
        raise DataValidationError(
            f"iq_layout must be 'NCL' or 'NLC', received {iq_layout!r}."
        )
    expected = "(N, 2, L)" if iq_layout == "NCL" else "(N, L, 2)"
    if iq.ndim != 3:
        raise DataValidationError(
            f"IQ array must have shape {expected} for iq_layout={iq_layout}, "
            f"received {iq.shape}."
        )
    if np.iscomplexobj(iq):
        raise DataValidationError(
            "Input must use separate real-valued I/Q channels; complex IQ is unsupported."
        )
    channel_axis = 1 if iq_layout == "NCL" else 2
    if iq.shape[channel_axis] != 2:
        raise DataValidationError(
            f"IQ array must have shape {expected} for iq_layout={iq_layout}, "
            f"received {iq.shape}."
        )
    if iq_layout == "NLC":
        iq = np.transpose(iq, (0, 2, 1))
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
    snrs = metadata[:, snr_column]
    _validate_snrs(snrs)
    normalized_offset = _validate_sample_id_offset(sample_id_offset, len(iq))

    return SignalArrays(
        iq=np.asarray(iq, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.int64),
        snrs=np.asarray(snrs, dtype=np.float32),
        sample_ids=np.arange(
            normalized_offset,
            normalized_offset + len(iq),
            dtype=np.int64,
        ),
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


def _validate_snrs(snrs: np.ndarray) -> None:
    if not np.issubdtype(snrs.dtype, np.number) or np.iscomplexobj(snrs):
        raise DataValidationError("SNR values must be numeric.")

    float32_max = np.finfo(np.float32).max
    if not np.all(np.isfinite(snrs)) or not np.all(np.abs(snrs) <= float32_max):
        raise DataValidationError(
            "SNR values must be finite and within the float32 range."
        )


def _validate_sample_id_offset(sample_id_offset: int, num_samples: int) -> int:
    if not isinstance(sample_id_offset, Integral) or isinstance(sample_id_offset, bool):
        raise DataValidationError("sample_id_offset must be a non-negative integer.")

    int64_max = np.iinfo(np.int64).max
    max_offset = int64_max - max(num_samples - 1, 0)
    if sample_id_offset < 0 or sample_id_offset > max_offset:
        raise DataValidationError(
            "sample_id_offset must generate sample IDs within the int64 range."
        )
    return int(sample_id_offset)
