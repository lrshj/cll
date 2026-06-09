from numbers import Integral, Real

import numpy as np

from amr_cil.utils.errors import DataValidationError


def stratified_train_val_split(
    targets: np.ndarray,
    snrs: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices within every class-SNR stratum."""

    targets = np.asarray(targets)
    snrs = np.asarray(snrs)
    _validate_inputs(targets, snrs, val_ratio, seed)

    rng = np.random.default_rng(int(seed))
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    strata: dict[tuple[object, object], list[int]] = {}
    for index, (target, snr) in enumerate(zip(targets.tolist(), snrs.tolist())):
        strata.setdefault((target, snr), []).append(index)

    for key in sorted(strata, key=repr):
        indices = np.asarray(strata[key], dtype=np.int64)
        if len(indices) < 2:
            raise DataValidationError(
                f"Each class-SNR stratum needs at least 2 samples; {key!r} has "
                f"{len(indices)}."
            )

        num_val = int(round(len(indices) * float(val_ratio)))
        if num_val <= 0 or num_val >= len(indices):
            raise DataValidationError(
                f"val_ratio={val_ratio} would leave an empty train or validation "
                f"split for class-SNR stratum {key!r} with {len(indices)} samples."
            )

        shuffled = rng.permutation(indices)
        val_parts.append(shuffled[:num_val])
        train_parts.append(shuffled[num_val:])

    train_indices = np.sort(np.concatenate(train_parts)).astype(np.int64, copy=False)
    val_indices = np.sort(np.concatenate(val_parts)).astype(np.int64, copy=False)
    return train_indices, val_indices


def _validate_inputs(
    targets: np.ndarray,
    snrs: np.ndarray,
    val_ratio: float,
    seed: int,
) -> None:
    if targets.ndim != 1 or snrs.ndim != 1:
        raise DataValidationError("targets and snrs must be one-dimensional arrays.")
    if len(targets) != len(snrs):
        raise DataValidationError("targets and snrs must have the same length.")
    if len(targets) == 0:
        raise DataValidationError("targets and snrs must be non-empty.")
    if (
        not isinstance(val_ratio, Real)
        or isinstance(val_ratio, bool)
        or not 0 < float(val_ratio) < 1
    ):
        raise DataValidationError("val_ratio must be a number strictly between 0 and 1.")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise DataValidationError("seed must be a non-negative integer.")

    for name, values in (("targets", targets), ("snrs", snrs)):
        if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
            raise DataValidationError(f"{name} must contain finite numeric values.")
        if not np.all(np.isfinite(values)):
            raise DataValidationError(f"{name} must contain finite numeric values.")
