import numpy as np


def validate_accuracy_matrix(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("accuracy matrix must be square")
    if len(values) == 0:
        raise ValueError("accuracy matrix must not be empty")
    if np.any(np.isinf(values)):
        raise ValueError("accuracy matrix must not contain infinite values")
    finite = values[np.isfinite(values)]
    if np.any((finite < 0) | (finite > 1)):
        raise ValueError("accuracy values must be in [0, 1]")
    for task_id in range(len(values)):
        if np.any(np.isnan(values[task_id, : task_id + 1])):
            raise ValueError("accuracy matrix must contain every seen-task result")
    return values


def average_incremental_accuracy(matrix: np.ndarray) -> float:
    values = validate_accuracy_matrix(matrix)
    row_means = [
        np.nanmean(values[task_id, : task_id + 1])
        for task_id in range(len(values))
    ]
    return float(np.round(np.mean(row_means), 10))


def final_accuracy(matrix: np.ndarray) -> float:
    values = validate_accuracy_matrix(matrix)
    return float(np.round(np.nanmean(values[-1]), 10))
