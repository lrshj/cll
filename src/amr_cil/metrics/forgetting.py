import numpy as np

from amr_cil.metrics.accuracy import validate_accuracy_matrix


def average_forgetting(matrix: np.ndarray) -> float:
    values = validate_accuracy_matrix(matrix)
    if len(values) == 1:
        return 0.0
    forgetting = []
    for task_id in range(len(values) - 1):
        best_previous = np.nanmax(values[:-1, task_id])
        forgetting.append(best_previous - values[-1, task_id])
    return float(np.round(np.mean(forgetting), 10))
