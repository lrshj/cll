import numpy as np
import pytest

from amr_cil.metrics.accuracy import average_incremental_accuracy, final_accuracy
from amr_cil.metrics.forgetting import average_forgetting


def test_continual_metrics_from_accuracy_matrix():
    matrix = np.array(
        [
            [0.9, np.nan, np.nan],
            [0.8, 0.85, np.nan],
            [0.7, 0.75, 0.8],
        ]
    )

    assert average_incremental_accuracy(matrix) == 0.825
    assert final_accuracy(matrix) == 0.75
    assert average_forgetting(matrix) == 0.15


def test_metrics_reject_non_square_matrix():
    with pytest.raises(ValueError, match="square"):
        average_incremental_accuracy(np.ones((2, 3)))


def test_metrics_reject_missing_seen_task_result():
    matrix = np.array([[0.9, np.nan], [np.nan, 0.8]])

    with pytest.raises(ValueError, match="seen-task"):
        average_incremental_accuracy(matrix)


def test_metrics_reject_accuracy_outside_unit_interval():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        final_accuracy(np.array([[1.1]]))
