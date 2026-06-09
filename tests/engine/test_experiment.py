import numpy as np
import pytest

from amr_cil.engine.experiment import AccuracyMatrix


def test_accuracy_matrix_records_only_seen_tasks():
    matrix = AccuracyMatrix(num_tasks=3)
    matrix.record(train_task=0, test_task=0, accuracy=0.9)
    matrix.record(train_task=1, test_task=0, accuracy=0.8)
    matrix.record(train_task=1, test_task=1, accuracy=0.85)

    assert matrix.values[1, 1] == 0.85
    assert np.isnan(matrix.values[0, 1])


def test_accuracy_matrix_rejects_future_task_and_invalid_accuracy():
    matrix = AccuracyMatrix(num_tasks=2)

    with pytest.raises(ValueError, match="future"):
        matrix.record(0, 1, 0.8)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        matrix.record(0, 0, 1.1)
