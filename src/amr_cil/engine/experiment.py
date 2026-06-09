import numpy as np


class AccuracyMatrix:
    def __init__(self, num_tasks: int) -> None:
        if not isinstance(num_tasks, int) or isinstance(num_tasks, bool) or num_tasks <= 0:
            raise ValueError("num_tasks must be a positive integer")
        self.values = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)

    def record(self, train_task: int, test_task: int, accuracy: float) -> None:
        size = len(self.values)
        if not 0 <= train_task < size or not 0 <= test_task < size:
            raise ValueError("task index is outside the accuracy matrix")
        if test_task > train_task:
            raise ValueError("cannot record a future unseen test task")
        if not 0 <= accuracy <= 1:
            raise ValueError("accuracy must be in [0, 1]")
        self.values[train_task, test_task] = accuracy
