from collections.abc import Iterable, Sequence

from amr_cil.data.dataset import SignalDataset
from amr_cil.data.protocol import DataProtocol
from amr_cil.data.types import SignalArrays
from amr_cil.scenarios.types import Experience
from amr_cil.utils.errors import DataValidationError


class ClassIncrementalScenario:
    """Build stage-wise class-incremental dataset views from a fixed protocol."""

    def __init__(
        self,
        train_arrays: SignalArrays,
        test_arrays: SignalArrays,
        protocol: DataProtocol,
    ) -> None:
        protocol.validate()
        if len(train_arrays) != protocol.train_dataset_size:
            raise DataValidationError(
                "Protocol train array size does not match loaded train arrays."
            )
        if len(test_arrays) != protocol.test_dataset_size:
            raise DataValidationError(
                "Protocol test array size does not match loaded test arrays."
            )
        self.train_arrays = train_arrays
        self.test_arrays = test_arrays
        self.protocol = protocol
        self._validate_task_samples()

    @property
    def num_tasks(self) -> int:
        return len(self.protocol.tasks)

    def experiences(self) -> Iterable[Experience]:
        seen: list[int] = []
        for task_id, class_names in enumerate(self.protocol.tasks):
            new_classes = tuple(
                self.protocol.class_mapping[class_name] for class_name in class_names
            )
            seen.extend(new_classes)
            seen_classes = tuple(seen)
            yield Experience(
                task_id=task_id,
                new_classes=new_classes,
                seen_classes=seen_classes,
                train_dataset=self._train_dataset(
                    self.protocol.train_indices, new_classes
                ),
                val_current_dataset=self._train_dataset(
                    self.protocol.val_indices, new_classes
                ),
                val_seen_dataset=self._train_dataset(
                    self.protocol.val_indices, seen_classes
                ),
                test_current_dataset=self._test_dataset(new_classes),
                test_seen_dataset=self._test_dataset(seen_classes),
            )

    def _train_dataset(
        self,
        indices: Sequence[int],
        class_ids: Sequence[int],
    ) -> SignalDataset:
        return SignalDataset(
            self.train_arrays,
            _filter_indices(self.train_arrays, indices, class_ids),
        )

    def _test_dataset(self, class_ids: Sequence[int]) -> SignalDataset:
        return SignalDataset(
            self.test_arrays,
            _filter_indices(
                self.test_arrays,
                self.protocol.test_indices,
                class_ids,
            ),
        )

    def _validate_task_samples(self) -> None:
        views = (
            ("train", self.train_arrays, self.protocol.train_indices),
            ("validation", self.train_arrays, self.protocol.val_indices),
            ("test", self.test_arrays, self.protocol.test_indices),
        )
        for class_names in self.protocol.tasks:
            for class_name in class_names:
                class_id = self.protocol.class_mapping[class_name]
                for view_name, arrays, indices in views:
                    if not _filter_indices(arrays, indices, (class_id,)):
                        raise DataValidationError(
                            f"Class {class_name} has no {view_name} samples."
                        )


def _filter_indices(
    arrays: SignalArrays,
    indices: Sequence[int],
    allowed_class_ids: Sequence[int],
) -> tuple[int, ...]:
    allowed = set(allowed_class_ids)
    return tuple(
        int(index)
        for index in indices
        if int(arrays.targets[int(index)]) in allowed
    )
