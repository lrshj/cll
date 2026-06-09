from dataclasses import dataclass

from amr_cil.data.dataset import SignalDataset


@dataclass(frozen=True)
class Experience:
    """Datasets and class metadata exposed for one incremental task."""

    task_id: int
    new_classes: tuple[int, ...]
    seen_classes: tuple[int, ...]
    train_dataset: SignalDataset
    val_current_dataset: SignalDataset
    val_seen_dataset: SignalDataset
    test_current_dataset: SignalDataset
    test_seen_dataset: SignalDataset
