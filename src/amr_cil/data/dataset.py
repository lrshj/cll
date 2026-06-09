from collections.abc import Sequence
from numbers import Integral

import torch
from torch.utils.data import Dataset

from amr_cil.data.types import SignalArrays, SignalBatch
from amr_cil.utils.errors import DataValidationError


class SignalDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch dataset exposing structured signal samples."""

    def __init__(
        self,
        arrays: SignalArrays,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.arrays = arrays
        self.indices = _validate_indices(arrays, indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = self.indices[item]
        return {
            "iq": torch.as_tensor(self.arrays.iq[index], dtype=torch.float32),
            "targets": torch.as_tensor(self.arrays.targets[index], dtype=torch.int64),
            "snrs": torch.as_tensor(self.arrays.snrs[index], dtype=torch.float32),
            "sample_ids": torch.as_tensor(
                self.arrays.sample_ids[index],
                dtype=torch.int64,
            ),
        }

    def targets(self) -> tuple[int, ...]:
        """Return global class labels for protocol and test assertions."""

        return tuple(int(self.arrays.targets[index]) for index in self.indices)


def collate_signal_batch(
    samples: Sequence[dict[str, torch.Tensor]],
) -> SignalBatch:
    if not samples:
        raise ValueError("Cannot collate an empty signal batch.")

    return SignalBatch(
        iq=torch.stack([sample["iq"] for sample in samples]),
        targets=torch.stack([sample["targets"] for sample in samples]),
        snrs=torch.stack([sample["snrs"] for sample in samples]),
        sample_ids=torch.stack([sample["sample_ids"] for sample in samples]),
    )


def _validate_indices(
    arrays: SignalArrays,
    indices: Sequence[int] | None,
) -> tuple[int, ...]:
    if indices is None:
        return tuple(range(len(arrays)))

    validated: list[int] = []
    for index in indices:
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise DataValidationError(
                "SignalDataset indices must be non-boolean integers."
            )
        normalized = int(index)
        if not 0 <= normalized < len(arrays):
            raise DataValidationError(
                f"SignalDataset indices must be in [0, {len(arrays)}), "
                f"received {normalized}."
            )
        validated.append(normalized)
    return tuple(validated)
