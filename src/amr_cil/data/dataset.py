from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from amr_cil.data.types import SignalArrays, SignalBatch


class SignalDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch dataset exposing structured signal samples."""

    def __init__(
        self,
        arrays: SignalArrays,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.arrays = arrays
        self.indices = (
            tuple(range(len(arrays)))
            if indices is None
            else tuple(int(index) for index in indices)
        )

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
