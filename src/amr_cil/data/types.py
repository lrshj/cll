from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SignalArrays:
    """Structured in-memory representation of signal samples and metadata."""

    iq: np.ndarray
    targets: np.ndarray
    snrs: np.ndarray
    sample_ids: np.ndarray

    def __len__(self) -> int:
        return len(self.iq)


@dataclass(frozen=True)
class SignalBatch:
    """Tensor batch consumed by models and continual-learning methods."""

    iq: torch.Tensor
    targets: torch.Tensor
    snrs: torch.Tensor
    sample_ids: torch.Tensor

    def to(self, device: torch.device | str) -> "SignalBatch":
        return SignalBatch(
            iq=self.iq.to(device),
            targets=self.targets.to(device),
            snrs=self.snrs.to(device),
            sample_ids=self.sample_ids.to(device),
        )
