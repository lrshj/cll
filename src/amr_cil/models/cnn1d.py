from collections.abc import Sequence

import torch
from torch import nn

from amr_cil.models.heads import (
    DynamicClassificationHead,
    FixedClassificationHead,
    HeadExpansion,
)


class CNN1D(nn.Module):
    """Compact 1D CNN baseline for two-channel I/Q inputs."""

    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        kernel_size: int,
        feature_dim: int,
        dropout: float,
        class_ids: tuple[int, ...],
        head_type: str,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or not channels or any(width <= 0 for width in channels):
            raise ValueError("in_channels and channels must be positive")
        if kernel_size <= 0 or feature_dim <= 0:
            raise ValueError("kernel_size and feature_dim must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        layers: list[nn.Module] = []
        current_channels = in_channels
        for width in channels:
            layers.extend(
                (
                    nn.Conv1d(
                        current_channels,
                        width,
                        kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                )
            )
            current_channels = width
        self.in_channels = in_channels
        self.backbone = nn.Sequential(*layers)
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(current_channels, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        if head_type == "fixed":
            self.head = FixedClassificationHead(feature_dim, class_ids)
        elif head_type == "dynamic":
            self.head = DynamicClassificationHead(feature_dim, class_ids)
        else:
            raise ValueError(f"unknown head type: {head_type}")

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        self._validate_inputs(inputs)
        return self.projector(self.backbone(inputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(inputs))

    def active_class_ids(self) -> tuple[int, ...]:
        return self.head.class_ids

    def expand_classes(self, new_class_ids: tuple[int, ...]) -> HeadExpansion:
        if not isinstance(self.head, DynamicClassificationHead):
            raise RuntimeError("only dynamic classification heads can expand")
        return self.head.expand(new_class_ids)

    def _validate_inputs(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 3 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"inputs must have shape (N, {self.in_channels}, L), "
                f"received {tuple(inputs.shape)}"
            )
