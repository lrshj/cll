from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class HeadExpansion:
    old_class_ids: tuple[int, ...]
    new_class_ids: tuple[int, ...]
    all_class_ids: tuple[int, ...]


def _validate_class_ids(class_ids: tuple[int, ...], name: str) -> None:
    if not class_ids:
        raise ValueError(f"{name} must not be empty")
    if len(class_ids) != len(set(class_ids)):
        raise ValueError(f"{name} must contain unique class ids")


class FixedClassificationHead(nn.Module):
    def __init__(self, feature_dim: int, class_ids: tuple[int, ...]) -> None:
        super().__init__()
        _validate_class_ids(class_ids, "class_ids")
        self.class_ids = tuple(class_ids)
        self.linear = nn.Linear(feature_dim, len(class_ids))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)


class DynamicClassificationHead(nn.Module):
    def __init__(self, feature_dim: int, initial_class_ids: tuple[int, ...]) -> None:
        super().__init__()
        _validate_class_ids(initial_class_ids, "initial_class_ids")
        self.feature_dim = feature_dim
        self.class_ids = tuple(initial_class_ids)
        self.linear = nn.Linear(feature_dim, len(initial_class_ids))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)

    def expand(self, new_class_ids: tuple[int, ...]) -> HeadExpansion:
        if (
            not new_class_ids
            or len(new_class_ids) != len(set(new_class_ids))
            or set(new_class_ids) & set(self.class_ids)
        ):
            raise ValueError("new class ids must be non-empty, unique, and unseen")

        old_ids = self.class_ids
        old_linear = self.linear
        expanded = nn.Linear(
            self.feature_dim,
            old_linear.out_features + len(new_class_ids),
            device=old_linear.weight.device,
            dtype=old_linear.weight.dtype,
        )
        expanded.train(old_linear.training)
        with torch.no_grad():
            expanded.weight[: old_linear.out_features].copy_(old_linear.weight)
            expanded.bias[: old_linear.out_features].copy_(old_linear.bias)

        self.linear = expanded
        self.class_ids = old_ids + tuple(new_class_ids)
        return HeadExpansion(old_ids, tuple(new_class_ids), self.class_ids)
