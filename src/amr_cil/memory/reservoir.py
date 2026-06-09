from dataclasses import dataclass
import random
from collections.abc import Callable
from typing import Hashable

import torch


@dataclass
class ReplayItem:
    iq: torch.Tensor
    target: int
    snr: float
    sample_id: int
    logits: torch.Tensor | None = None
    logit_class_ids: tuple[int, ...] | None = None


class ReservoirMemory:
    """Reservoir sampler that observes each globally identified sample once."""

    def __init__(self, capacity: int, seed: int) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.capacity = capacity
        self.seen = 0
        self.items: list[ReplayItem] = []
        self._observed_sample_ids: set[int] = set()
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def add(self, item: ReplayItem) -> bool:
        if item.sample_id in self._observed_sample_ids:
            return False
        self._observed_sample_ids.add(item.sample_id)
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
            return True
        position = self.rng.randrange(self.seen)
        if position < self.capacity:
            self.items[position] = item
        return True

    def sample(self, size: int) -> list[ReplayItem]:
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError("sample size must be a non-negative integer")
        return self.rng.sample(self.items, min(size, len(self.items)))

    def sample_grouped(
        self,
        size: int,
        key: Callable[[ReplayItem], Hashable],
    ) -> list[ReplayItem]:
        """Sample from one random compatible group, such as equal logit shapes."""

        if not self.items:
            return []
        groups: dict[Hashable, list[ReplayItem]] = {}
        for item in self.items:
            groups.setdefault(key(item), []).append(item)
        selected_key = self.rng.choice(tuple(groups))
        selected = groups[selected_key]
        return self.rng.sample(selected, min(size, len(selected)))

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "items": self.items,
            "observed_sample_ids": self._observed_sample_ids,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["capacity"] != self.capacity:
            raise ValueError("memory capacity mismatch")
        self.seen = state["seen"]
        self.items = list(state["items"])
        self._observed_sample_ids = set(state["observed_sample_ids"])
        self.rng.setstate(state["rng_state"])
