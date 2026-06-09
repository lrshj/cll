from abc import ABC, abstractmethod
from typing import Any

from amr_cil.data.types import SignalBatch
from amr_cil.methods.types import LossResult, MethodCapabilities, PreparedBatch


class ContinualMethod(ABC):
    """Lifecycle contract used by the shared continual-learning trainer."""

    capabilities = MethodCapabilities(families=frozenset())

    def before_task(self, **context: Any) -> None:
        pass

    def prepare_batch(
        self,
        current_batch: SignalBatch,
        **context: Any,
    ) -> PreparedBatch:
        return PreparedBatch(current=current_batch)

    @abstractmethod
    def compute_loss(
        self,
        prepared_batch: PreparedBatch,
        **context: Any,
    ) -> LossResult:
        raise RuntimeError("subclass must implement compute_loss")

    def modify_gradients(self, **context: Any) -> None:
        pass

    def after_update(self, prepared_batch: PreparedBatch, **context: Any) -> None:
        pass

    def after_task(self, **context: Any) -> None:
        pass

    def on_model_expanded(self, **context: Any) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise ValueError("method does not accept non-empty state")
