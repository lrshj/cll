"""Continual-learning method implementations."""

from amr_cil.methods.base import ContinualMethod
from amr_cil.methods.finetune import FineTune

__all__ = ["ContinualMethod", "FineTune"]
