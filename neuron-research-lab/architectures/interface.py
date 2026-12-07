"""Minimal common interface for benchmark adapters."""
from abc import ABC, abstractmethod

class SequenceModel(ABC):
    @abstractmethod
    def fit(self, sequences):
        """Update model state from a sequence collection and return self."""
    @abstractmethod
    def predict(self, sequences):
        """Return next-token predictions aligned with sequence[1:]."""
    @property
    @abstractmethod
    def parameter_count(self):
        """Return trainable parameter count, or explicitly documented state size."""
