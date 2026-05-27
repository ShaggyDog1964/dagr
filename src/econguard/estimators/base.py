# src/econguard/estimators/base.py
"""Abstract base class for all EconGuard estimators."""
from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl

from econguard.estimators.results import EconGuardResults


class BaseEstimator(ABC):
    """Abstract base for all EconGuard causal estimators."""

    @abstractmethod
    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        """Fit the estimator on *data* and return structured results."""
        ...

    @property
    @abstractmethod
    def estimator_name(self) -> str:
        """Human-readable estimator name (used in EconGuardResults.estimator)."""
        ...
