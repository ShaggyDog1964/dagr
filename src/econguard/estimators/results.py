# src/econguard/estimators/results.py
"""Estimation result containers for EconGuard."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, computed_field

from econguard.types import Estimand, IdentificationStrategy


class PointEstimate(BaseModel):
    """A single causal point estimate with inferential statistics."""

    model_config = {"frozen": True}

    value: float
    std_err: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_obs: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_significant(self) -> bool:
        """True if p_value < 0.05 (hard-coded alpha)."""
        return self.p_value < 0.05


class EconGuardResults(BaseModel):
    """Structured output from a causal estimator, ready for sensitivity analysis."""

    model_config = {"frozen": True}

    point_estimate: PointEstimate
    estimand: Estimand
    strategy: IdentificationStrategy
    estimator: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
