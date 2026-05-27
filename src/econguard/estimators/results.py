# src/econguard/estimators/results.py
"""Estimation result containers for EconGuard."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, computed_field, model_validator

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

    # Primary fields (backward-compatible with existing code using point_estimate=)
    point_estimate: PointEstimate
    estimand: Estimand
    strategy: IdentificationStrategy
    estimator: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    # Phase 8 additions
    contract_id: str = ""
    n_units: int = 0
    n_periods: int = 0
    by_period: dict[str, Any] = Field(default_factory=dict)
    by_cohort: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalise_overall_alias(cls, data: Any) -> Any:
        """Accept either `overall=...` or `point_estimate=...` as constructor arg."""
        if isinstance(data, dict) and "overall" in data and "point_estimate" not in data:
            data = dict(data)
            data["point_estimate"] = data.pop("overall")
        return data

    @property
    def overall(self) -> PointEstimate:
        """Alias for point_estimate (Phase 8 API)."""
        return self.point_estimate
