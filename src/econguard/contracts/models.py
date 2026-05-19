"""Pydantic models for causal identification contracts."""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class Estimand(StrEnum):
    ATT = "ATT"    # Average Treatment effect on the Treated
    ATE = "ATE"    # Average Treatment Effect
    ATU = "ATU"    # Average Treatment effect on the Untreated
    LATE = "LATE"  # Local Average Treatment Effect
    CATE = "CATE"  # Conditional Average Treatment Effect


class TreatmentTiming(StrEnum):
    SHARP = "SHARP"          # Single cohort treated at the same time
    STAGGERED = "STAGGERED"  # Multiple cohorts treated at different times


class Assumption(BaseModel):
    name: str = Field(..., description="Short identifier, e.g. 'parallel_trends'")
    description: str = Field(..., description="Human-readable justification")
    testable: bool = Field(
        default=True,
        description="Whether this assumption can be empirically tested",
    )
    test_strategy: str | None = Field(
        default=None,
        description="How to test the assumption, if testable",
    )


class DiffInDiffContract(BaseModel):
    estimand: Estimand = Field(
        ...,
        description="The causal estimand this design is targeting",
    )
    treatment_var: str = Field(
        ...,
        description="Column name for the binary treatment indicator",
    )
    outcome_var: str = Field(
        ...,
        description="Column name for the outcome of interest",
    )
    time_var: str = Field(
        ...,
        description="Column name for the time period (integer or date)",
    )
    unit_var: str = Field(
        ...,
        description="Column name for the cross-sectional unit identifier",
    )
    treatment_timing: TreatmentTiming = Field(
        ...,
        description="Whether treatment is assigned all at once or in staggered cohorts",
    )
    assumptions: list[Assumption] = Field(
        default_factory=list,
        description="Identifying assumptions required for causal interpretation",
    )
    covariates: list[str] = Field(
        default_factory=list,
        description="Additional control variables included in the specification",
    )
    pre_periods: list[int] = Field(
        ...,
        min_length=1,
        description="Ordered list of pre-treatment time periods (e.g. [-3, -2, -1])",
    )
    post_periods: list[int] = Field(
        ...,
        min_length=1,
        description="Ordered list of post-treatment time periods (e.g. [0, 1, 2])",
    )

    @model_validator(mode="after")
    def validate_period_separation(self) -> DiffInDiffContract:
        """Ensure pre and post periods do not overlap."""
        pre = set(self.pre_periods)
        post = set(self.post_periods)
        overlap = pre & post
        if overlap:
            raise ValueError(
                f"pre_periods and post_periods must not overlap. "
                f"Overlapping values: {sorted(overlap)}"
            )
        return self

    @model_validator(mode="after")
    def validate_distinct_columns(self) -> DiffInDiffContract:
        """Ensure core column names are all distinct."""
        core_cols = {
            self.treatment_var,
            self.outcome_var,
            self.time_var,
            self.unit_var,
        }
        if len(core_cols) < 4:
            raise ValueError(
                "treatment_var, outcome_var, time_var, and unit_var must all be distinct."
            )
        for cov in self.covariates:
            if cov in core_cols:
                raise ValueError(
                    f"Covariate '{cov}' conflicts with a core column name."
                )
        return self
