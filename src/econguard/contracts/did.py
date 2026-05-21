# src/econguard/contracts/did.py
"""Identification contract for Difference-in-Differences designs."""
from __future__ import annotations

from typing import Any, ClassVar

import polars as pl
from pydantic import Field, model_validator

from econguard.contracts.base import IdentificationContract
from econguard.contracts.results import ValidationSuiteResult
from econguard.sensitivity.config import SensitivityConfig
from econguard.types import (
    Assumption,
    IdentificationStrategy,
    SignificanceLevel,
    TreatmentTiming,
)


class DiffInDiffContract(IdentificationContract):
    """
    Identification contract for Difference-in-Differences designs.

    Supports three design variants:
    - Sharp two-period DiD (canonical 2×2): treatment_timing=SHARP
    - Staggered adoption (multiple cohorts): treatment_timing=STAGGERED
      → dispatches Callaway & Sant'Anna (2021) estimator
    - Conditional parallel trends (with covariates): PARALLEL_TRENDS_CONDITIONAL
      → doubly-robust IPW-OR estimator

    All variants require ≥ 3 pre-treatment periods for Rambachan-Roth honest
    sensitivity analysis (Phase 3).
    """

    _strategy: ClassVar[IdentificationStrategy] = IdentificationStrategy.DIFF_IN_DIFF

    treatment_timing: TreatmentTiming = TreatmentTiming.SHARP
    pre_periods: tuple[int, ...] = Field(
        description=(
            "Relative pre-treatment periods (negative integers), e.g. (-4, -3, -2, -1). "
            "Minimum 3 periods required for Rambachan-Roth sensitivity analysis."
        )
    )
    post_periods: tuple[int, ...] = Field(
        description=(
            "Relative post-treatment periods (non-negative integers), e.g. (0, 1, 2, 3)."
        )
    )
    treatment_date_var: str | None = Field(
        default=None,
        description=(
            "Column containing unit-level treatment adoption date. "
            "Required when treatment_timing=STAGGERED."
        ),
    )
    cluster_var: str | None = Field(
        default=None,
        description="Clustering variable for standard errors. Defaults to unit_var.",
    )
    anticipation_periods: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of periods before the nominal treatment date that anticipation "
            "effects are permitted. Set > 0 to test a wider anticipation window."
        ),
    )
    sensitivity_config: SensitivityConfig | None = Field(
        default=None,
        description=(
            "Optional sensitivity analysis configuration. "
            "Attach RRConfig, OsterConfig, or SpecificationUniverse here."
        ),
    )

    # ── Cross-field validators ────────────────────────────────────────────────

    @model_validator(mode="after")
    def check_staggered_requires_date_var(self) -> DiffInDiffContract:
        """Staggered DiD requires a column identifying each unit's adoption date."""
        if (
            self.treatment_timing == TreatmentTiming.STAGGERED
            and self.treatment_date_var is None
        ):
            raise ValueError(
                "Staggered DiD requires `treatment_date_var` to identify cohorts. "
                "Set `treatment_date_var` to the column containing unit-level adoption dates."
            )
        return self

    @model_validator(mode="after")
    def check_conditional_requires_covariates(self) -> DiffInDiffContract:
        """Conditional parallel trends without covariates is a logical contradiction."""
        if (
            Assumption.PARALLEL_TRENDS_CONDITIONAL in self.assumptions
            and not self.covariates
        ):
            raise ValueError(
                "Assumption.PARALLEL_TRENDS_CONDITIONAL requires at least one covariate. "
                "Provide `covariates` or switch to Assumption.PARALLEL_TRENDS."
            )
        return self

    @model_validator(mode="after")
    def check_rr_requires_three_pre_periods(self) -> DiffInDiffContract:
        """Rambachan-Roth sensitivity analysis requires ≥ 3 pre-treatment periods."""
        if len(self.pre_periods) < 3:
            raise ValueError(
                f"At least 3 pre-treatment periods required for honest sensitivity analysis. "
                f"Got {len(self.pre_periods)}: {self.pre_periods}. "
                "Add more pre-periods or remove from sensitivity config."
            )
        return self

    @model_validator(mode="after")
    def check_assumptions_coherent(self) -> DiffInDiffContract:
        """Cannot declare both unconditional and conditional parallel trends simultaneously."""
        if (
            Assumption.PARALLEL_TRENDS in self.assumptions
            and Assumption.PARALLEL_TRENDS_CONDITIONAL in self.assumptions
        ):
            raise ValueError(
                "Mutually exclusive assumptions: declare either PARALLEL_TRENDS or "
                "PARALLEL_TRENDS_CONDITIONAL, not both. "
                "Use PARALLEL_TRENDS_CONDITIONAL when conditioning on covariates."
            )
        return self

    # ── Abstract method stubs (implemented in Phase 2 and Phase 3) ───────────

    def validate(  # type: ignore[override]  # shadows deprecated Pydantic v1-compat classmethod
        self,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        fail_fast: bool = False,
        verbose: bool = True,
    ) -> ValidationSuiteResult:
        """Run the full DiD assumption validation battery via ValidationSuite."""
        from econguard.validators.suite import ValidationSuite

        return ValidationSuite(self, data).run(
            significance_level=significance_level,
            fail_fast=fail_fast,
            verbose=verbose,
        )

    def build_estimator(self, data: pl.DataFrame) -> Any:
        """Dispatch to the appropriate DiD estimator. Implemented in Phase 3."""
        raise NotImplementedError(
            "DiffInDiffContract.build_estimator() is implemented in Phase 3 "
            "(estimator dispatch). Timing dispatches: SHARP → TWFE, "
            "STAGGERED → Callaway-Sant'Anna."
        )
