# src/econguard/contracts/iv.py
"""Identification contract for Instrumental Variables designs."""
from __future__ import annotations

import warnings
from typing import Any, ClassVar, Literal

import polars as pl
from pydantic import Field, computed_field, model_validator

from econguard.contracts.base import IdentificationContract
from econguard.contracts.results import ValidationSuiteResult
from econguard.types import (
    Assumption,
    IdentificationStrategy,
    SignificanceLevel,
)


class IVContract(IdentificationContract):
    """
    Identification contract for Instrumental Variables designs.

    Supports:
    - Just-identified IV (one instrument per endogenous variable): 2SLS / LIML
    - Overidentified IV (more instruments than endogenous vars): 2SLS / GMM-IV
      with Sargan-Hansen overidentification test (Phase 2)

    The is_overidentified computed field controls whether the Sargan-Hansen
    J-test validator is run during the assumption battery.

    References:
    - Olea & Pflueger (2013): effective F-statistic for first-stage strength
    - Angrist & Imbens (1994): LATE interpretation under monotonicity
    """

    _strategy: ClassVar[IdentificationStrategy] = IdentificationStrategy.INSTRUMENTAL_VAR

    instruments: tuple[str, ...] = Field(
        description=(
            "Names of the instrument variables. Must not overlap with outcome_var, "
            "treatment_var, or exogenous_controls."
        )
    )
    endogenous_vars: tuple[str, ...] = Field(
        description="Names of the endogenous regressors to be instrumented."
    )
    exogenous_controls: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Names of included exogenous control variables.",
    )
    estimator_preference: Literal["2SLS", "LIML", "GMM-IV"] = "2SLS"

    # ── Computed fields ───────────────────────────────────────────────────────

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_overidentified(self) -> bool:
        """
        True when the system has more instruments than endogenous variables.
        Overidentified systems allow the Sargan-Hansen J-test for instrument validity.
        """
        return len(self.instruments) > len(self.endogenous_vars)

    # ── Cross-field validators ────────────────────────────────────────────────

    @model_validator(mode="after")
    def check_instruments_non_empty(self) -> IVContract:
        """At least one instrument must be declared."""
        if not self.instruments:
            raise ValueError(
                "IVContract requires at least one instrument. "
                "Provide instrument variable names in the `instruments` field."
            )
        return self

    @model_validator(mode="after")
    def check_endogenous_vars_non_empty(self) -> IVContract:
        """At least one endogenous variable must be declared."""
        if not self.endogenous_vars:
            raise ValueError(
                "IVContract requires at least one endogenous variable. "
                "Provide endogenous variable names in the `endogenous_vars` field."
            )
        return self

    @model_validator(mode="after")
    def check_no_variable_overlap(self) -> IVContract:
        """
        Instruments must not overlap with the outcome, treatment, or exogenous controls.
        Overlap would indicate the instrument enters the structural equation directly,
        violating the exclusion restriction.
        """
        forbidden: set[str] = {self.outcome_var, self.treatment_var}
        forbidden.update(self.exogenous_controls)
        overlap = set(self.instruments) & forbidden
        if overlap:
            raise ValueError(
                f"Variable overlap detected between instruments and reserved variables: "
                f"{sorted(overlap)}. "
                "Instruments must not appear in outcome_var, treatment_var, or "
                "exogenous_controls — this would violate the exclusion restriction."
            )
        return self

    @model_validator(mode="after")
    def check_monotonicity_with_multiple_instruments(self) -> IVContract:
        """
        Warn when INSTRUMENT_MONOTONICITY is declared with multiple instruments.
        The scalar LATE interpretation (Angrist & Imbens 1994) requires a single
        instrument. With multiple instruments, LATE is only defined under additional
        structural assumptions about the complier population.
        """
        if (
            Assumption.INSTRUMENT_MONOTONICITY in self.assumptions
            and len(self.instruments) > 1
        ):
            warnings.warn(
                f"INSTRUMENT_MONOTONICITY declared with {len(self.instruments)} instruments. "
                "The scalar LATE interpretation (Angrist & Imbens 1994) requires a single "
                "instrument. With multiple instruments, LATE requires additional assumptions "
                "about the complier population. Consider using 2SLS without the monotonicity "
                "assumption, or reduce to a single instrument.",
                UserWarning,
                stacklevel=2,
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
        """Run the full IV assumption validation battery via ValidationSuite."""
        from econguard.validators.suite import ValidationSuite

        return ValidationSuite(self, data).run(
            significance_level=significance_level,
            fail_fast=fail_fast,
            verbose=verbose,
        )

    def build_estimator(self, data: pl.DataFrame) -> Any:
        """Dispatch to the appropriate IV estimator. Implemented in Phase 3."""
        raise NotImplementedError(
            "IVContract.build_estimator() is implemented in Phase 3. "
            f"Preference: {self.estimator_preference}. "
            f"Overidentified: {self.is_overidentified}."
        )
