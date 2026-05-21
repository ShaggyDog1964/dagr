# src/econguard/validators/base.py
"""Base classes and Protocol for EconGuard assumption validators."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import polars as pl

from econguard.contracts.results import ValidationResult
from econguard.types import Assumption, SignificanceLevel, Verdict


@runtime_checkable
class AssumptionValidator(Protocol):
    """
    Protocol for all EconGuard assumption validators.

    Each validator tests one causal assumption and returns a ValidationResult.
    Validators are stateless — all state arrives via keyword arguments to run().
    """

    assumption: Assumption

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        **kwargs: object,
    ) -> ValidationResult:
        """Execute the test and return a structured result."""
        ...


class BaseValidator:
    """
    Mixin providing shared _build_result() logic for all validators.

    Verdict mapping (stored in ValidationResult.status):
        passed=True, p_value=any  → VALID
        passed=False, p_value < 0.10 → INVALID   (strong statistical rejection)
        passed=False, p_value ≥ 0.10 → VALID_CONDITIONAL  (marginal; proceed with caveat)
        passed=False, p_value=None → VALID_CONDITIONAL   (no test possible; flag it)
    """

    assumption: Assumption

    def _build_result(
        self,
        *,
        passed: bool,
        p_value: float | None,
        statistic: float | None = None,
        metadata: dict[str, Any] | None = None,
        interpretation: str = "",
        recommendation: str | None = None,
    ) -> ValidationResult:
        """Construct a ValidationResult with status determined by p-value logic."""
        if passed:
            status = Verdict.VALID
        elif p_value is not None and p_value < 0.10:
            status = Verdict.INVALID
        else:
            status = Verdict.VALID_CONDITIONAL

        return ValidationResult(
            assumption=self.assumption,
            status=status,
            test_name=str(self.assumption),
            statistic=statistic,
            p_value=p_value,
            metadata=metadata or {},
            interpretation=interpretation,
            recommendation=recommendation,
        )
