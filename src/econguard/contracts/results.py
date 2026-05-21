# src/econguard/contracts/results.py
"""Validation result models for EconGuard identification contracts."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, computed_field

from econguard.types import Assumption, PValue, Verdict


class ValidationResult(BaseModel):
    """The outcome of a single assumption test."""

    model_config = {"frozen": True}

    assumption: Assumption
    status: Verdict
    test_name: str
    statistic: float | None = None
    p_value: PValue | None = None
    degrees_freedom: int | None = None
    threshold: float | None = None
    interpretation: str  # plain-English, LLM-consumable
    recommendation: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        """True if the assumption test passed (VALID or VALID_CONDITIONAL)."""
        return self.status in (Verdict.VALID, Verdict.VALID_CONDITIONAL)


class ValidationSuiteResult(BaseModel):
    """Aggregate outcome of all assumption tests for one contract run."""

    model_config = {"frozen": True}

    contract_id: str
    strategy: str
    results: list[ValidationResult]
    verdict: Verdict
    tested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed_assumptions(self) -> list[Assumption]:
        """Assumptions that received an INVALID verdict."""
        return [r.assumption for r in self.results if r.status == Verdict.INVALID]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def marginal_assumptions(self) -> list[Assumption]:
        """Assumptions that received a VALID_CONDITIONAL verdict."""
        return [r.assumption for r in self.results if r.status == Verdict.VALID_CONDITIONAL]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float:
        """Fraction of assumptions that passed (VALID or VALID_CONDITIONAL)."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    def assert_valid(self, *, raise_on_fragile: bool = True) -> None:
        """
        Hard gate: raises IdentificationError if verdict is INVALID or (optionally) FRAGILE.

        Args:
            raise_on_fragile: If True (default), also raise on FRAGILE verdict.
                              Set False to allow proceeding with a fragility warning.
        """
        from econguard.exceptions import IdentificationError

        if self.verdict == Verdict.INVALID:
            failed = ", ".join(str(a) for a in self.failed_assumptions)
            raise IdentificationError(
                f"Identification INVALID. Failed assumptions: {failed}"
            )
        if raise_on_fragile and self.verdict == Verdict.FRAGILE:
            raise IdentificationError(
                "Identification FRAGILE. Run sensitivity analysis before proceeding."
            )
