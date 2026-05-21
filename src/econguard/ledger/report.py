# src/econguard/ledger/report.py
"""
IdentificationReport — LLM-optimised structured summary of an EconGuard session.

Reads a ledger JSON file written by AuditLedger and extracts:
  - Contract metadata
  - Validation summary
  - Estimation summary
  - Sensitivity analysis summaries (Oster, RR, spec-curve)
  - An auto-generated human-readable interpretation

IMPORTANT: This module must NOT import econguard.ledger.ledger to avoid a
circular dependency.  It reads ledger data from disk as plain dicts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# ── Section models ─────────────────────────────────────────────────────────────


class ValidationSection(BaseModel):
    """Summary of assumption validation results extracted from ledger events."""

    model_config = {"frozen": True}

    n_checks: int = 0
    n_passed: int = 0
    n_failed: int = 0
    failed_assumptions: list[str] = Field(default_factory=list)
    overall_passed: bool = False


class EstimationSection(BaseModel):
    """Summary of point estimate extracted from ledger events."""

    model_config = {"frozen": True}

    estimator: str = ""
    estimate: float | None = None
    std_err: float | None = None
    p_value: float | None = None
    n_obs: int | None = None
    is_significant: bool = False


class OsterSection(BaseModel):
    """Summary of Oster δ sensitivity extracted from ledger events."""

    model_config = {"frozen": True}

    delta: float | None = None
    r2_max: float | None = None
    is_robust: bool = False
    interpretation: str = ""


class RambachanRothSection(BaseModel):
    """Summary of Rambachan-Roth sensitivity extracted from ledger events."""

    model_config = {"frozen": True}

    breakdown_m_bar: float | None = None
    pre_period_max_abs: float | None = None
    n_bands: int = 0
    interpretation: str = ""


class SpecCurveSection(BaseModel):
    """Summary of specification curve extracted from ledger events."""

    model_config = {"frozen": True}

    n_specs: int = 0
    median_estimate: float | None = None
    share_significant: float | None = None
    share_positive: float | None = None
    interpretation: str = ""


# ── Main report ────────────────────────────────────────────────────────────────


class IdentificationReport(BaseModel):
    """
    Structured, LLM-ready summary of a complete EconGuard identification session.

    Construct via :meth:`from_ledger` — do NOT instantiate directly in production.
    """

    model_config = {"frozen": True}

    # ── Provenance ─────────────────────────────────────────────────────────────
    session_id: str
    contract_id: str
    contract_type: str
    strategy: str
    estimand: str
    started_at: str
    completed_at: str
    content_hash: str
    n_events: int

    # ── Result sections ────────────────────────────────────────────────────────
    validation: ValidationSection = Field(default_factory=ValidationSection)
    estimation: EstimationSection = Field(default_factory=EstimationSection)
    oster: OsterSection | None = None
    rambachan_roth: RambachanRothSection | None = None
    spec_curve: SpecCurveSection | None = None

    # ── Human-readable summary ─────────────────────────────────────────────────
    interpretation: str = ""

    # ── Factory ────────────────────────────────────────────────────────────────

    @classmethod
    def from_ledger(cls, ledger_path: str | Path) -> IdentificationReport:
        """
        Build an IdentificationReport from a ledger JSON file.

        Parameters
        ----------
        ledger_path
            Path to a JSON file written by AuditLedger.__exit__.
        """
        raw: dict[str, Any] = json.loads(Path(ledger_path).read_text())
        events: list[dict[str, Any]] = raw.get("events", [])

        # ── Parse validation events ────────────────────────────────────────────
        validation = _parse_validation(events)

        # ── Parse estimation events ────────────────────────────────────────────
        estimation = _parse_estimation(events)

        # ── Parse sensitivity events (deferred imports, isinstance dispatch) ───
        oster_section = _parse_oster(events)
        rr_section = _parse_rr(events)
        spec_section = _parse_spec_curve(events)

        # ── Build interpretation ───────────────────────────────────────────────
        interpretation = _build_interpretation(
            validation, estimation, oster_section, rr_section, spec_section
        )

        snapshot: dict[str, Any] = raw.get("contract_snapshot", {})

        return cls(
            session_id=raw.get("session_id", ""),
            contract_id=raw.get("contract_id", ""),
            contract_type=raw.get("contract_type", ""),
            strategy=snapshot.get("strategy", raw.get("contract_type", "")),
            estimand=snapshot.get("estimand", ""),
            started_at=raw.get("started_at", ""),
            completed_at=raw.get("completed_at", ""),
            content_hash=raw.get("content_hash", ""),
            n_events=len(events),
            validation=validation,
            estimation=estimation,
            oster=oster_section,
            rambachan_roth=rr_section,
            spec_curve=spec_section,
            interpretation=interpretation,
        )

    def to_markdown(self) -> str:
        """Return a Markdown-formatted identification report."""
        lines: list[str] = [
            "# EconGuard Identification Report",
            "",
            f"**Contract:** `{self.contract_id}`  ",
            f"**Session:** `{self.session_id}`  ",
            f"**Strategy:** {self.strategy}  ",
            f"**Estimand:** {self.estimand}  ",
            "",
            "## Validation",
            f"- Checks: {self.validation.n_checks}",
            f"- Passed: {self.validation.n_passed}",
            f"- Failed: {self.validation.n_failed}",
        ]
        if self.validation.failed_assumptions:
            lines.append(
                f"- Failed assumptions: {', '.join(self.validation.failed_assumptions)}"
            )

        if self.estimation.estimate is not None:
            lines += [
                "",
                "## Estimation",
                f"- Estimator: {self.estimation.estimator}",
                f"- Estimate: {self.estimation.estimate:.4f}",
                f"- SE: {self.estimation.std_err}",
                f"- p-value: {self.estimation.p_value}",
                f"- Significant: {self.estimation.is_significant}",
            ]

        if self.oster is not None:
            lines += [
                "",
                "## Oster δ Sensitivity",
                f"- δ = {self.oster.delta}",
                f"- Robust: {self.oster.is_robust}",
                f"- {self.oster.interpretation}",
            ]

        if self.rambachan_roth is not None:
            lines += [
                "",
                "## Rambachan-Roth Sensitivity",
                f"- Breakdown M̄ = {self.rambachan_roth.breakdown_m_bar}",
                f"- {self.rambachan_roth.interpretation}",
            ]

        if self.spec_curve is not None:
            lines += [
                "",
                "## Specification Curve",
                f"- Specs: {self.spec_curve.n_specs}",
                f"- Median estimate: {self.spec_curve.median_estimate}",
                f"- {self.spec_curve.interpretation}",
            ]

        lines += ["", "## Summary", f"{self.interpretation}"]
        return "\n".join(lines)


# ── Private parsers ────────────────────────────────────────────────────────────


def _parse_validation(events: list[dict[str, Any]]) -> ValidationSection:
    """Extract the most recent validation event, if any."""
    for ev in reversed(events):
        if ev.get("event_type") == "validation":
            failed = ev.get("failed_assumptions", [])
            n_checks = ev.get("n_checks", 0)
            n_passed = ev.get("n_passed", 0)
            return ValidationSection(
                n_checks=n_checks,
                n_passed=n_passed,
                n_failed=n_checks - n_passed,
                failed_assumptions=list(failed),
                overall_passed=ev.get("overall_passed", False),
            )
    return ValidationSection()


def _parse_estimation(events: list[dict[str, Any]]) -> EstimationSection:
    """Extract the most recent estimation event, if any."""
    for ev in reversed(events):
        if ev.get("event_type") == "estimation":
            return EstimationSection(
                estimator=ev.get("estimator", ""),
                estimate=ev.get("estimate"),
                std_err=ev.get("std_err"),
                p_value=ev.get("p_value"),
                n_obs=ev.get("n_obs"),
                is_significant=ev.get("is_significant", False),
            )
    return EstimationSection()


def _parse_oster(events: list[dict[str, Any]]) -> OsterSection | None:
    """Extract Oster sensitivity event, if any."""
    for ev in reversed(events):
        if ev.get("event_type") == "sensitivity_oster":
            return OsterSection(
                delta=ev.get("delta"),
                r2_max=ev.get("r2_max"),
                is_robust=ev.get("is_robust", False),
                interpretation=ev.get("interpretation", ""),
            )
    return None


def _parse_rr(events: list[dict[str, Any]]) -> RambachanRothSection | None:
    """Extract Rambachan-Roth sensitivity event, if any."""
    for ev in reversed(events):
        if ev.get("event_type") == "sensitivity_rr":
            return RambachanRothSection(
                breakdown_m_bar=ev.get("breakdown_m_bar"),
                pre_period_max_abs=ev.get("pre_period_max_abs"),
                n_bands=ev.get("n_bands", 0),
                interpretation=ev.get("interpretation", ""),
            )
    return None


def _parse_spec_curve(events: list[dict[str, Any]]) -> SpecCurveSection | None:
    """Extract specification curve event, if any."""
    for ev in reversed(events):
        if ev.get("event_type") == "sensitivity_spec_curve":
            return SpecCurveSection(
                n_specs=ev.get("n_specs", 0),
                median_estimate=ev.get("median_estimate"),
                share_significant=ev.get("share_significant"),
                share_positive=ev.get("share_positive"),
                interpretation=ev.get("interpretation", ""),
            )
    return None


def _build_interpretation(
    validation: ValidationSection,
    estimation: EstimationSection,
    oster: OsterSection | None,
    rr: RambachanRothSection | None,
    spec: SpecCurveSection | None,
) -> str:
    """Compose a plain-English summary from all sections."""
    parts: list[str] = []

    if validation.n_checks > 0:
        if validation.overall_passed:
            parts.append(
                f"All {validation.n_checks} assumption checks passed."
            )
        else:
            parts.append(
                f"{validation.n_failed}/{validation.n_checks} assumption checks failed."
            )

    if estimation.estimate is not None:
        sig = "significant" if estimation.is_significant else "not significant"
        parts.append(
            f"Estimated effect: {estimation.estimate:.4f} "
            f"(SE={estimation.std_err}, {sig})."
        )

    if oster is not None and oster.delta is not None:
        robust_str = "robust" if oster.is_robust else "not robust"
        parts.append(f"Oster δ={oster.delta:.4f} ({robust_str} to unobservable selection).")

    if rr is not None:
        if rr.breakdown_m_bar is None:
            parts.append("Rambachan-Roth: fully robust across all tested M̄ values.")
        elif rr.breakdown_m_bar == 0.0:
            parts.append("Rambachan-Roth: CI includes zero even at M̄=0.")
        else:
            parts.append(
                f"Rambachan-Roth breakdown at M̄={rr.breakdown_m_bar}."
            )

    if spec is not None:
        parts.append(
            f"Specification curve ({spec.n_specs} specs): "
            f"median={spec.median_estimate}, "
            f"{spec.share_significant:.1%} significant." if spec.share_significant is not None
            else f"Specification curve: {spec.n_specs} specs."
        )

    return " ".join(parts) if parts else "No results recorded."
