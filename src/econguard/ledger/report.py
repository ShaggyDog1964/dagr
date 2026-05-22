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

from econguard.types import Verdict

# ── Section models (legacy) ────────────────────────────────────────────────────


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


# ── New enriched section models ────────────────────────────────────────────────


class IdentificationSection(BaseModel):
    """Rich identification section for LLM consumption."""

    model_config = {"frozen": True}

    strategy: str = ""
    estimand: str = ""
    status: Verdict = Verdict.VALID
    recommendation: str = ""
    failed_assumptions: list[str] = Field(default_factory=list)
    marginal_assumptions: list[str] = Field(default_factory=list)


class EstimatesSection(BaseModel):
    """Point estimate summary for LLM consumption."""

    model_config = {"frozen": True}

    att_point_estimate: float | None = None
    std_err: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    p_value: float | None = None
    n_obs: int | None = None
    estimator: str = ""


class SensitivitySummary(BaseModel):
    """Consolidated sensitivity summary across all methods."""

    model_config = {"frozen": True}

    rr_verdict: Verdict | None = None
    rr_breakdown_m_bar: float | None = None
    rr_breakdown_interpretation: str = ""
    oster_delta: float | None = None
    oster_verdict: Verdict | None = None


# ── Main report ────────────────────────────────────────────────────────────────


class IdentificationReport(BaseModel):
    """
    Structured, LLM-ready summary of a complete EconGuard identification session.

    Construct via :meth:`from_ledger` — do NOT instantiate directly in production.
    """

    model_config = {"frozen": True}

    # ── Provenance ─────────────────────────────────────────────────────────────
    session_id: str
    experiment_id: str = ""
    contract_id: str
    contract_type: str
    strategy: str
    estimand: str
    started_at: str
    completed_at: str
    content_hash: str
    audit_hash: str = ""
    n_events: int

    # ── Enriched fields ────────────────────────────────────────────────────────
    overall_verdict: Verdict = Verdict.VALID
    identification: IdentificationSection = Field(
        default_factory=IdentificationSection
    )
    estimates: EstimatesSection | None = None
    sensitivity: SensitivitySummary = Field(default_factory=SensitivitySummary)

    # ── Legacy result sections ─────────────────────────────────────────────────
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
        snapshot: dict[str, Any] = raw.get("contract_snapshot", {})

        # ── Parse legacy sections ──────────────────────────────────────────────
        validation = _parse_validation(events)
        estimation = _parse_estimation(events)
        oster_section = _parse_oster(events)
        rr_section = _parse_rr(events)
        spec_section = _parse_spec_curve(events)

        # ── Parse enriched fields ──────────────────────────────────────────────
        overall_verdict = _parse_overall_verdict(events)
        identification = _parse_identification(events, snapshot, overall_verdict)
        estimates = _parse_estimates(events)
        sensitivity = _parse_sensitivity_summary(events)

        # ── Build interpretation ───────────────────────────────────────────────
        interpretation = _build_interpretation(
            validation, estimation, oster_section, rr_section, spec_section
        )

        content_hash = raw.get("content_hash", "")

        return cls(
            session_id=raw.get("session_id", ""),
            experiment_id=raw.get("experiment_id", raw.get("session_id", "")),
            contract_id=raw.get("contract_id", ""),
            contract_type=raw.get("contract_type", ""),
            strategy=snapshot.get("strategy", raw.get("contract_type", "")),
            estimand=snapshot.get("estimand", ""),
            started_at=raw.get("started_at", ""),
            completed_at=raw.get("completed_at", ""),
            content_hash=content_hash,
            audit_hash=content_hash,
            n_events=len(events),
            overall_verdict=overall_verdict,
            identification=identification,
            estimates=estimates,
            sensitivity=sensitivity,
            validation=validation,
            estimation=estimation,
            oster=oster_section,
            rambachan_roth=rr_section,
            spec_curve=spec_section,
            interpretation=interpretation,
        )

    # ── LLM output methods ─────────────────────────────────────────────────────

    def to_mcp_tool_response(self) -> dict[str, Any]:
        """
        Produce an MCP-compliant TextContent response for LLM agent consumption.

        Returns
        -------
        dict
            ``{"type": "text", "text": "<json string>"}`` containing the full
            structured report in the ``econguard/v1`` schema.
        """
        estimates_dict: dict[str, Any] | None = None
        if self.estimates is not None:
            estimates_dict = {
                "att_point_estimate": self.estimates.att_point_estimate,
                "std_err": self.estimates.std_err,
                "ci_lower": self.estimates.ci_lower,
                "ci_upper": self.estimates.ci_upper,
                "p_value": self.estimates.p_value,
                "n_obs": self.estimates.n_obs,
                "estimator": self.estimates.estimator,
            }

        sensitivity_dict: dict[str, Any] = {
            "rr_verdict": (
                self.sensitivity.rr_verdict.value
                if self.sensitivity.rr_verdict is not None
                else None
            ),
            "rr_breakdown_m_bar": self.sensitivity.rr_breakdown_m_bar,
            "rr_breakdown_interpretation": self.sensitivity.rr_breakdown_interpretation,
            "oster_delta": self.sensitivity.oster_delta,
            "oster_verdict": (
                self.sensitivity.oster_verdict.value
                if self.sensitivity.oster_verdict is not None
                else None
            ),
        }

        payload: dict[str, Any] = {
            "schema_version": "econguard/v1",
            "experiment_id": self.experiment_id,
            "contract_id": self.contract_id,
            "contract_type": self.contract_type,
            "audit_hash": self.audit_hash or self.content_hash,
            "overall_verdict": self.overall_verdict.value,
            "identification": {
                "strategy": self.identification.strategy,
                "estimand": self.identification.estimand,
                "status": self.identification.status.value,
                "recommendation": self.identification.recommendation,
                "failed_assumptions": self.identification.failed_assumptions,
                "marginal_assumptions": self.identification.marginal_assumptions,
            },
            "estimates": estimates_dict,
            "sensitivity": sensitivity_dict,
            "interpretation": self.interpretation,
        }

        return {"type": "text", "text": json.dumps(payload)}

    def to_jsonld(self) -> dict[str, Any]:
        """
        Return a W3C JSON-LD representation of this report.

        Returns
        -------
        dict
            JSON-LD document with ``@context``, ``@type``, and ``@id``.
        """
        return {
            "@context": {
                "eg": "https://econguard.dev/schema/v1/",
                "prov": "http://www.w3.org/ns/prov#",
            },
            "@type": "eg:IdentificationReport",
            "@id": self.audit_hash or self.content_hash,
            "prov:generatedAtTime": self.completed_at,
            "eg:sessionId": self.session_id,
            "eg:experimentId": self.experiment_id,
            "eg:contractId": self.contract_id,
            "eg:strategy": self.strategy,
            "eg:estimand": self.estimand,
            "eg:verdict": self.overall_verdict.value,
            "eg:nEvents": self.n_events,
        }

    def to_markdown(self) -> str:
        """Return a Markdown-formatted identification report."""
        lines: list[str] = [
            "# EconGuard Identification Report",
            "",
            f"**Contract:** `{self.contract_id}`  ",
            f"**Session:** `{self.session_id}`  ",
            f"**Strategy:** {self.strategy}  ",
            f"**Estimand:** {self.estimand}  ",
            f"**Verdict:** {self.overall_verdict.value}  ",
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


def _parse_overall_verdict(events: list[dict[str, Any]]) -> Verdict:
    """Extract overall verdict from the most recent validation event."""
    for ev in reversed(events):
        if ev.get("event_type") == "validation":
            verdict_str = ev.get("verdict", "valid")
            try:
                return Verdict(verdict_str)
            except ValueError:
                return Verdict.VALID
    return Verdict.VALID


def _parse_identification(
    events: list[dict[str, Any]],
    snapshot: dict[str, Any],
    overall_verdict: Verdict,
) -> IdentificationSection:
    """Build the enriched IdentificationSection."""
    failed: list[str] = []
    marginal: list[str] = []

    for ev in reversed(events):
        if ev.get("event_type") == "validation":
            failed = list(ev.get("failed_assumptions", []))
            marginal = list(ev.get("marginal_assumptions", []))
            break

    strategy = snapshot.get("strategy", "")
    estimand = snapshot.get("estimand", "")
    recommendation = _generate_recommendation(overall_verdict, failed)

    return IdentificationSection(
        strategy=strategy,
        estimand=estimand,
        status=overall_verdict,
        recommendation=recommendation,
        failed_assumptions=failed,
        marginal_assumptions=marginal,
    )


def _parse_estimates(events: list[dict[str, Any]]) -> EstimatesSection | None:
    """Extract estimation results if any estimation event exists."""
    for ev in reversed(events):
        if ev.get("event_type") == "estimation":
            return EstimatesSection(
                att_point_estimate=ev.get("estimate"),
                std_err=ev.get("std_err"),
                ci_lower=ev.get("ci_lower"),
                ci_upper=ev.get("ci_upper"),
                p_value=ev.get("p_value"),
                n_obs=ev.get("n_obs"),
                estimator=ev.get("estimator", ""),
            )
    return None


def _parse_sensitivity_summary(events: list[dict[str, Any]]) -> SensitivitySummary:
    """Build a consolidated sensitivity summary from all sensitivity events."""
    rr_verdict: Verdict | None = None
    rr_breakdown_m_bar: float | None = None
    rr_breakdown_interpretation: str = ""
    oster_delta: float | None = None
    oster_verdict: Verdict | None = None

    for ev in events:
        et = ev.get("event_type", "")
        if et == "sensitivity_rr" and rr_verdict is None:
            verdict_str = ev.get("verdict", "valid")
            try:
                rr_verdict = Verdict(verdict_str)
            except ValueError:
                rr_verdict = Verdict.VALID
            raw_bd = ev.get("breakdown_m_bar")
            rr_breakdown_m_bar = float(raw_bd) if raw_bd is not None else None
            rr_breakdown_interpretation = ev.get("interpretation", "")
        elif et == "sensitivity_oster" and oster_delta is None:
            oster_delta = ev.get("delta")
            verdict_str = ev.get("verdict", "valid")
            try:
                oster_verdict = Verdict(verdict_str)
            except ValueError:
                oster_verdict = Verdict.VALID

    return SensitivitySummary(
        rr_verdict=rr_verdict,
        rr_breakdown_m_bar=rr_breakdown_m_bar,
        rr_breakdown_interpretation=rr_breakdown_interpretation,
        oster_delta=oster_delta,
        oster_verdict=oster_verdict,
    )


def _generate_recommendation(verdict: Verdict, failed: list[str]) -> str:
    """Generate a human-readable recommendation from verdict and failed assumptions."""
    if verdict == Verdict.VALID:
        return (
            "All identification assumptions pass. Proceed with estimation and "
            "report results with standard caveats."
        )
    if verdict == Verdict.VALID_CONDITIONAL:
        return (
            "Some assumptions are marginal. Conduct Rambachan-Roth or Oster "
            "sensitivity analysis before reporting results."
        )
    if verdict == Verdict.INVALID:
        fails = ", ".join(failed[:3]) if failed else "one or more assumptions"
        return (
            f"Identification INVALID: {fails} failed. Do not use this estimate "
            "for causal inference without addressing these violations."
        )
    # FRAGILE
    return (
        "Identification is fragile. Sensitivity analysis is required before "
        "proceeding with estimation."
    )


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
