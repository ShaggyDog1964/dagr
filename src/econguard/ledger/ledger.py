# src/econguard/ledger/ledger.py
"""
AuditLedger — immutable, content-addressed log of a single EconGuard session.

Each ledger records:
  - The contract that was validated
  - All events emitted during the session (validation results, estimates, sensitivity)
  - A SHA-256 content hash for tamper-evidence

Usage
-----
>>> with AuditLedger(contract, output_dir=Path("ledgers")) as ledger:
...     ledger.log_event("validation", {"passed": True})
...     ledger.log_event("estimation", {"beta": 0.42, "se": 0.08})

Or with the enriched API:
>>> with AuditLedger(contract, experiment_id="my_exp", ledger_path=Path("out.jsonld")) as ledger:
...     ledger.attach_preflight(preflight_result)
...     ledger.attach_results(estimation_results)
...     ledger.attach_sensitivity(rr_report)
>>> report = ledger.generate_report()
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from types import TracebackType

    from econguard.contracts.base import IdentificationContract
    from econguard.contracts.results import ValidationSuiteResult
    from econguard.estimators.results import EconGuardResults
    from econguard.ledger.report import IdentificationReport


class AuditLedger:
    """
    Context-manager audit ledger for a single EconGuard session.

    Parameters
    ----------
    contract
        The IdentificationContract being evaluated.
    output_dir
        Directory in which to write the ledger JSON file.
        Defaults to the current working directory.
    session_id
        Optional override for the session UUID (useful in tests for determinism).
    experiment_id
        Human-readable experiment identifier. Defaults to session_id.
    ledger_path
        Explicit output file path (overrides output_dir / session_id.json).
    """

    def __init__(
        self,
        contract: IdentificationContract,
        *,
        output_dir: Path | str | None = None,
        session_id: str | None = None,
        experiment_id: str | None = None,
        ledger_path: Path | str | None = None,
    ) -> None:
        self._contract = contract
        self._output_dir = Path(output_dir) if output_dir is not None else Path(".")
        self._explicit_ledger_path: Path | None = (
            Path(ledger_path) if ledger_path is not None else None
        )
        self.session_id: str = session_id or str(uuid.uuid4())
        self.experiment_id: str = experiment_id or self.session_id
        self.contract_id: str = contract.contract_id
        self.contract_type: str = type(contract).__name__
        self.events: list[dict[str, Any]] = []
        self.started_at: datetime | None = None
        self.completed_at: datetime | None = None
        self._ledger_path: Path | None = None

    # ── Context-manager protocol ───────────────────────────────────────────────

    def __enter__(self) -> AuditLedger:
        from econguard.contracts.guard import _set_active_contract

        self.started_at = datetime.now(tz=UTC)
        _set_active_contract(self._contract)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        from econguard.contracts.guard import _set_active_contract

        _set_active_contract(None)  # deactivate BEFORE writing ledger
        self.completed_at = datetime.now(tz=UTC)
        self._write_ledger()
        return False  # never suppress exceptions

    # ── Public API — low-level ─────────────────────────────────────────────────

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """
        Append an event to the ledger.

        Parameters
        ----------
        event_type
            Short label describing the event (e.g. "validation", "estimation",
            "sensitivity_oster", "sensitivity_rr", "sensitivity_spec_curve").
        payload
            Arbitrary key→value data associated with this event.
        """
        event: dict[str, Any] = {
            "event_type": event_type,
            "timestamp": datetime.now(tz=UTC).isoformat(),
            **payload,
        }
        self.events.append(event)

    @property
    def ledger_path(self) -> Path | None:
        """Path to the written ledger file; None until __exit__ has run."""
        return self._ledger_path

    # ── Public API — enriched ──────────────────────────────────────────────────

    def attach_preflight(self, preflight: ValidationSuiteResult) -> None:
        """
        Log a complete ValidationSuiteResult as a structured preflight event.

        Parameters
        ----------
        preflight
            The result of contract.validate(data).
        """
        self.log_event(
            "validation",
            {
                "contract_id": preflight.contract_id,
                "verdict": preflight.verdict.value,
                "n_checks": len(preflight.results),
                "n_passed": sum(1 for r in preflight.results if r.passed),
                "failed_assumptions": [str(a) for a in preflight.failed_assumptions],
                "marginal_assumptions": [str(a) for a in preflight.marginal_assumptions],
                "pass_rate": preflight.pass_rate,
                "overall_passed": preflight.verdict.value in ("valid", "valid_conditional"),
                "strategy": preflight.strategy,
            },
        )

    def attach_results(self, results: EconGuardResults) -> None:
        """
        Log an EconGuardResults as a structured estimation event.

        Parameters
        ----------
        results
            Estimation output with point estimate, SE, p-value, etc.
        """
        pe = results.point_estimate
        self.log_event(
            "estimation",
            {
                "estimator": results.estimator,
                "estimand": results.estimand.value,
                "estimate": pe.value,
                "std_err": pe.std_err,
                "p_value": pe.p_value,
                "n_obs": pe.n_obs,
                "is_significant": pe.is_significant,
                "ci_lower": pe.ci_lower,
                "ci_upper": pe.ci_upper,
            },
        )

    def attach_sensitivity(self, report: Any) -> None:
        """
        Log a sensitivity analysis report (Oster, Rambachan-Roth, or SpecCurve).

        Dispatches on report type to produce the appropriate event_type.

        Parameters
        ----------
        report
            One of OsterReport, RambachanRothReport, or SpecCurveReport.
        """
        from econguard.sensitivity.oster import OsterReport
        from econguard.sensitivity.rambachan_roth import RambachanRothReport
        from econguard.sensitivity.spec_curve import SpecCurveReport

        if isinstance(report, RambachanRothReport):
            self.log_event(
                "sensitivity_rr",
                {
                    "breakdown_m_bar": report.breakdown_m_bar,
                    "pre_period_max_abs": report.pre_period_max_abs,
                    "n_bands": len(report.bands),
                    "interpretation": report.interpretation,
                    "verdict": report.verdict.value,
                },
            )
        elif isinstance(report, OsterReport):
            self.log_event(
                "sensitivity_oster",
                {
                    "delta": report.delta,
                    "r2_max": report.r2_max,
                    "is_robust": report.is_robust,
                    "interpretation": report.interpretation,
                    "verdict": "valid" if report.is_robust else "valid_conditional",
                },
            )
        elif isinstance(report, SpecCurveReport):
            self.log_event(
                "sensitivity_spec_curve",
                {
                    "n_specs": report.n_specs,
                    "median_estimate": report.median_estimate,
                    "share_significant": report.share_significant,
                    "share_positive": report.share_positive,
                    "interpretation": report.interpretation,
                },
            )
        else:
            # Fallback: log as generic sensitivity event
            self.log_event("sensitivity_other", {"report": str(report)})

    def generate_report(self) -> IdentificationReport:
        """
        Generate an IdentificationReport from this ledger.

        Must be called after the context manager has exited (ledger file written).
        If called before exit, writes the ledger immediately.

        Returns
        -------
        IdentificationReport
            Structured, LLM-ready summary of this session.
        """
        from econguard.ledger.report import IdentificationReport

        if self._ledger_path is None:
            # Force-write if not yet done (e.g. called outside context)
            if self.completed_at is None:
                self.completed_at = datetime.now(tz=UTC)
            self._write_ledger()

        return IdentificationReport.from_ledger(self._ledger_path)  # type: ignore[arg-type]

    # ── Internal ───────────────────────────────────────────────────────────────

    def _write_ledger(self) -> None:
        """
        Write the ledger to disk using content-addressed integrity.

        Algorithm
        ---------
        1. Build ledger_data dict WITHOUT 'content_hash'.
        2. Serialize with json.dumps(indent=2, default=str).
        3. Compute SHA-256 of the raw bytes.
        4. Append 'content_hash' to ledger_data.
        5. Write the final dict to disk.
        """
        contract_snapshot: dict[str, Any] = json.loads(
            self._contract.model_dump_json()
        )

        ledger_data: dict[str, Any] = {
            "schema_version": "1.0",
            "session_id": self.session_id,
            "experiment_id": self.experiment_id,
            "contract_id": self.contract_id,
            "contract_type": self.contract_type,
            "contract_snapshot": contract_snapshot,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": (
                self.completed_at.isoformat() if self.completed_at else None
            ),
            "events": self.events,
        }

        # Step a-c: hash without content_hash key
        raw: str = json.dumps(ledger_data, indent=2, default=str)
        hash_val: str = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()

        # Step d-e: append hash and write
        ledger_data["content_hash"] = hash_val
        final_json: str = json.dumps(ledger_data, indent=2, default=str)

        if self._explicit_ledger_path is not None:
            self._ledger_path = self._explicit_ledger_path
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{self.session_id}.json"
            self._ledger_path = self._output_dir / filename

        self._ledger_path.write_text(final_json)

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        n = len(self.events)
        return (
            f"AuditLedger(contract_id={self.contract_id!r}, "
            f"session_id={self.session_id!r}, events={n})"
        )
