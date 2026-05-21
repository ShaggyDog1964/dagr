# tests/ledger/test_report.py
"""Tests for IdentificationReport."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.ledger.ledger import AuditLedger
from econguard.ledger.report import (
    EstimationSection,
    IdentificationReport,
    OsterSection,
    RambachanRothSection,
    SpecCurveSection,
    ValidationSection,
)
from econguard.types import Assumption, Estimand


def _make_contract() -> DiffInDiffContract:
    return DiffInDiffContract(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="id",
        assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
        pre_periods=(-3, -2, -1),
        post_periods=(0, 1, 2),
    )


def _write_ledger(
    tmp_path: Path,
    *,
    events: list[dict] | None = None,
    session_id: str = "test-session",
) -> Path:
    """Write a minimal ledger and return its path."""
    contract = _make_contract()
    with AuditLedger(contract, output_dir=tmp_path, session_id=session_id) as ledger:
        for ev in (events or []):
            ledger.log_event(ev["event_type"], {k: v for k, v in ev.items() if k != "event_type"})
    return ledger.ledger_path  # type: ignore[return-value]


class TestIdentificationReportFromLedger:
    def test_returns_report_instance(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert isinstance(report, IdentificationReport)

    def test_session_id_matches(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path, session_id="abc-123")
        report = IdentificationReport.from_ledger(path)
        assert report.session_id == "abc-123"

    def test_contract_id_matches(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        contract = _make_contract()
        report = IdentificationReport.from_ledger(path)
        assert report.contract_id == contract.contract_id

    def test_contract_type_matches(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert report.contract_type == "DiffInDiffContract"

    def test_content_hash_present(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert report.content_hash.startswith("sha256:")

    def test_n_events_correct(self, tmp_path: Path) -> None:
        events = [
            {"event_type": "validation", "n_checks": 3, "n_passed": 3, "overall_passed": True},
            {"event_type": "estimation", "estimate": 0.5, "std_err": 0.1},
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.n_events == 2

    def test_missing_ledger_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            IdentificationReport.from_ledger(tmp_path / "nonexistent.json")

    def test_report_is_frozen(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        with pytest.raises(Exception):
            report.session_id = "mutated"  # type: ignore[misc]


class TestValidationSection:
    def test_validation_parsed_from_event(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "validation",
                "n_checks": 4,
                "n_passed": 3,
                "overall_passed": False,
                "failed_assumptions": ["parallel_trends"],
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.validation.n_checks == 4
        assert report.validation.n_passed == 3
        assert report.validation.n_failed == 1
        assert report.validation.overall_passed is False

    def test_validation_defaults_when_no_event(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert report.validation.n_checks == 0
        assert report.validation.overall_passed is False

    def test_failed_assumptions_list(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "validation",
                "n_checks": 2,
                "n_passed": 0,
                "overall_passed": False,
                "failed_assumptions": ["parallel_trends", "no_anticipation"],
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert "parallel_trends" in report.validation.failed_assumptions

    def test_validation_section_frozen(self) -> None:
        vs = ValidationSection()
        with pytest.raises(Exception):
            vs.n_checks = 99  # type: ignore[misc]


class TestEstimationSection:
    def test_estimation_parsed_from_event(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "estimation",
                "estimator": "TWFE",
                "estimate": 0.42,
                "std_err": 0.08,
                "p_value": 0.001,
                "n_obs": 1000,
                "is_significant": True,
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.estimation.estimate == pytest.approx(0.42)
        assert report.estimation.estimator == "TWFE"
        assert report.estimation.is_significant is True

    def test_estimation_defaults_when_no_event(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert report.estimation.estimate is None

    def test_estimation_section_frozen(self) -> None:
        es = EstimationSection()
        with pytest.raises(Exception):
            es.estimate = 99.0  # type: ignore[misc]


class TestSensitivitySections:
    def test_oster_section_parsed(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "sensitivity_oster",
                "delta": 0.09375,
                "r2_max": 1.2,
                "is_robust": False,
                "interpretation": "delta < 1; not robust",
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.oster is not None
        assert report.oster.delta == pytest.approx(0.09375)
        assert report.oster.is_robust is False

    def test_rr_section_parsed(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "sensitivity_rr",
                "breakdown_m_bar": 1.0,
                "pre_period_max_abs": 0.3,
                "n_bands": 5,
                "interpretation": "breaks down at M=1",
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.rambachan_roth is not None
        assert report.rambachan_roth.breakdown_m_bar == pytest.approx(1.0)
        assert report.rambachan_roth.n_bands == 5

    def test_spec_curve_section_parsed(self, tmp_path: Path) -> None:
        events = [
            {
                "event_type": "sensitivity_spec_curve",
                "n_specs": 8,
                "median_estimate": 0.45,
                "share_significant": 0.75,
                "share_positive": 1.0,
                "interpretation": "8 specs, 75% significant",
            }
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert report.spec_curve is not None
        assert report.spec_curve.n_specs == 8
        assert report.spec_curve.share_significant == pytest.approx(0.75)

    def test_no_sensitivity_sections_when_absent(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert report.oster is None
        assert report.rambachan_roth is None
        assert report.spec_curve is None


class TestIdentificationReportInterpretation:
    def test_interpretation_nonempty(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        assert isinstance(report.interpretation, str)
        assert len(report.interpretation) > 0

    def test_interpretation_mentions_validation_when_present(self, tmp_path: Path) -> None:
        events = [
            {"event_type": "validation", "n_checks": 3, "n_passed": 3, "overall_passed": True}
        ]
        path = _write_ledger(tmp_path, events=events)
        report = IdentificationReport.from_ledger(path)
        assert "3" in report.interpretation

    def test_markdown_output_contains_contract_id(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        md = report.to_markdown()
        assert report.contract_id in md

    def test_markdown_output_contains_validation_header(self, tmp_path: Path) -> None:
        path = _write_ledger(tmp_path)
        report = IdentificationReport.from_ledger(path)
        md = report.to_markdown()
        assert "## Validation" in md
