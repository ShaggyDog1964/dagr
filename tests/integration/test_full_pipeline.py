# tests/integration/test_full_pipeline.py
"""
End-to-end integration tests for the full EconGuard pipeline.

Tests the complete path:
  contract definition → assumption validation → [mock estimation results]
  → sensitivity analysis → AuditLedger → IdentificationReport → MCP response.

Uses DGP fixtures from tests/conftest.py. Real estimators are Phase 8;
EconGuardResults are constructed directly with analytically-motivated mock values.

Column conventions (from conftest.py):
  DiD panels : unit_id, year, treated, post, outcome
  IV panels  : unit_id, outcome, treatment, instrument, control
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.iv import IVContract
from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.exceptions import IdentificationError
from econguard.ledger.ledger import AuditLedger
from econguard.ledger.report import IdentificationReport
from econguard.sensitivity.config import SensitivityConfig
from econguard.sensitivity.oster import OsterConfig, OsterDelta
from econguard.sensitivity.rambachan_roth import RambachanRothSensitivity, RRConfig
from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    Verdict,
)

# ── Shared helpers ────────────────────────────────────────────────────────────


def make_did_contract(
    assumptions: frozenset[Assumption] | None = None,
) -> DiffInDiffContract:
    """Make a DiD contract matching conftest column names (unit_id, year, outcome)."""
    if assumptions is None:
        assumptions = frozenset([
            Assumption.PARALLEL_TRENDS,
            Assumption.NO_ANTICIPATION,
        ])
    return DiffInDiffContract(
        estimand=Estimand.ATT,
        outcome_var="outcome",
        treatment_var="treated",
        time_var="year",
        unit_var="unit_id",
        assumptions=assumptions,
        # conftest: 8 years (1-8), treat_time=5 → pre: years 1-4 → k=-4,-3,-2,-1
        pre_periods=(-4, -3, -2, -1),
        post_periods=(0, 1, 2, 3),
    )


def make_mock_results(
    contract: DiffInDiffContract,
    att: float = -0.047,
    att_se: float = 0.018,
    pre_period_max_abs: float = 0.03,
) -> EconGuardResults:
    """Construct mock EconGuardResults with analytically motivated values."""
    return EconGuardResults(
        point_estimate=PointEstimate(
            value=att,
            std_err=att_se,
            ci_lower=att - 1.96 * att_se,
            ci_upper=att + 1.96 * att_se,
            p_value=0.009,
            n_obs=1600,
        ),
        estimand=Estimand.ATT,
        strategy=IdentificationStrategy.DIFF_IN_DIFF,
        estimator="twfe_ols_mock",
        raw_metadata={"pre_period_max_abs": pre_period_max_abs},
    )


# ── DiD full pipeline tests ───────────────────────────────────────────────────


class TestDiDFullPipeline:
    """Full pipeline tests using DiD DGP fixtures."""

    def test_clean_panel_produces_valid_preflight(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Happy path: clean panel → preflight passes → ledger written."""
        contract = make_did_contract()
        ledger_path = tmp_path / "clean_ledger.json"

        with AuditLedger(
            contract=contract,
            experiment_id="integration_clean",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False, significance_level=0.01)
            ledger.attach_preflight(preflight)

        assert preflight.verdict in (Verdict.VALID, Verdict.VALID_CONDITIONAL), (
            f"Clean panel should pass. Got: {preflight.verdict}. "
            f"Results: {[(r.assumption, r.status, r.p_value) for r in preflight.results]}"
        )
        assert ledger_path.exists(), "Ledger file must be written on context exit"

    def test_pretrend_panel_flags_parallel_trends_violation(
        self, did_panel_with_pretrend: pl.DataFrame
    ) -> None:
        """Violation path: pre-trend panel → ParallelTrends fails or is marginal."""
        contract = make_did_contract(
            assumptions=frozenset([Assumption.PARALLEL_TRENDS])
        )
        preflight = contract.validate(did_panel_with_pretrend, verbose=False)
        # The pre-trend DGP has 0.15/period slope divergence → should not be VALID
        assert preflight.verdict in (Verdict.VALID_CONDITIONAL, Verdict.INVALID), (
            f"Pre-trend panel should fail parallel trends. Got: {preflight.verdict}"
        )

    def test_pretrend_panel_assert_valid_raises_identification_error(
        self, did_panel_with_pretrend: pl.DataFrame
    ) -> None:
        """assert_valid() must raise IdentificationError on INVALID verdict."""
        contract = make_did_contract(
            assumptions=frozenset([Assumption.PARALLEL_TRENDS])
        )
        preflight = contract.validate(did_panel_with_pretrend, verbose=False)
        if preflight.verdict == Verdict.INVALID:
            with pytest.raises(IdentificationError):
                preflight.assert_valid()
        else:
            # VALID_CONDITIONAL — not required to raise, but must not be fully VALID
            assert preflight.verdict != Verdict.VALID

    def test_ledger_file_is_valid_json_with_content_hash(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Ledger file must be valid JSON with content_hash and events."""
        contract = make_did_contract()
        ledger_path = tmp_path / "ledger.json"

        with AuditLedger(
            contract=contract,
            experiment_id="hash_test",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False)
            ledger.attach_preflight(preflight)

        raw = json.loads(ledger_path.read_text())
        assert raw["content_hash"].startswith("sha256:")
        assert len(raw["content_hash"]) == 7 + 64
        assert "events" in raw
        assert len(raw["events"]) >= 1
        assert raw["experiment_id"] == "hash_test"

    def test_full_pipeline_with_mock_results_and_sensitivity(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Full pipeline: validate → mock results → RR sensitivity → report."""
        contract = make_did_contract()
        ledger_path = tmp_path / "full_pipeline.json"

        with AuditLedger(
            contract=contract,
            experiment_id="full_pipeline_test",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False)
            ledger.attach_preflight(preflight)

            mock_results = make_mock_results(contract)
            ledger.attach_results(mock_results)

            rr_engine = RambachanRothSensitivity(
                RRConfig(m_bar_grid=(0.5, 1.0, 2.0))
            )
            rr_report = rr_engine.compute(mock_results, pre_period_max_abs=0.03)
            ledger.attach_sensitivity(rr_report)

        report = ledger.generate_report()

        assert isinstance(report, IdentificationReport)
        assert report.experiment_id == "full_pipeline_test"
        assert report.overall_verdict in list(Verdict)
        assert report.estimates is not None
        assert report.estimates.att_point_estimate == pytest.approx(-0.047)
        # RR report was attached — sensitivity section must have at least verdict
        assert (
            report.sensitivity.rr_breakdown_m_bar is not None
            or report.sensitivity.rr_verdict is not None
        )

    def test_mcp_tool_response_is_valid_json_with_required_keys(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """to_mcp_tool_response() must produce MCP-compliant JSON."""
        contract = make_did_contract()
        ledger_path = tmp_path / "mcp_test.json"

        with AuditLedger(
            contract=contract,
            experiment_id="mcp_test",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False)
            ledger.attach_preflight(preflight)

        report = ledger.generate_report()
        mcp_response = report.to_mcp_tool_response()

        assert isinstance(mcp_response, dict)
        assert mcp_response["type"] == "text"
        assert isinstance(mcp_response["text"], str)

        parsed = json.loads(mcp_response["text"])
        for key in (
            "schema_version", "experiment_id", "contract_id",
            "audit_hash", "identification", "overall_verdict",
        ):
            assert key in parsed, f"Required key missing from MCP response: {key}"

        assert parsed["schema_version"] == "econguard/v1"
        assert parsed["overall_verdict"] in [v.value for v in Verdict]

    def test_report_identification_section_structure(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """IdentificationReport.identification section has all required fields."""
        contract = make_did_contract()
        with AuditLedger(
            contract=contract,
            experiment_id="struct_test",
            ledger_path=tmp_path / "l.json",
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False)
            ledger.attach_preflight(preflight)

        report = ledger.generate_report()
        ident = report.identification

        # "difference_in_differences" contains "difference"
        assert "difference" in ident.strategy
        assert ident.estimand in [e.value for e in Estimand]
        assert isinstance(ident.failed_assumptions, list)
        assert isinstance(ident.marginal_assumptions, list)
        assert len(ident.recommendation) > 10

    def test_contract_serialize_and_reload_roundtrip(
        self, tmp_path: Path
    ) -> None:
        """Contract JSON roundtrip: to_file → from_file → same contract_id."""
        contract = make_did_contract()
        contract_path = tmp_path / "contract.json"
        contract.to_file(contract_path)
        reloaded = DiffInDiffContract.from_file(contract_path)
        assert reloaded.contract_id == contract.contract_id

    def test_multiple_assumptions_all_validated(
        self, did_clean_panel: pl.DataFrame
    ) -> None:
        """Contract with multiple assumptions runs ALL validators."""
        contract = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="outcome",
            treatment_var="treated",
            time_var="year",
            unit_var="unit_id",
            assumptions=frozenset([
                Assumption.PARALLEL_TRENDS,
                Assumption.NO_ANTICIPATION,
                Assumption.NO_ATTRITION_BIAS,
            ]),
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
        )
        preflight = contract.validate(did_clean_panel, verbose=False)
        assert len(preflight.results) >= 3

    def test_fail_fast_stops_early(
        self, did_panel_with_pretrend: pl.DataFrame
    ) -> None:
        """fail_fast=True must stop after first INVALID result (≤ full run count)."""
        contract = make_did_contract(
            assumptions=frozenset([
                Assumption.PARALLEL_TRENDS,
                Assumption.NO_ANTICIPATION,
            ])
        )
        preflight_ff = contract.validate(
            did_panel_with_pretrend, verbose=False, fail_fast=True
        )
        preflight_full = contract.validate(
            did_panel_with_pretrend, verbose=False, fail_fast=False
        )
        if preflight_full.verdict == Verdict.INVALID:
            assert len(preflight_ff.results) <= len(preflight_full.results)


# ── IV full pipeline tests ────────────────────────────────────────────────────


class TestIVFullPipeline:
    """Full pipeline tests using IV DGP fixtures."""

    def make_iv_contract(self) -> IVContract:
        return IVContract(
            estimand=Estimand.LATE,
            outcome_var="outcome",
            treatment_var="treatment",
            unit_var="unit_id",
            time_var="unit_id",  # cross-sectional; dummy
            assumptions=frozenset([
                Assumption.INSTRUMENT_RELEVANCE,
                Assumption.INSTRUMENT_EXCLUSION,
            ]),
            instruments=("instrument",),
            endogenous_vars=("treatment",),
            exogenous_controls=("control",),
        )

    def test_strong_instrument_passes_first_stage(
        self, iv_panel_strong_first_stage: pl.DataFrame
    ) -> None:
        """Strong instrument (F >> 10) → FirstStageValidator passes."""
        contract = self.make_iv_contract()
        preflight = contract.validate(iv_panel_strong_first_stage, verbose=False)

        first_stage_results = [
            r for r in preflight.results
            if r.assumption == Assumption.INSTRUMENT_RELEVANCE
        ]
        assert len(first_stage_results) == 1
        r = first_stage_results[0]
        assert r.metadata.get("effective_f", 0) > 10, (
            f"Strong instrument should have F > 10. Got: {r.metadata}"
        )
        assert r.passed

    def test_weak_instrument_fails_first_stage(
        self, iv_panel_weak_instrument: pl.DataFrame
    ) -> None:
        """Weak instrument (F < 10) → FirstStageValidator fails."""
        contract = self.make_iv_contract()
        preflight = contract.validate(iv_panel_weak_instrument, verbose=False)

        first_stage_results = [
            r for r in preflight.results
            if r.assumption == Assumption.INSTRUMENT_RELEVANCE
        ]
        assert len(first_stage_results) == 1
        r = first_stage_results[0]
        assert r.status != Verdict.VALID, (
            f"Weak instrument should fail. F = {r.metadata.get('effective_f')}, status={r.status}"
        )

    def test_iv_preflight_with_audit_ledger(
        self, iv_panel_strong_first_stage: pl.DataFrame, tmp_path: Path
    ) -> None:
        """IV pipeline: validate → ledger → report."""
        contract = self.make_iv_contract()
        ledger_path = tmp_path / "iv_ledger.json"

        with AuditLedger(
            contract=contract,
            experiment_id="iv_integration_test",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(iv_panel_strong_first_stage, verbose=False)
            ledger.attach_preflight(preflight)

        report = ledger.generate_report()
        assert report.experiment_id == "iv_integration_test"
        # "instrumental_variables" contains "instrumental"
        assert "instrumental" in report.identification.strategy
        raw = json.loads(ledger_path.read_text())
        assert raw["content_hash"].startswith("sha256:")


# ── Sensitivity integration tests ─────────────────────────────────────────────


class TestSensitivityIntegration:
    """Integration tests combining validation + sensitivity + ledger."""

    def test_oster_delta_runs_with_mock_inputs(self) -> None:
        """OsterDelta.compute() runs with mock beta and R² values without error."""
        contract = make_did_contract()
        mock_results = make_mock_results(contract)

        oster = OsterDelta(OsterConfig())
        report = oster.compute(
            mock_results,
            beta_short=-0.10,
            r2_short=0.05,
            r2_long=0.40,
        )
        assert isinstance(report.delta, float)
        assert report.is_robust in (True, False)
        assert len(report.interpretation) > 20

    def test_rr_sensitivity_attached_to_ledger_and_in_report(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """RR sensitivity results appear in IdentificationReport.sensitivity."""
        contract = make_did_contract()
        ledger_path = tmp_path / "rr_ledger.json"

        with AuditLedger(
            contract=contract,
            experiment_id="rr_integration",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_clean_panel, verbose=False)
            ledger.attach_preflight(preflight)

            mock_results = make_mock_results(contract, att=-0.047, att_se=0.018,
                                             pre_period_max_abs=0.03)
            ledger.attach_results(mock_results)

            rr_engine = RambachanRothSensitivity(
                RRConfig(m_bar_grid=(0.5, 1.0, 2.0), alpha=0.05)
            )
            rr_report = rr_engine.compute(mock_results, pre_period_max_abs=0.03)
            ledger.attach_sensitivity(rr_report)

        report = ledger.generate_report()

        assert report.sensitivity.rr_verdict is not None
        assert len(report.sensitivity.rr_breakdown_interpretation) > 0

    def test_sensitivity_config_on_contract_serializes(
        self, tmp_path: Path
    ) -> None:
        """Contract with SensitivityConfig round-trips through JSON."""
        from econguard.sensitivity.oster import OsterConfig
        from econguard.sensitivity.rambachan_roth import RRConfig

        contract = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="outcome",
            treatment_var="treated",
            time_var="year",
            unit_var="unit_id",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
            sensitivity_config=SensitivityConfig(
                rr_config=RRConfig(m_bar_grid=(0.5, 1.0)),
                oster_config=OsterConfig(r2_max_multiplier=1.3),
            ),
        )

        assert contract.sensitivity_config is not None
        assert contract.sensitivity_config.rr_config is not None
        assert contract.sensitivity_config.rr_config.m_bar_grid == (0.5, 1.0)

        # JSON roundtrip
        contract_path = tmp_path / "contract_with_sensitivity.json"
        contract.to_file(contract_path)
        reloaded = DiffInDiffContract.from_file(contract_path)
        assert reloaded.contract_id == contract.contract_id


# ── Cross-cutting integration ─────────────────────────────────────────────────


class TestCrossCuttingIntegration:
    """Tests that cross multiple layers of the stack."""

    def test_report_jsonld_format(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """report.to_jsonld() produces W3C JSON-LD compliant output."""
        contract = make_did_contract()
        with AuditLedger(
            contract=contract,
            experiment_id="jsonld_test",
            ledger_path=tmp_path / "l.json",
        ) as ledger:
            ledger.attach_preflight(contract.validate(did_clean_panel, verbose=False))

        report = ledger.generate_report()
        ld = report.to_jsonld()

        assert "@context" in ld
        assert "@type" in ld
        assert "@id" in ld
        assert ld["@type"] == "eg:IdentificationReport"

    def test_different_experiments_different_hashes(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Two different experiment IDs produce different audit hashes."""
        contract = make_did_contract()

        def run_experiment(exp_id: str, path: Path) -> str:
            with AuditLedger(
                contract=contract,
                experiment_id=exp_id,
                ledger_path=path,
            ) as ledger:
                ledger.attach_preflight(
                    contract.validate(did_clean_panel, verbose=False)
                )
            return ledger.generate_report().audit_hash

        hash1 = run_experiment("exp_A", tmp_path / "l1.json")
        hash2 = run_experiment("exp_B", tmp_path / "l2.json")

        # Different experiment_id + timestamps → different content hashes
        assert hash1 != hash2

    def test_contract_id_stable_across_instances(self) -> None:
        """Two contracts with identical args have the same contract_id."""
        kwargs: dict = dict(
            estimand=Estimand.ATT,
            outcome_var="outcome",
            treatment_var="treated",
            time_var="year",
            unit_var="unit_id",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
        )
        c1 = DiffInDiffContract(**kwargs)
        c2 = DiffInDiffContract(**kwargs)
        assert c1.contract_id == c2.contract_id

    def test_verdict_propagates_through_full_stack(
        self, did_panel_with_pretrend: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Verdict from preflight matches verdict in IdentificationReport."""
        contract = make_did_contract(
            assumptions=frozenset([Assumption.PARALLEL_TRENDS])
        )
        ledger_path = tmp_path / "verdict_test.json"

        with AuditLedger(
            contract=contract,
            experiment_id="verdict_test",
            ledger_path=ledger_path,
        ) as ledger:
            preflight = contract.validate(did_panel_with_pretrend, verbose=False)
            ledger.attach_preflight(preflight)

        report = ledger.generate_report()
        assert report.overall_verdict == preflight.verdict
        assert report.identification.status == preflight.verdict

    def test_audit_hash_is_nonempty_sha256(
        self, did_clean_panel: pl.DataFrame, tmp_path: Path
    ) -> None:
        """audit_hash must be a non-empty SHA-256 string."""
        contract = make_did_contract()
        with AuditLedger(
            contract=contract,
            experiment_id="hash_check",
            ledger_path=tmp_path / "l.json",
        ) as ledger:
            ledger.attach_preflight(contract.validate(did_clean_panel, verbose=False))
        report = ledger.generate_report()
        assert report.audit_hash.startswith("sha256:")
        assert len(report.audit_hash) == 7 + 64
