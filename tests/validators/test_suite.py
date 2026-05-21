# tests/validators/test_suite.py
"""Tests for ValidationSuite orchestrator (Phase 2)."""
from __future__ import annotations

import polars as pl
import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationSuiteResult
from econguard.types import Assumption, Estimand, Verdict
from econguard.validators.suite import ValidationSuite, _aggregate_verdict

# ── Contract fixtures ─────────────────────────────────────────────────────────

BASE_DID_KWARGS: dict[str, object] = {
    "estimand": Estimand.ATT,
    "outcome_var": "outcome",
    "treatment_var": "treated",
    "time_var": "year",
    "unit_var": "unit_id",
    "assumptions": frozenset(
        {
            Assumption.PARALLEL_TRENDS,
            Assumption.NO_ANTICIPATION,
            Assumption.SUTVA,
            Assumption.NO_ATTRITION_BIAS,
        }
    ),
    "pre_periods": (-4, -3, -2, -1),
    "post_periods": (0, 1, 2, 3),
}

BASE_IV_KWARGS: dict[str, object] = {
    "estimand": Estimand.LATE,
    "outcome_var": "outcome",
    "treatment_var": "treatment",
    "time_var": "year",
    "unit_var": "unit_id",
    "assumptions": frozenset(
        {
            Assumption.INSTRUMENT_RELEVANCE,
            Assumption.INSTRUMENT_EXCLUSION,
            Assumption.SUTVA,
        }
    ),
    "instruments": ("instrument",),
    "endogenous_vars": ("treatment",),
    "exogenous_controls": ("control",),
}


@pytest.fixture
def did_contract() -> DiffInDiffContract:
    return DiffInDiffContract(**BASE_DID_KWARGS)  # type: ignore[arg-type]


@pytest.fixture
def iv_contract() -> IVContract:
    return IVContract(**BASE_IV_KWARGS)  # type: ignore[arg-type]


# ── _aggregate_verdict ────────────────────────────────────────────────────────


class TestAggregateVerdict:
    def test_all_valid_gives_valid(self) -> None:
        from econguard.contracts.results import ValidationResult

        results = [
            ValidationResult(
                assumption=Assumption.PARALLEL_TRENDS,
                status=Verdict.VALID,
                test_name="t",
                interpretation="ok",
            )
        ]
        assert _aggregate_verdict(results) == Verdict.VALID

    def test_any_invalid_gives_invalid(self) -> None:
        from econguard.contracts.results import ValidationResult

        results = [
            ValidationResult(
                assumption=Assumption.PARALLEL_TRENDS,
                status=Verdict.VALID,
                test_name="t",
                interpretation="ok",
            ),
            ValidationResult(
                assumption=Assumption.NO_ANTICIPATION,
                status=Verdict.INVALID,
                test_name="t2",
                interpretation="fail",
            ),
        ]
        assert _aggregate_verdict(results) == Verdict.INVALID

    def test_valid_conditional_without_invalid(self) -> None:
        from econguard.contracts.results import ValidationResult

        results = [
            ValidationResult(
                assumption=Assumption.PARALLEL_TRENDS,
                status=Verdict.VALID,
                test_name="t",
                interpretation="ok",
            ),
            ValidationResult(
                assumption=Assumption.NO_ANTICIPATION,
                status=Verdict.VALID_CONDITIONAL,
                test_name="t2",
                interpretation="marginal",
            ),
        ]
        assert _aggregate_verdict(results) == Verdict.VALID_CONDITIONAL

    def test_invalid_beats_valid_conditional(self) -> None:
        from econguard.contracts.results import ValidationResult

        results = [
            ValidationResult(
                assumption=Assumption.PARALLEL_TRENDS,
                status=Verdict.VALID_CONDITIONAL,
                test_name="t",
                interpretation="marginal",
            ),
            ValidationResult(
                assumption=Assumption.NO_ANTICIPATION,
                status=Verdict.INVALID,
                test_name="t2",
                interpretation="fail",
            ),
        ]
        assert _aggregate_verdict(results) == Verdict.INVALID


# ── ValidationSuite — DiD ─────────────────────────────────────────────────────


class TestValidationSuiteDiD:
    def test_suite_returns_suite_result(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel)
        result = suite.run(significance_level=0.05, verbose=False)
        assert isinstance(result, ValidationSuiteResult)

    def test_suite_runs_four_validators(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel)
        result = suite.run(significance_level=0.05, verbose=False)
        assert len(result.results) == 4

    def test_suite_result_has_contract_id(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel)
        result = suite.run(significance_level=0.05, verbose=False)
        assert result.contract_id == did_contract.contract_id

    def test_suite_result_verdict_is_valid_type(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel)
        result = suite.run(significance_level=0.05, verbose=False)
        assert isinstance(result.verdict, Verdict)

    def test_fail_fast_stops_on_invalid(
        self, did_panel_with_pretrend: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_panel_with_pretrend)
        result_ff = suite.run(significance_level=0.05, fail_fast=True, verbose=False)
        result_full = suite.run(significance_level=0.05, fail_fast=False, verbose=False)
        # fail_fast can return fewer results, full always returns all
        assert len(result_ff.results) <= len(result_full.results)

    def test_pass_rate_in_bounds(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel)
        result = suite.run(significance_level=0.05, verbose=False)
        assert 0.0 <= result.pass_rate <= 1.0

    def test_accepts_lazy_frame(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        suite = ValidationSuite(did_contract, did_clean_panel.lazy())
        result = suite.run(significance_level=0.05, verbose=False)
        assert isinstance(result, ValidationSuiteResult)


# ── ValidationSuite — IV ──────────────────────────────────────────────────────


class TestValidationSuiteIV:
    def test_suite_returns_suite_result(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        suite = ValidationSuite(iv_contract, iv_panel_strong_first_stage)
        result = suite.run(significance_level=0.05, verbose=False)
        assert isinstance(result, ValidationSuiteResult)

    def test_suite_runs_three_validators(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        suite = ValidationSuite(iv_contract, iv_panel_strong_first_stage)
        result = suite.run(significance_level=0.05, verbose=False)
        assert len(result.results) == 3

    def test_strong_instrument_suite_passes(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        suite = ValidationSuite(iv_contract, iv_panel_strong_first_stage)
        result = suite.run(significance_level=0.05, verbose=False)
        assert result.verdict != Verdict.INVALID

    def test_unsupported_contract_raises(
        self, did_clean_panel: pl.DataFrame
    ) -> None:
        class _FakeContract:
            contract_id = "x"
            strategy = "fake"

        with pytest.raises(TypeError, match="Unsupported contract type"):
            ValidationSuite(_FakeContract(), did_clean_panel).run(verbose=False)  # type: ignore[arg-type]
