# tests/estimators/test_did_estimators.py
"""Integration tests for DiD estimators against synthetic DGP fixtures."""
from __future__ import annotations

import pytest
import polars as pl

from econguard.contracts.did import DiffInDiffContract
from econguard.estimators.did import (
    CallawaySantAnnaEstimator,
    ConditionalDiDEstimator,
    TwoWayFEEstimator,
)
from econguard.estimators.results import EconGuardResults
from econguard.types import Assumption, Estimand, IdentificationStrategy, TreatmentTiming


# ── Shared contract builders ───────────────────────────────────────────────────

def _make_sharp_contract(**kwargs) -> DiffInDiffContract:
    defaults = dict(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="unit",
        assumptions=frozenset({Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION, Assumption.SUTVA}),
        pre_periods=(-4, -3, -2, -1),
        post_periods=(0, 1, 2, 3),
        treatment_timing=TreatmentTiming.SHARP,
    )
    defaults.update(kwargs)
    return DiffInDiffContract(**defaults)


def _make_staggered_contract() -> DiffInDiffContract:
    return DiffInDiffContract(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="unit",
        assumptions=frozenset({Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION, Assumption.SUTVA}),
        pre_periods=(-4, -3, -2, -1),
        post_periods=(0, 1, 2, 3),
        treatment_timing=TreatmentTiming.STAGGERED,
        treatment_date_var="treatment_date",
    )


# ── TwoWayFEEstimator tests ────────────────────────────────────────────────────

class TestTwoWayFEEstimator:
    def test_att_close_to_minus_half(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        est = TwoWayFEEstimator(contract)
        results = est.fit(did_clean_panel_p8)
        assert abs(results.point_estimate.value - (-0.50)) < 0.15

    def test_returns_econguard_results(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert isinstance(results, EconGuardResults)

    def test_strategy_is_diff_in_diff(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert results.strategy == IdentificationStrategy.DIFF_IN_DIFF

    def test_estimator_name(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert results.estimator == "TwoWayFE"

    def test_n_units_correct(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert results.n_units == 200

    def test_n_periods_correct(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert results.n_periods == 8

    def test_ci_contains_true_att(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        pe = results.point_estimate
        assert pe.ci_lower < -0.50 < pe.ci_upper

    def test_pre_period_max_abs_in_metadata(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert "pre_period_max_abs" in results.raw_metadata
        assert isinstance(results.raw_metadata["pre_period_max_abs"], float)

    def test_by_period_populated(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert len(results.by_period) > 0

    def test_contract_id_attached(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract()
        results = TwoWayFEEstimator(contract).fit(did_clean_panel_p8)
        assert results.contract_id == contract.contract_id

    def test_build_estimator_dispatch(self, did_clean_panel_p8: pl.DataFrame) -> None:
        """DiffInDiffContract.build_estimator() should dispatch to TwoWayFE."""
        contract = _make_sharp_contract()
        results = contract.build_estimator(did_clean_panel_p8)
        assert isinstance(results, EconGuardResults)
        assert results.estimator == "TwoWayFE"


# ── ConditionalDiDEstimator tests ──────────────────────────────────────────────

class TestConditionalDiDEstimator:
    def test_att_close_to_minus_half(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract(covariates=("log_gdp",))
        est = ConditionalDiDEstimator(contract)
        results = est.fit(did_clean_panel_p8)
        assert abs(results.point_estimate.value - (-0.50)) < 0.15

    def test_returns_econguard_results(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract(covariates=("log_gdp",))
        results = ConditionalDiDEstimator(contract).fit(did_clean_panel_p8)
        assert isinstance(results, EconGuardResults)

    def test_estimator_name(self, did_clean_panel_p8: pl.DataFrame) -> None:
        contract = _make_sharp_contract(covariates=("log_gdp",))
        results = ConditionalDiDEstimator(contract).fit(did_clean_panel_p8)
        assert results.estimator == "ConditionalDiD"

    def test_no_covariates_still_runs(self, did_clean_panel_p8: pl.DataFrame) -> None:
        """ConditionalDiD should work without covariates (pure RA on ΔY ~ D)."""
        contract = _make_sharp_contract()
        results = ConditionalDiDEstimator(contract).fit(did_clean_panel_p8)
        assert isinstance(results, EconGuardResults)


# ── CallawaySantAnnaEstimator tests ────────────────────────────────────────────

class TestCallawaySantAnnaEstimator:
    def test_att_close_to_weighted_average(self, did_staggered_panel: pl.DataFrame) -> None:
        """
        Cohort g=2: ATT=-0.40, g=5: ATT=-0.60, equal cohort sizes.
        Weighted average ATT ≈ -0.50.
        """
        contract = _make_staggered_contract()
        est = CallawaySantAnnaEstimator(contract)
        results = est.fit(did_staggered_panel)
        # Allow wider tolerance since this is a simple (non-regression-adjusted) estimator
        assert abs(results.point_estimate.value - (-0.50)) < 0.20

    def test_returns_econguard_results(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert isinstance(results, EconGuardResults)

    def test_estimator_name(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert results.estimator == "CallawaySantAnna"

    def test_by_cohort_populated(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert len(results.by_cohort) >= 2
        for cohort_key in results.by_cohort:
            assert "att" in results.by_cohort[cohort_key]
            assert "n_units" in results.by_cohort[cohort_key]

    def test_cohort_2_att_negative(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert results.by_cohort["2"]["att"] < 0

    def test_cohort_5_att_negative(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert results.by_cohort["5"]["att"] < 0

    def test_n_units_correct(self, did_staggered_panel: pl.DataFrame) -> None:
        contract = _make_staggered_contract()
        results = CallawaySantAnnaEstimator(contract).fit(did_staggered_panel)
        assert results.n_units == 300

    def test_build_estimator_dispatch(self, did_staggered_panel: pl.DataFrame) -> None:
        """DiffInDiffContract with STAGGERED should dispatch to CallawaySantAnna."""
        contract = _make_staggered_contract()
        results = contract.build_estimator(did_staggered_panel)
        assert isinstance(results, EconGuardResults)
        assert results.estimator == "CallawaySantAnna"
