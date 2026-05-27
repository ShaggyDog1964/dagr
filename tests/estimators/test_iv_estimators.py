# tests/estimators/test_iv_estimators.py
"""Integration tests for IV estimators against synthetic DGP fixtures."""
from __future__ import annotations

import pytest
import polars as pl

from econguard.contracts.iv import IVContract
from econguard.estimators.iv import GMMIVEstimator, LIMLEstimator, TwoSLSEstimator
from econguard.estimators.results import EconGuardResults
from econguard.types import Assumption, Estimand, IdentificationStrategy


# ── Shared contract builders ───────────────────────────────────────────────────

def _just_id_contract(pref: str = "2SLS") -> IVContract:
    return IVContract(
        estimand=Estimand.LATE,
        outcome_var="y",
        treatment_var="d",
        time_var="year",
        unit_var="unit",
        assumptions=frozenset({
            Assumption.INSTRUMENT_RELEVANCE,
            Assumption.INSTRUMENT_EXCLUSION,
            Assumption.INSTRUMENT_MONOTONICITY,
        }),
        instruments=("z",),
        endogenous_vars=("d",),
        exogenous_controls=("x",),
        estimator_preference=pref,  # type: ignore[arg-type]
    )


def _overid_contract(pref: str = "GMM-IV") -> IVContract:
    return IVContract(
        estimand=Estimand.LATE,
        outcome_var="y",
        treatment_var="d",
        time_var="year",
        unit_var="unit",
        assumptions=frozenset({
            Assumption.INSTRUMENT_RELEVANCE,
            Assumption.INSTRUMENT_EXCLUSION,
        }),
        instruments=("z1", "z2"),
        endogenous_vars=("d",),
        exogenous_controls=("x",),
        estimator_preference=pref,  # type: ignore[arg-type]
    )


# ── TwoSLSEstimator tests ──────────────────────────────────────────────────────

class TestTwoSLSEstimator:
    def test_late_close_to_0_75(self, iv_panel_p8: pl.DataFrame) -> None:
        contract = _just_id_contract("2SLS")
        results = TwoSLSEstimator(contract).fit(iv_panel_p8)
        assert abs(results.point_estimate.value - 0.75) < 0.15

    def test_returns_econguard_results(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        assert isinstance(results, EconGuardResults)

    def test_estimator_name(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        assert results.estimator == "IV2SLS"

    def test_strategy_instrumental_var(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        assert results.strategy == IdentificationStrategy.INSTRUMENTAL_VAR

    def test_se_positive(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        assert results.point_estimate.std_err > 0

    def test_ci_contains_true_late(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        pe = results.point_estimate
        assert pe.ci_lower < 0.75 < pe.ci_upper

    def test_n_obs_correct(self, iv_panel_p8: pl.DataFrame) -> None:
        results = TwoSLSEstimator(_just_id_contract()).fit(iv_panel_p8)
        assert results.point_estimate.n_obs == 500

    def test_contract_id_attached(self, iv_panel_p8: pl.DataFrame) -> None:
        contract = _just_id_contract()
        results = TwoSLSEstimator(contract).fit(iv_panel_p8)
        assert results.contract_id == contract.contract_id

    def test_build_estimator_dispatch(self, iv_panel_p8: pl.DataFrame) -> None:
        """IVContract.build_estimator() should dispatch to IV2SLS."""
        contract = _just_id_contract("2SLS")
        results = contract.build_estimator(iv_panel_p8)
        assert isinstance(results, EconGuardResults)
        assert results.estimator == "IV2SLS"


# ── LIMLEstimator tests ────────────────────────────────────────────────────────

class TestLIMLEstimator:
    def test_late_close_to_0_75(self, iv_panel_p8: pl.DataFrame) -> None:
        results = LIMLEstimator(_just_id_contract("LIML")).fit(iv_panel_p8)
        assert abs(results.point_estimate.value - 0.75) < 0.20

    def test_estimator_name(self, iv_panel_p8: pl.DataFrame) -> None:
        results = LIMLEstimator(_just_id_contract("LIML")).fit(iv_panel_p8)
        assert results.estimator == "IVLIML"

    def test_returns_econguard_results(self, iv_panel_p8: pl.DataFrame) -> None:
        results = LIMLEstimator(_just_id_contract("LIML")).fit(iv_panel_p8)
        assert isinstance(results, EconGuardResults)

    def test_build_estimator_dispatch(self, iv_panel_p8: pl.DataFrame) -> None:
        contract = _just_id_contract("LIML")
        results = contract.build_estimator(iv_panel_p8)
        assert results.estimator == "IVLIML"


# ── GMMIVEstimator tests ───────────────────────────────────────────────────────

class TestGMMIVEstimator:
    def test_late_close_to_0_75_overid(self, iv_panel_overidentified_p8: pl.DataFrame) -> None:
        results = GMMIVEstimator(_overid_contract("GMM-IV")).fit(iv_panel_overidentified_p8)
        assert abs(results.point_estimate.value - 0.75) < 0.20

    def test_estimator_name(self, iv_panel_overidentified_p8: pl.DataFrame) -> None:
        results = GMMIVEstimator(_overid_contract("GMM-IV")).fit(iv_panel_overidentified_p8)
        assert results.estimator == "IVGMM"

    def test_returns_econguard_results(self, iv_panel_overidentified_p8: pl.DataFrame) -> None:
        results = GMMIVEstimator(_overid_contract("GMM-IV")).fit(iv_panel_overidentified_p8)
        assert isinstance(results, EconGuardResults)

    def test_is_overidentified_in_metadata(self, iv_panel_overidentified_p8: pl.DataFrame) -> None:
        results = GMMIVEstimator(_overid_contract("GMM-IV")).fit(iv_panel_overidentified_p8)
        assert results.raw_metadata.get("is_overidentified") is True

    def test_build_estimator_dispatch(self, iv_panel_overidentified_p8: pl.DataFrame) -> None:
        contract = _overid_contract("GMM-IV")
        results = contract.build_estimator(iv_panel_overidentified_p8)
        assert results.estimator == "IVGMM"
