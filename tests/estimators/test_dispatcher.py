# tests/estimators/test_dispatcher.py
"""Unit tests for the estimator dispatcher decision tree."""
from __future__ import annotations

import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.iv import IVContract
from econguard.estimators.did import (
    CallawaySantAnnaEstimator,
    ConditionalDiDEstimator,
    TwoWayFEEstimator,
)
from econguard.estimators.dispatcher import dispatch_did_estimator, dispatch_iv_estimator
from econguard.estimators.iv import GMMIVEstimator, LIMLEstimator, TwoSLSEstimator
from econguard.types import Assumption, Estimand, TreatmentTiming


# ── Shared contract builders ───────────────────────────────────────────────────

def _sharp_contract(**kwargs) -> DiffInDiffContract:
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


def _staggered_contract() -> DiffInDiffContract:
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


def _iv_contract(pref: str = "2SLS", n_instruments: int = 1) -> IVContract:
    instruments = tuple(f"z{i}" for i in range(1, n_instruments + 1)) if n_instruments > 1 else ("z",)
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
        instruments=instruments,
        endogenous_vars=("d",),
        estimator_preference=pref,  # type: ignore[arg-type]
    )


# ── DiD dispatch tests ─────────────────────────────────────────────────────────

class TestDispatchDidEstimator:
    def test_sharp_no_covariates_gives_twfe(self) -> None:
        contract = _sharp_contract()
        est = dispatch_did_estimator(contract)
        assert isinstance(est, TwoWayFEEstimator)

    def test_staggered_gives_callaway_santanna(self) -> None:
        contract = _staggered_contract()
        est = dispatch_did_estimator(contract)
        assert isinstance(est, CallawaySantAnnaEstimator)

    def test_sharp_with_covariates_gives_conditional(self) -> None:
        contract = _sharp_contract(covariates=("log_gdp",))
        est = dispatch_did_estimator(contract)
        assert isinstance(est, ConditionalDiDEstimator)

    def test_sharp_with_conditional_pt_gives_conditional(self) -> None:
        contract = _sharp_contract(
            assumptions=frozenset({
                Assumption.PARALLEL_TRENDS_CONDITIONAL,
                Assumption.NO_ANTICIPATION,
                Assumption.SUTVA,
            }),
            covariates=("log_gdp",),
        )
        est = dispatch_did_estimator(contract)
        assert isinstance(est, ConditionalDiDEstimator)

    def test_dispatcher_returns_base_estimator_subclass(self) -> None:
        from econguard.estimators.base import BaseEstimator
        contract = _sharp_contract()
        est = dispatch_did_estimator(contract)
        assert isinstance(est, BaseEstimator)


# ── IV dispatch tests ──────────────────────────────────────────────────────────

class TestDispatchIvEstimator:
    def test_default_2sls(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("2SLS"))
        assert isinstance(est, TwoSLSEstimator)

    def test_liml(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("LIML"))
        assert isinstance(est, LIMLEstimator)

    def test_gmm_iv(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("GMM-IV"))
        assert isinstance(est, GMMIVEstimator)

    def test_estimator_name_2sls(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("2SLS"))
        assert est.estimator_name == "IV2SLS"

    def test_estimator_name_liml(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("LIML"))
        assert est.estimator_name == "IVLIML"

    def test_estimator_name_gmm(self) -> None:
        est = dispatch_iv_estimator(_iv_contract("GMM-IV"))
        assert est.estimator_name == "IVGMM"
