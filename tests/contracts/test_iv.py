# tests/contracts/test_iv.py
"""Tests for IVContract schema, validators, and serialization."""
from __future__ import annotations

import warnings

import polars as pl
import pytest

from econguard.contracts.iv import IVContract
from econguard.types import Assumption, Estimand, IdentificationStrategy

BASE_IV_KWARGS: dict = dict(
    estimand=Estimand.LATE,
    outcome_var="y",
    treatment_var="d",
    time_var="year",
    unit_var="id",
    assumptions=frozenset([
        Assumption.INSTRUMENT_RELEVANCE,
        Assumption.INSTRUMENT_EXCLUSION,
        Assumption.INSTRUMENT_MONOTONICITY,
    ]),
    instruments=("z",),
    endogenous_vars=("d",),
)


class TestIVConstruction:
    def test_basic_construction_succeeds(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.estimand == Estimand.LATE
        assert c.instruments == ("z",)

    def test_strategy_is_instrumental_var(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.strategy == IdentificationStrategy.INSTRUMENTAL_VAR

    def test_default_estimator_preference_is_2sls(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.estimator_preference == "2SLS"

    def test_just_identified_is_not_overidentified(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.is_overidentified is False

    def test_overidentified_when_more_instruments_than_endogenous(self) -> None:
        c = IVContract(
            **{**BASE_IV_KWARGS, "instruments": ("z1", "z2"), "assumptions": frozenset([
                Assumption.INSTRUMENT_RELEVANCE, Assumption.INSTRUMENT_EXCLUSION,
            ])}
        )
        assert c.is_overidentified is True

    def test_exogenous_controls_default_to_empty_tuple(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.exogenous_controls == ()

    def test_contract_id_has_eg_prefix(self) -> None:
        c = IVContract(**BASE_IV_KWARGS)
        assert c.contract_id.startswith("eg:")

    def test_contract_id_deterministic(self) -> None:
        c1 = IVContract(**BASE_IV_KWARGS)
        c2 = IVContract(**BASE_IV_KWARGS)
        assert c1.contract_id == c2.contract_id


class TestIVValidators:
    def test_empty_instruments_raises(self) -> None:
        with pytest.raises(ValueError):
            IVContract(**{**BASE_IV_KWARGS, "instruments": ()})

    def test_empty_endogenous_vars_raises(self) -> None:
        with pytest.raises(ValueError):
            IVContract(**{**BASE_IV_KWARGS, "endogenous_vars": ()})

    def test_instrument_overlapping_outcome_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            IVContract(**{**BASE_IV_KWARGS, "instruments": ("y",)})

    def test_instrument_overlapping_treatment_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            IVContract(**{**BASE_IV_KWARGS, "instruments": ("d",)})

    def test_instrument_overlapping_exogenous_control_raises(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            IVContract(**{
                **BASE_IV_KWARGS,
                "instruments": ("x1",),
                "exogenous_controls": ("x1",),
            })

    def test_no_overlap_with_valid_instrument_succeeds(self) -> None:
        c = IVContract(**{**BASE_IV_KWARGS, "instruments": ("z",)})
        assert c.instruments == ("z",)

    def test_monotonicity_with_multiple_instruments_warns(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            IVContract(
                **{
                    **BASE_IV_KWARGS,
                    "instruments": ("z1", "z2"),
                }
            )
        assert any(issubclass(w.category, UserWarning) for w in caught)
        assert any("LATE" in str(w.message) for w in caught)

    def test_monotonicity_with_single_instrument_no_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            IVContract(**BASE_IV_KWARGS)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 0


class TestIVStubs:
    def test_validate_returns_suite_result(
        self, iv_panel_strong_first_stage: pl.DataFrame
    ) -> None:
        from econguard.contracts.results import ValidationSuiteResult

        c = IVContract(**{
            **BASE_IV_KWARGS,
            "instruments": ("instrument",),
            "endogenous_vars": ("treatment",),
            "exogenous_controls": ("control",),
            "outcome_var": "outcome",
            "treatment_var": "treatment",
            "unit_var": "unit_id",
            "assumptions": frozenset([
                Assumption.INSTRUMENT_RELEVANCE,
                Assumption.INSTRUMENT_EXCLUSION,
            ]),
        })
        result = c.validate(iv_panel_strong_first_stage, verbose=False)
        assert isinstance(result, ValidationSuiteResult)

    def test_build_estimator_dispatches(self) -> None:
        """build_estimator() now dispatches — verify the dispatcher returns an estimator."""
        from econguard.estimators.base import BaseEstimator
        from econguard.estimators.dispatcher import dispatch_iv_estimator
        c = IVContract(**BASE_IV_KWARGS)
        est = dispatch_iv_estimator(c)
        assert isinstance(est, BaseEstimator)
