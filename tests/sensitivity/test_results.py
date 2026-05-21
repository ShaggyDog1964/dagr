# tests/sensitivity/test_results.py
"""Tests for PointEstimate and EconGuardResults."""
from __future__ import annotations

import pytest

from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.types import Estimand, IdentificationStrategy

BASE_PE = dict(
    value=-0.47,
    std_err=0.02,
    ci_lower=-0.51,
    ci_upper=-0.43,
    p_value=0.001,
    n_obs=1600,
)


class TestPointEstimate:
    def test_basic_construction(self) -> None:
        pe = PointEstimate(**BASE_PE)
        assert pe.value == -0.47
        assert pe.n_obs == 1600

    def test_is_significant_true_when_p_below_05(self) -> None:
        pe = PointEstimate(**{**BASE_PE, "p_value": 0.001})
        assert pe.is_significant is True

    def test_is_significant_false_when_p_above_05(self) -> None:
        pe = PointEstimate(**{**BASE_PE, "p_value": 0.10})
        assert pe.is_significant is False

    def test_is_significant_false_at_boundary(self) -> None:
        pe = PointEstimate(**{**BASE_PE, "p_value": 0.05})
        assert pe.is_significant is False

    def test_is_significant_true_just_below_boundary(self) -> None:
        pe = PointEstimate(**{**BASE_PE, "p_value": 0.0499})
        assert pe.is_significant is True

    def test_is_significant_is_property_not_method(self) -> None:
        pe = PointEstimate(**BASE_PE)
        assert isinstance(pe.is_significant, bool)

    def test_frozen_model_raises_on_mutation(self) -> None:
        pe = PointEstimate(**BASE_PE)
        with pytest.raises(Exception):
            pe.value = 0.0  # type: ignore[misc]

    def test_ci_bounds_accessible(self) -> None:
        pe = PointEstimate(**BASE_PE)
        assert pe.ci_lower < pe.value < pe.ci_upper


class TestEconGuardResults:
    def _make_results(self, **kwargs: object) -> EconGuardResults:
        pe = PointEstimate(**{**BASE_PE, **kwargs})
        return EconGuardResults(
            point_estimate=pe,
            estimand=Estimand.ATT,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator="TWFE",
        )

    def test_basic_construction(self) -> None:
        r = self._make_results()
        assert r.estimand == Estimand.ATT
        assert r.estimator == "TWFE"

    def test_point_estimate_accessible(self) -> None:
        r = self._make_results()
        assert r.point_estimate.value == -0.47

    def test_raw_metadata_defaults_to_empty(self) -> None:
        r = self._make_results()
        assert r.raw_metadata == {}

    def test_raw_metadata_stores_pre_period_max_abs(self) -> None:
        pe = PointEstimate(**BASE_PE)
        r = EconGuardResults(
            point_estimate=pe,
            estimand=Estimand.ATT,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator="TWFE",
            raw_metadata={"pre_period_max_abs": 0.12},
        )
        assert r.raw_metadata["pre_period_max_abs"] == 0.12

    def test_frozen_model_raises_on_mutation(self) -> None:
        r = self._make_results()
        with pytest.raises(Exception):
            r.estimator = "2SLS"  # type: ignore[misc]

    def test_strategy_iv(self) -> None:
        pe = PointEstimate(**BASE_PE)
        r = EconGuardResults(
            point_estimate=pe,
            estimand=Estimand.LATE,
            strategy=IdentificationStrategy.INSTRUMENTAL_VAR,
            estimator="2SLS",
        )
        assert r.strategy == IdentificationStrategy.INSTRUMENTAL_VAR
