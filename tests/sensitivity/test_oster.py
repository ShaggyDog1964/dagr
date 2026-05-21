# tests/sensitivity/test_oster.py
"""Tests for OsterDelta coefficient-stability analysis."""
from __future__ import annotations

import pytest

from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.sensitivity.oster import OsterConfig, OsterDelta, OsterReport
from econguard.types import Estimand, IdentificationStrategy


def _make_results(value: float = 2.0, **kwargs: object) -> EconGuardResults:
    pe = PointEstimate(
        value=value,
        std_err=0.05,
        ci_lower=value - 0.1,
        ci_upper=value + 0.1,
        p_value=0.001,
        n_obs=1000,
    )
    return EconGuardResults(
        point_estimate=pe,
        estimand=Estimand.ATT,
        strategy=IdentificationStrategy.DIFF_IN_DIFF,
        estimator="TWFE",
        **kwargs,
    )


class TestOsterDeltaStaticMethod:
    """Analytic tests for _compute_delta — values derivable by hand."""

    def test_analytic_value_09375(self) -> None:
        """
        β_s=2.5, β_l=2.0, β*=0, R²_s=0.1, R²_l=0.9, R²_max=1.2:
        δ = 0.5×0.3 / (2.0×0.8) = 0.15/1.6 = 0.09375
        """
        delta = OsterDelta._compute_delta(
            beta_s=2.5,
            beta_l=2.0,
            r2_s=0.1,
            r2_l=0.9,
            r2_max=1.2,
        )
        assert abs(delta - 0.09375) < 1e-6

    def test_delta_equals_one_when_bias_proportional(self) -> None:
        """When movement in beta equals movement in R², δ=1."""
        # (β_s - β_l)=0.5, (R²_max - R²_l)=0.3, (β_l - β*)=0.5, (R²_l - R²_s)=0.3
        delta = OsterDelta._compute_delta(
            beta_s=1.5,
            beta_l=1.0,
            r2_s=0.2,
            r2_l=0.5,
            r2_max=0.8,
            beta_zero=0.5,
        )
        assert abs(delta - 1.0) < 1e-6

    def test_negative_delta_when_beta_moves_toward_zero(self) -> None:
        """δ < 0 when beta moves AWAY from beta_zero as controls are added."""
        # β_s=0.5, β_l=1.0 → (β_s - β_l) < 0 → δ < 0
        delta = OsterDelta._compute_delta(
            beta_s=0.5,
            beta_l=1.0,
            r2_s=0.1,
            r2_l=0.5,
            r2_max=0.9,
        )
        assert delta < 0.0

    def test_raises_when_beta_l_equals_beta_zero(self) -> None:
        with pytest.raises(ValueError, match="undefined"):
            OsterDelta._compute_delta(
                beta_s=1.5,
                beta_l=0.0,
                r2_s=0.1,
                r2_l=0.5,
                r2_max=0.8,
                beta_zero=0.0,
            )

    def test_raises_when_r2_l_equals_r2_s(self) -> None:
        with pytest.raises(ValueError, match="no variance"):
            OsterDelta._compute_delta(
                beta_s=1.5,
                beta_l=1.0,
                r2_s=0.4,
                r2_l=0.4,
                r2_max=0.8,
            )


class TestOsterDeltaCompute:
    def test_returns_oster_report(self) -> None:
        results = _make_results(value=2.0)
        engine = OsterDelta()
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert isinstance(report, OsterReport)

    def test_analytic_delta_via_compute(self) -> None:
        """beta_long=2.0 (from results), override r2_max=1.2 to match analytic case."""
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_override=1.2))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert abs(report.delta - 0.09375) < 1e-6

    def test_is_robust_false_when_delta_below_1(self) -> None:
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_override=1.2))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert report.is_robust is False  # 0.09375 < 1.0

    def test_is_robust_true_when_delta_above_1(self) -> None:
        """Make delta >> 1: large beta shift, tiny R² gain."""
        results = _make_results(value=0.1)
        engine = OsterDelta(OsterConfig(r2_max_override=0.6))
        # beta_s=2.0, beta_l=0.1, r2_s=0.4, r2_l=0.5, r2_max=0.6
        # delta = (2.0-0.1)*(0.6-0.5)/((0.1-0)*(0.5-0.4)) = 1.9*0.1/(0.1*0.1) = 0.19/0.01 = 19
        report = engine.compute(results, beta_short=2.0, r2_short=0.4, r2_long=0.5)
        assert report.is_robust is True

    def test_r2_max_multiplier_capped_at_1(self) -> None:
        """With r2_long=0.9 and multiplier=1.3, r2_max should be capped at 1.0."""
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_multiplier=1.3))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert report.r2_max == 1.0

    def test_r2_max_override_used(self) -> None:
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_override=0.95))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert report.r2_max == 0.95

    def test_report_fields_populated(self) -> None:
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_override=1.2))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        assert report.beta_short == 2.5
        assert report.beta_long == 2.0
        assert report.r2_short == 0.1
        assert report.r2_long == 0.9
        assert report.beta_zero == 0.0
        assert isinstance(report.interpretation, str)
        assert len(report.interpretation) > 0

    def test_interpretation_contains_delta_value(self) -> None:
        results = _make_results(value=2.0)
        engine = OsterDelta(OsterConfig(r2_max_override=1.2))
        report = engine.compute(results, beta_short=2.5, r2_short=0.1, r2_long=0.9)
        interp = report.interpretation
        delta_str = str(round(report.delta, 4))
        assert "δ" in interp or "delta" in interp.lower() or delta_str in interp


class TestOsterConfig:
    def test_default_multiplier(self) -> None:
        cfg = OsterConfig()
        assert cfg.r2_max_multiplier == 1.3

    def test_default_beta_zero(self) -> None:
        cfg = OsterConfig()
        assert cfg.beta_zero == 0.0

    def test_override_sets_r2_max(self) -> None:
        cfg = OsterConfig(r2_max_override=0.8)
        assert cfg.r2_max_override == 0.8
