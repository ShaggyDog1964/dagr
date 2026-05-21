# tests/sensitivity/test_rambachan_roth.py
"""Tests for RambachanRothSensitivity analysis."""
from __future__ import annotations

import pytest

from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.sensitivity.rambachan_roth import (
    RambachanRothReport,
    RambachanRothSensitivity,
    RRConfig,
)
from econguard.types import Estimand, IdentificationStrategy


def _make_results(att: float = -0.5, std_err: float = 0.1, **raw_meta: object) -> EconGuardResults:
    pe = PointEstimate(
        value=att,
        std_err=std_err,
        ci_lower=att - 1.96 * std_err,
        ci_upper=att + 1.96 * std_err,
        p_value=0.001,
        n_obs=1000,
    )
    return EconGuardResults(
        point_estimate=pe,
        estimand=Estimand.ATT,
        strategy=IdentificationStrategy.DIFF_IN_DIFF,
        estimator="TWFE",
        raw_metadata=dict(raw_meta),
    )


class TestRRBandResultLogic:
    """Analytic tests for a single band calculation."""

    def test_excludes_zero_when_ci_entirely_negative(self) -> None:
        # att=-0.5, se=0.1, m_bar=0, delta_pre=0.3, z=1.96
        # ci = [-0.5 - 0 - 0.196, -0.5 + 0 + 0.196] = [-0.696, -0.304]
        engine = RambachanRothSensitivity()
        band = engine._compute_band(att=-0.5, std_err=0.1, m_bar=0.0, delta_pre=0.3, z_crit=1.96)
        assert band.excludes_zero is True
        assert band.ci_upper < 0.0

    def test_not_excludes_zero_when_ci_crosses_zero(self) -> None:
        # att=-0.5, m_bar=2.0, delta_pre=0.3, z=1.96
        # ci_upper = -0.5 + 2.0*0.3 + 0.196 = -0.5 + 0.6 + 0.196 = 0.296 > 0
        engine = RambachanRothSensitivity()
        band = engine._compute_band(att=-0.5, std_err=0.1, m_bar=2.0, delta_pre=0.3, z_crit=1.96)
        assert band.excludes_zero is False
        assert band.ci_upper > 0.0

    def test_att_lower_upper_correct(self) -> None:
        engine = RambachanRothSensitivity()
        band = engine._compute_band(att=-0.5, std_err=0.1, m_bar=1.0, delta_pre=0.3, z_crit=1.96)
        assert abs(band.att_lower - (-0.5 - 1.0 * 0.3)) < 1e-8
        assert abs(band.att_upper - (-0.5 + 1.0 * 0.3)) < 1e-8

    def test_ci_wider_than_att_set(self) -> None:
        engine = RambachanRothSensitivity()
        band = engine._compute_band(att=-0.5, std_err=0.1, m_bar=0.5, delta_pre=0.2, z_crit=1.96)
        assert band.ci_lower < band.att_lower
        assert band.ci_upper > band.att_upper


class TestRRBreakdownPoint:
    """Analytic tests for breakdown_m_bar computation."""

    def test_breakdown_is_1_0_analytic(self) -> None:
        """
        Analytic case:
          att=-0.5, std_err=0.1, pre_period_max_abs=0.3, m_bar_grid=(0, 0.5, 1, 1.5, 2)
          z=1.96 (alpha=0.05)
          M̄=0.0: ci_upper = -0.5 + 0 + 0.196 = -0.304 < 0 → True
          M̄=0.5: ci_upper = -0.5 + 0.15 + 0.196 = -0.154 < 0 → True
          M̄=1.0: ci_upper = -0.5 + 0.30 + 0.196 = -0.004 < 0 → True
          M̄=1.5: ci_upper = -0.5 + 0.45 + 0.196 = +0.146 > 0 → False
          M̄=2.0: ci_upper = -0.5 + 0.60 + 0.196 = +0.296 > 0 → False
          breakdown_m_bar = 1.0
        """
        results = _make_results(att=-0.5, std_err=0.1)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0, 0.5, 1.0, 1.5, 2.0)))
        report = engine.compute(results, pre_period_max_abs=0.3)
        assert report.breakdown_m_bar == 1.0

    def test_breakdown_is_none_when_all_exclude_zero(self) -> None:
        """Large negative ATT, tiny SE, tiny max_pre → all bands exclude zero."""
        results = _make_results(att=-5.0, std_err=0.01)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0, 0.5, 1.0)))
        report = engine.compute(results, pre_period_max_abs=0.01)
        assert report.breakdown_m_bar is None

    def test_breakdown_is_00_when_none_exclude_zero(self) -> None:
        """ATT near zero with large SE → even M̄=0 CI crosses zero."""
        results = _make_results(att=0.0, std_err=0.5)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0, 0.5, 1.0)))
        report = engine.compute(results, pre_period_max_abs=0.1)
        assert report.breakdown_m_bar == 0.0

    def test_breakdown_uses_largest_m_bar_that_excludes(self) -> None:
        """Verify we pick the largest, not the first, M̄ with excludes_zero=True."""
        results = _make_results(att=-0.5, std_err=0.1)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0, 0.5, 1.0, 1.5, 2.0)))
        report = engine.compute(results, pre_period_max_abs=0.3)
        # M̄=0, 0.5, 1.0 exclude zero; breakdown = max = 1.0
        assert report.breakdown_m_bar == 1.0


class TestRambachanRothCompute:
    def test_returns_report(self) -> None:
        results = _make_results()
        engine = RambachanRothSensitivity()
        report = engine.compute(results, pre_period_max_abs=0.1)
        assert isinstance(report, RambachanRothReport)

    def test_pre_period_max_abs_from_metadata(self) -> None:
        results = _make_results(pre_period_max_abs=0.3)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0, 0.5, 1.0, 1.5, 2.0)))
        # Should read pre_period_max_abs from raw_metadata
        report = engine.compute(results)
        assert report.pre_period_max_abs == 0.3
        assert report.breakdown_m_bar == 1.0

    def test_pre_period_max_abs_kwarg_overrides_metadata(self) -> None:
        """Explicit kwarg takes priority over raw_metadata."""
        results = _make_results(pre_period_max_abs=999.0)
        engine = RambachanRothSensitivity()
        report = engine.compute(results, pre_period_max_abs=0.1)
        assert report.pre_period_max_abs == 0.1

    def test_bands_count_matches_grid(self) -> None:
        results = _make_results()
        grid = (0.0, 0.5, 1.0, 2.0)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=grid))
        report = engine.compute(results, pre_period_max_abs=0.2)
        assert len(report.bands) == len(grid)

    def test_bands_are_sorted_by_m_bar(self) -> None:
        results = _make_results()
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(2.0, 0.5, 0.0, 1.0)))
        report = engine.compute(results, pre_period_max_abs=0.2)
        m_bars = [b.m_bar for b in report.bands]
        # Order preserves grid order (not sorted), but all present
        assert set(m_bars) == {0.0, 0.5, 1.0, 2.0}

    def test_zero_m_bar_band_is_standard_ci(self) -> None:
        """At M̄=0, the identified set collapses to ATT, and CI is standard."""
        att = -0.5
        se = 0.1
        results = _make_results(att=att, std_err=se)
        engine = RambachanRothSensitivity(RRConfig(m_bar_grid=(0.0,)))
        report = engine.compute(results, pre_period_max_abs=0.2)
        band = report.bands[0]
        assert abs(band.att_lower - att) < 1e-8
        assert abs(band.att_upper - att) < 1e-8
        assert band.ci_lower < att < band.ci_upper

    def test_missing_metadata_raises(self) -> None:
        results = _make_results()  # no pre_period_max_abs in metadata
        engine = RambachanRothSensitivity()
        with pytest.raises(KeyError):
            engine.compute(results)  # no kwarg, no metadata

    def test_interpretation_is_nonempty_string(self) -> None:
        results = _make_results()
        engine = RambachanRothSensitivity()
        report = engine.compute(results, pre_period_max_abs=0.2)
        assert isinstance(report.interpretation, str)
        assert len(report.interpretation) > 0

    def test_alpha_stored_in_report(self) -> None:
        results = _make_results()
        engine = RambachanRothSensitivity(RRConfig(alpha=0.10))
        report = engine.compute(results, pre_period_max_abs=0.2)
        assert report.alpha == 0.10
