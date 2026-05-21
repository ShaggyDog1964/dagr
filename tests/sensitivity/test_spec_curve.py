# tests/sensitivity/test_spec_curve.py
"""Tests for SpecificationCurveEngine and SpecificationUniverse."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from econguard.sensitivity.spec_curve import (
    SpecCurveReport,
    SpecificationCurveEngine,
    SpecificationUniverse,
)

RNG = np.random.default_rng(99)


def _make_panel(n: int = 200, seed: int = 99) -> pl.DataFrame:
    """Simple OLS-friendly panel: y = 0.5 * treatment + 0.3 * control + noise."""
    rng = np.random.default_rng(seed)
    treatment = rng.integers(0, 2, size=n).astype(float)
    control = rng.standard_normal(n)
    y = 0.5 * treatment + 0.3 * control + rng.standard_normal(n) * 0.5
    y2 = 0.4 * treatment + 0.2 * control + rng.standard_normal(n) * 0.5
    return pl.DataFrame({
        "y": y,
        "y2": y2,
        "treatment": treatment,
        "control": control,
    })


class TestSpecificationUniverse:
    def test_n_specs_product(self) -> None:
        universe = SpecificationUniverse(
            outcome_vars=("y", "y2"),
            treatment_vars=("treatment",),
            covariate_sets=(frozenset(), frozenset({"control"})),
            sample_restrictions=("",),
        )
        assert universe.n_specs == 2 * 1 * 2 * 1  # = 4

    def test_n_specs_all_axes(self) -> None:
        universe = SpecificationUniverse(
            outcome_vars=("y", "y2"),
            treatment_vars=("t1", "t2"),
            covariate_sets=(frozenset(), frozenset({"c1"}), frozenset({"c1", "c2"})),
            sample_restrictions=("", "r1"),
        )
        assert universe.n_specs == 2 * 2 * 3 * 2  # = 24

    def test_iter_specs_count(self) -> None:
        universe = SpecificationUniverse(
            outcome_vars=("y",),
            treatment_vars=("treatment",),
            covariate_sets=(frozenset(), frozenset({"control"})),
            sample_restrictions=("",),
        )
        specs = list(universe.iter_specs())
        assert len(specs) == 2

    def test_iter_specs_contains_all_combos(self) -> None:
        universe = SpecificationUniverse(
            outcome_vars=("y", "y2"),
            treatment_vars=("treatment",),
            covariate_sets=(frozenset(),),
            sample_restrictions=("",),
        )
        outcomes = {s[0] for s in universe.iter_specs()}
        assert outcomes == {"y", "y2"}

    def test_frozen_dataclass(self) -> None:
        universe = SpecificationUniverse(
            outcome_vars=("y",),
            treatment_vars=("treatment",),
            covariate_sets=(frozenset(),),
            sample_restrictions=("",),
        )
        with pytest.raises((AttributeError, TypeError)):
            universe.outcome_vars = ("z",)  # type: ignore[misc]


class TestSpecificationCurveEngine:
    def _make_universe(
        self,
        *,
        outcomes: tuple[str, ...] = ("y",),
        treatments: tuple[str, ...] = ("treatment",),
        cov_sets: tuple[frozenset[str], ...] = (frozenset(),),
        restrictions: tuple[str, ...] = ("",),
    ) -> SpecificationUniverse:
        return SpecificationUniverse(
            outcome_vars=outcomes,
            treatment_vars=treatments,
            covariate_sets=cov_sets,
            sample_restrictions=restrictions,
        )

    def test_run_returns_spec_curve_report(self) -> None:
        data = _make_panel()
        universe = self._make_universe()
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert isinstance(report, SpecCurveReport)

    def test_run_n_specs_matches_universe(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            outcomes=("y", "y2"),
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert report.n_specs == 4

    def test_estimates_are_sorted_by_value(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            outcomes=("y", "y2"),
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        ests = [r.estimate for r in report.results]
        assert ests == sorted(ests)

    def test_median_estimate_is_float(self) -> None:
        data = _make_panel()
        universe = self._make_universe(outcomes=("y", "y2"))
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert isinstance(report.median_estimate, float)

    def test_share_significant_between_0_and_1(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            outcomes=("y", "y2"),
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert 0.0 <= report.share_significant <= 1.0

    def test_share_positive_between_0_and_1(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            outcomes=("y", "y2"),
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert 0.0 <= report.share_positive <= 1.0

    def test_results_have_correct_treatment_var(self) -> None:
        data = _make_panel()
        universe = self._make_universe()
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert all(r.treatment_var == "treatment" for r in report.results)

    def test_results_have_correct_outcome_var(self) -> None:
        data = _make_panel()
        universe = self._make_universe(outcomes=("y", "y2"))
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        outcome_vars = {r.outcome_var for r in report.results}
        assert outcome_vars == {"y", "y2"}

    def test_result_spec_id_unique(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            outcomes=("y", "y2"),
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        spec_ids = [r.spec_id for r in report.results]
        assert len(spec_ids) == len(set(spec_ids))

    def test_with_controls_different_from_no_controls(self) -> None:
        data = _make_panel()
        universe = self._make_universe(
            cov_sets=(frozenset(), frozenset({"control"})),
        )
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        no_ctrl = next(r for r in report.results if not r.covariates)
        with_ctrl = next(r for r in report.results if r.covariates)
        assert no_ctrl.estimate != with_ctrl.estimate

    def test_interpretation_nonempty(self) -> None:
        data = _make_panel()
        universe = self._make_universe()
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        assert isinstance(report.interpretation, str)
        assert len(report.interpretation) > 0

    def test_is_significant_reflects_p_value(self) -> None:
        data = _make_panel()
        universe = self._make_universe()
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        for r in report.results:
            assert r.is_significant == (r.p_value < 0.05)

    def test_unknown_restriction_skipped(self) -> None:
        data = _make_panel()
        universe = self._make_universe(restrictions=("unknown_restriction",))
        engine = SpecificationCurveEngine(universe)
        report = engine.run(data)
        # No results because restriction string has no callable mapping
        assert report.n_specs == 0

    def test_sample_restriction_fn_applies_filter(self) -> None:
        data = _make_panel(n=300)
        universe = self._make_universe(restrictions=("half_sample",))
        engine = SpecificationCurveEngine(universe)
        report = engine.run(
            data,
            sample_restriction_fn={"half_sample": lambda df: df.head(150)},
        )
        assert report.n_specs == 1


class TestSensitivityConfig:
    def test_construction_with_all_none(self) -> None:
        from econguard.sensitivity.config import SensitivityConfig
        cfg = SensitivityConfig()
        assert cfg.rr_config is None
        assert cfg.oster_config is None
        assert cfg.spec_universe is None

    def test_construction_with_rr_config(self) -> None:
        from econguard.sensitivity.config import SensitivityConfig
        from econguard.sensitivity.rambachan_roth import RRConfig
        cfg = SensitivityConfig(rr_config=RRConfig())
        assert cfg.rr_config is not None

    def test_construction_with_spec_universe(self) -> None:
        from econguard.sensitivity.config import SensitivityConfig
        u = SpecificationUniverse(
            outcome_vars=("y",),
            treatment_vars=("t",),
            covariate_sets=(frozenset(),),
            sample_restrictions=("",),
        )
        cfg = SensitivityConfig(spec_universe=u)
        assert cfg.spec_universe is not None

    def test_frozen_model(self) -> None:
        from econguard.sensitivity.config import SensitivityConfig
        cfg = SensitivityConfig()
        with pytest.raises(Exception):
            cfg.rr_config = None  # type: ignore[misc]


class TestDiffInDiffContractSensitivityField:
    """Test that DiffInDiffContract accepts sensitivity_config."""

    def test_contract_accepts_sensitivity_config(self) -> None:
        from econguard.contracts.did import DiffInDiffContract
        from econguard.sensitivity.config import SensitivityConfig
        from econguard.sensitivity.rambachan_roth import RRConfig
        from econguard.types import Assumption, Estimand

        cfg = SensitivityConfig(rr_config=RRConfig())
        c = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="y",
            treatment_var="treated",
            time_var="year",
            unit_var="id",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
            pre_periods=(-3, -2, -1),
            post_periods=(0, 1, 2),
            sensitivity_config=cfg,
        )
        assert c.sensitivity_config is not None
        assert c.sensitivity_config.rr_config is not None

    def test_contract_sensitivity_config_defaults_to_none(self) -> None:
        from econguard.contracts.did import DiffInDiffContract
        from econguard.types import Assumption, Estimand

        c = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="y",
            treatment_var="treated",
            time_var="year",
            unit_var="id",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-3, -2, -1),
            post_periods=(0, 1, 2),
        )
        assert c.sensitivity_config is None
