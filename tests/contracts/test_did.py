# tests/contracts/test_did.py
"""Tests for DiffInDiffContract schema, validators, and serialization."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import polars as pl
import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    TreatmentTiming,
)

# ── Shared test fixture ───────────────────────────────────────────────────────

BASE_KWARGS: dict = dict(
    estimand=Estimand.ATT,
    outcome_var="y",
    treatment_var="treated",
    time_var="year",
    unit_var="id",
    assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
    pre_periods=(-3, -2, -1),
    post_periods=(0, 1, 2),
)


# ── Construction & identity ───────────────────────────────────────────────────

class TestConstruction:
    def test_basic_construction_succeeds(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.estimand == Estimand.ATT
        assert c.outcome_var == "y"

    def test_contract_id_has_eg_prefix(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.contract_id.startswith("eg:")

    def test_contract_id_is_16_hex_chars_after_prefix(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        hex_part = c.contract_id[len("eg:"):]
        assert len(hex_part) == 16
        assert all(ch in "0123456789abcdef" for ch in hex_part)

    def test_strategy_is_diff_in_diff(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.strategy == IdentificationStrategy.DIFF_IN_DIFF

    def test_default_treatment_timing_is_sharp(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.treatment_timing == TreatmentTiming.SHARP

    def test_default_anticipation_periods_is_zero(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.anticipation_periods == 0

    def test_covariates_default_to_empty_tuple(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert c.covariates == ()

    def test_assumptions_are_frozenset(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        assert isinstance(c.assumptions, frozenset)

    def test_list_assumptions_are_coerced_to_frozenset(self) -> None:
        kwargs = {**BASE_KWARGS, "assumptions": [Assumption.PARALLEL_TRENDS]}
        c = DiffInDiffContract(**kwargs)
        assert isinstance(c.assumptions, frozenset)


# ── Immutability ──────────────────────────────────────────────────────────────

class TestImmutability:
    def test_contract_is_frozen(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        with pytest.raises(Exception):
            c.outcome_var = "z"  # type: ignore[misc]

    def test_covariates_tuple_is_immutable(self) -> None:
        c = DiffInDiffContract(**{**BASE_KWARGS, "covariates": ("x1", "x2")})
        assert isinstance(c.covariates, tuple)


# ── Determinism & serialization ───────────────────────────────────────────────

class TestDeterminism:
    def test_contract_id_is_deterministic(self) -> None:
        c1 = DiffInDiffContract(**BASE_KWARGS)
        c2 = DiffInDiffContract(**BASE_KWARGS)
        assert c1.contract_id == c2.contract_id

    def test_different_fields_produce_different_ids(self) -> None:
        c1 = DiffInDiffContract(**BASE_KWARGS)
        c2 = DiffInDiffContract(**{**BASE_KWARGS, "outcome_var": "y2"})
        assert c1.contract_id != c2.contract_id

    def test_different_assumption_sets_produce_different_ids(self) -> None:
        c1 = DiffInDiffContract(**BASE_KWARGS)
        c2 = DiffInDiffContract(**{
            **BASE_KWARGS,
            "assumptions": frozenset([Assumption.PARALLEL_TRENDS]),
        })
        assert c1.contract_id != c2.contract_id

    def test_json_roundtrip_preserves_contract_id(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = Path(f.name)
        try:
            c.to_file(tmp)
            c2 = DiffInDiffContract.from_file(tmp)
            assert c.contract_id == c2.contract_id
        finally:
            tmp.unlink(missing_ok=True)

    def test_json_roundtrip_preserves_all_fields(self) -> None:
        c = DiffInDiffContract(**{
            **BASE_KWARGS,
            "covariates": ("log_gdp", "unemployment"),
            "notes": "statewide minimum wage study",
        })
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = Path(f.name)
        try:
            c.to_file(tmp)
            c2 = DiffInDiffContract.from_file(tmp)
            assert c2.covariates == ("log_gdp", "unemployment")
            assert c2.notes == "statewide minimum wage study"
        finally:
            tmp.unlink(missing_ok=True)

    def test_to_jsonld_contains_required_keys(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        ld = c.to_jsonld()
        assert "@context" in ld
        assert "@type" in ld
        assert "@id" in ld
        assert ld["@id"] == c.contract_id

    def test_serialized_assumptions_are_sorted_strings(self) -> None:
        c = DiffInDiffContract(**BASE_KWARGS)
        raw = json.loads(c.model_dump_json())
        assert isinstance(raw["assumptions"], list)
        assert raw["assumptions"] == sorted(raw["assumptions"])


# ── Cross-field validators ────────────────────────────────────────────────────

class TestCrossFieldValidators:
    def test_staggered_without_date_var_raises(self) -> None:
        with pytest.raises(ValueError, match="treatment_date_var"):
            DiffInDiffContract(
                **{**BASE_KWARGS, "treatment_timing": TreatmentTiming.STAGGERED}
            )

    def test_staggered_with_date_var_succeeds(self) -> None:
        c = DiffInDiffContract(
            **{
                **BASE_KWARGS,
                "treatment_timing": TreatmentTiming.STAGGERED,
                "treatment_date_var": "adoption_year",
            }
        )
        assert c.treatment_timing == TreatmentTiming.STAGGERED

    def test_conditional_without_covariates_raises(self) -> None:
        with pytest.raises(ValueError, match="covariate"):
            DiffInDiffContract(
                **{
                    **BASE_KWARGS,
                    "assumptions": frozenset([Assumption.PARALLEL_TRENDS_CONDITIONAL]),
                }
            )

    def test_conditional_with_covariates_succeeds(self) -> None:
        c = DiffInDiffContract(
            **{
                **BASE_KWARGS,
                "assumptions": frozenset([Assumption.PARALLEL_TRENDS_CONDITIONAL]),
                "covariates": ("log_gdp",),
            }
        )
        assert Assumption.PARALLEL_TRENDS_CONDITIONAL in c.assumptions

    def test_insufficient_pre_periods_raises(self) -> None:
        with pytest.raises(ValueError, match="3 pre-treatment"):
            DiffInDiffContract(**{**BASE_KWARGS, "pre_periods": (-1,)})

    def test_two_pre_periods_raises(self) -> None:
        with pytest.raises(ValueError, match="3 pre-treatment"):
            DiffInDiffContract(**{**BASE_KWARGS, "pre_periods": (-2, -1)})

    def test_three_pre_periods_succeeds(self) -> None:
        c = DiffInDiffContract(**{**BASE_KWARGS, "pre_periods": (-3, -2, -1)})
        assert len(c.pre_periods) == 3

    def test_both_parallel_trends_variants_raises(self) -> None:
        with pytest.raises(ValueError):
            DiffInDiffContract(
                **{
                    **BASE_KWARGS,
                    "assumptions": frozenset([
                        Assumption.PARALLEL_TRENDS,
                        Assumption.PARALLEL_TRENDS_CONDITIONAL,
                    ]),
                    "covariates": ("x1",),
                }
            )


# ── Validate wired to ValidationSuite (Phase 2) ───────────────────────────────

class TestStubs:
    def test_validate_returns_suite_result(self, did_clean_panel: pl.DataFrame) -> None:
        from econguard.contracts.results import ValidationSuiteResult

        c = DiffInDiffContract(**{
            **BASE_KWARGS,
            "pre_periods": (-4, -3, -2, -1),
            "post_periods": (0, 1, 2, 3),
            "outcome_var": "outcome",
            "treatment_var": "treated",
            "time_var": "year",
            "unit_var": "unit_id",
        })
        result = c.validate(did_clean_panel, verbose=False)
        assert isinstance(result, ValidationSuiteResult)

    def test_build_estimator_dispatches(self) -> None:
        """build_estimator() now dispatches — calling it returns EconGuardResults."""
        from econguard.estimators.base import BaseEstimator
        from econguard.estimators.dispatcher import dispatch_did_estimator
        c = DiffInDiffContract(**BASE_KWARGS)
        est = dispatch_did_estimator(c)
        assert isinstance(est, BaseEstimator)
