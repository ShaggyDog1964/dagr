# tests/validators/test_iv_validators.py
"""Tests for IV assumption validators (Phase 2)."""
from __future__ import annotations

import polars as pl
import pytest

from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationResult
from econguard.types import Assumption, Estimand, Verdict
from econguard.validators.base import AssumptionValidator, BaseValidator
from econguard.validators.iv import (
    ExclusionValidator,
    FirstStageValidator,
    OveridentificationValidator,
)

# ── Shared contract fixtures ──────────────────────────────────────────────────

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
            Assumption.INSTRUMENT_MONOTONICITY,
            Assumption.SUTVA,
        }
    ),
    "instruments": ("instrument",),
    "endogenous_vars": ("treatment",),
    "exogenous_controls": ("control",),
}


@pytest.fixture
def iv_contract() -> IVContract:
    return IVContract(**BASE_IV_KWARGS)  # type: ignore[arg-type]


@pytest.fixture
def iv_contract_overid() -> IVContract:
    return IVContract(
        **{
            **BASE_IV_KWARGS,
            "instruments": ("instrument1", "instrument2"),
            "treatment_var": "treatment",
        }  # type: ignore[arg-type]
    )


# ── Protocol conformance ──────────────────────────────────────────────────────


class TestProtocolConformance:
    def test_first_stage_is_assumption_validator(self) -> None:
        assert isinstance(FirstStageValidator(), AssumptionValidator)

    def test_exclusion_is_assumption_validator(self) -> None:
        assert isinstance(ExclusionValidator(), AssumptionValidator)

    def test_overidentification_is_assumption_validator(self) -> None:
        assert isinstance(OveridentificationValidator(), AssumptionValidator)

    def test_validators_are_base_validators(self) -> None:
        for cls in (FirstStageValidator, ExclusionValidator, OveridentificationValidator):
            assert issubclass(cls, BaseValidator)


# ── Assumption attributes ─────────────────────────────────────────────────────


class TestValidatorAssumptions:
    def test_first_stage_assumption(self) -> None:
        assert FirstStageValidator().assumption is Assumption.INSTRUMENT_RELEVANCE

    def test_exclusion_assumption(self) -> None:
        assert ExclusionValidator().assumption is Assumption.INSTRUMENT_EXCLUSION

    def test_overidentification_assumption(self) -> None:
        assert OveridentificationValidator().assumption is Assumption.INSTRUMENT_EXCLUSION


# ── FirstStageValidator ───────────────────────────────────────────────────────


class TestFirstStageValidator:
    def test_strong_instrument_passes(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = FirstStageValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert isinstance(result, ValidationResult)
        assert result.status == Verdict.VALID

    def test_weak_instrument_fails(
        self, iv_panel_weak_instrument: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = FirstStageValidator().run(
            iv_panel_weak_instrument,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert result.status in (Verdict.INVALID, Verdict.VALID_CONDITIONAL)

    def test_strong_has_higher_f_than_weak(
        self,
        iv_panel_strong_first_stage: pl.DataFrame,
        iv_panel_weak_instrument: pl.DataFrame,
        iv_contract: IVContract,
    ) -> None:
        strong = FirstStageValidator().run(
            iv_panel_strong_first_stage, significance_level=0.05, contract=iv_contract
        )
        weak = FirstStageValidator().run(
            iv_panel_weak_instrument, significance_level=0.05, contract=iv_contract
        )
        assert strong.statistic is not None and weak.statistic is not None
        assert strong.statistic > weak.statistic

    def test_result_has_effective_f_in_metadata(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = FirstStageValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert "effective_f" in result.metadata
        assert result.metadata["effective_f"] > 10.0

    def test_custom_f_threshold_applied(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        # With threshold=1000, even a strong instrument fails
        result = FirstStageValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
            f_threshold=1000.0,
        )
        assert result.status in (Verdict.INVALID, Verdict.VALID_CONDITIONAL)

    def test_result_p_value_in_bounds(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = FirstStageValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert result.p_value is not None
        assert 0.0 <= result.p_value <= 1.0


# ── ExclusionValidator ────────────────────────────────────────────────────────


class TestExclusionValidator:
    def test_valid_instrument_passes(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = ExclusionValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert isinstance(result, ValidationResult)
        assert result.status in (Verdict.VALID, Verdict.VALID_CONDITIONAL)

    def test_returns_partial_r2_in_metadata(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = ExclusionValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert "partial_r2" in result.metadata
        assert isinstance(result.metadata["partial_r2"], float)

    def test_result_has_p_value(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = ExclusionValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert result.p_value is not None
        assert 0.0 <= result.p_value <= 1.0

    def test_interpretation_is_string(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        result = ExclusionValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert isinstance(result.interpretation, str)
        assert len(result.interpretation) > 0


# ── OveridentificationValidator ───────────────────────────────────────────────


class TestOveridentificationValidator:
    def test_just_identified_skips(
        self, iv_panel_strong_first_stage: pl.DataFrame, iv_contract: IVContract
    ) -> None:
        # iv_contract has 1 instrument, 1 endogenous var → exactly identified
        result = OveridentificationValidator().run(
            iv_panel_strong_first_stage,
            significance_level=0.05,
            contract=iv_contract,
        )
        assert result.status in (Verdict.VALID, Verdict.VALID_CONDITIONAL)
        assert result.p_value is None
        assert result.metadata.get("is_overidentified") is False

    def test_valid_overidentified_passes(
        self,
        iv_panel_overidentified: pl.DataFrame,
        iv_contract_overid: IVContract,
    ) -> None:
        result = OveridentificationValidator().run(
            iv_panel_overidentified,
            significance_level=0.05,
            contract=iv_contract_overid,
        )
        assert isinstance(result, ValidationResult)
        # Valid instruments → J-test should NOT reject
        assert result.status in (Verdict.VALID, Verdict.VALID_CONDITIONAL)

    def test_j_stat_is_nonnegative(
        self,
        iv_panel_overidentified: pl.DataFrame,
        iv_contract_overid: IVContract,
    ) -> None:
        result = OveridentificationValidator().run(
            iv_panel_overidentified,
            significance_level=0.05,
            contract=iv_contract_overid,
        )
        assert result.statistic is not None
        assert result.statistic >= 0.0

    def test_metadata_contains_dof(
        self,
        iv_panel_overidentified: pl.DataFrame,
        iv_contract_overid: IVContract,
    ) -> None:
        result = OveridentificationValidator().run(
            iv_panel_overidentified,
            significance_level=0.05,
            contract=iv_contract_overid,
        )
        assert "dof" in result.metadata
        # 2 instruments - 1 endogenous var = 1 overidentifying restriction
        assert result.metadata["dof"] == 1

    def test_p_value_in_bounds_for_overidentified(
        self,
        iv_panel_overidentified: pl.DataFrame,
        iv_contract_overid: IVContract,
    ) -> None:
        result = OveridentificationValidator().run(
            iv_panel_overidentified,
            significance_level=0.05,
            contract=iv_contract_overid,
        )
        assert result.p_value is not None
        assert 0.0 <= result.p_value <= 1.0
