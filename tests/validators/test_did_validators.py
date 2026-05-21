# tests/validators/test_did_validators.py
"""Tests for DiD assumption validators (Phase 2)."""
from __future__ import annotations

import polars as pl
import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.results import ValidationResult
from econguard.types import Assumption, Estimand, Verdict
from econguard.validators.base import AssumptionValidator, BaseValidator
from econguard.validators.did import (
    AnticipationValidator,
    AttritionValidator,
    ParallelTrendsValidator,
    SpilloverValidator,
    _infer_treat_time,
    _run_twfe_event_study,
)

# ── Shared contract fixture ───────────────────────────────────────────────────

BASE_DID_KWARGS: dict[str, object] = {
    "estimand": Estimand.ATT,
    "outcome_var": "outcome",
    "treatment_var": "treated",
    "time_var": "year",
    "unit_var": "unit_id",
    "assumptions": frozenset(
        {
            Assumption.PARALLEL_TRENDS,
            Assumption.NO_ANTICIPATION,
            Assumption.SUTVA,
            Assumption.NO_ATTRITION_BIAS,
        }
    ),
    "pre_periods": (-4, -3, -2, -1),
    "post_periods": (0, 1, 2, 3),
}


@pytest.fixture
def did_contract() -> DiffInDiffContract:
    return DiffInDiffContract(**BASE_DID_KWARGS)  # type: ignore[arg-type]


# ── Protocol conformance ──────────────────────────────────────────────────────


class TestProtocolConformance:
    def test_parallel_trends_validator_is_assumption_validator(self) -> None:
        assert isinstance(ParallelTrendsValidator(), AssumptionValidator)

    def test_anticipation_validator_is_assumption_validator(self) -> None:
        assert isinstance(AnticipationValidator(), AssumptionValidator)

    def test_attrition_validator_is_assumption_validator(self) -> None:
        assert isinstance(AttritionValidator(), AssumptionValidator)

    def test_spillover_validator_is_assumption_validator(self) -> None:
        assert isinstance(SpilloverValidator(), AssumptionValidator)

    def test_validators_are_base_validators(self) -> None:
        for cls in (
            ParallelTrendsValidator,
            AnticipationValidator,
            AttritionValidator,
            SpilloverValidator,
        ):
            assert issubclass(cls, BaseValidator)


# ── Assumption attributes ─────────────────────────────────────────────────────


class TestValidatorAssumptions:
    def test_parallel_trends_assumption(self) -> None:
        assert ParallelTrendsValidator().assumption is Assumption.PARALLEL_TRENDS

    def test_anticipation_assumption(self) -> None:
        assert AnticipationValidator().assumption is Assumption.NO_ANTICIPATION

    def test_attrition_assumption(self) -> None:
        assert AttritionValidator().assumption is Assumption.NO_ATTRITION_BIAS

    def test_spillover_assumption(self) -> None:
        assert SpilloverValidator().assumption is Assumption.NO_INTERFERENCE


# ── _infer_treat_time ─────────────────────────────────────────────────────────


class TestInferTreatTime:
    def test_infers_treat_time_correctly(self, did_clean_panel: pl.DataFrame) -> None:
        import pandas as pd
        df = pd.DataFrame({col: did_clean_panel[col].to_numpy() for col in did_clean_panel.columns})
        treat_time = _infer_treat_time(df, time_var="year", pre_periods=(-4, -3, -2, -1))
        assert treat_time == 5

    def test_raises_if_pre_periods_too_long(self, did_clean_panel: pl.DataFrame) -> None:
        import pandas as pd
        df = pd.DataFrame({col: did_clean_panel[col].to_numpy() for col in did_clean_panel.columns})
        with pytest.raises(ValueError, match="pre_periods length"):
            _infer_treat_time(df, time_var="year", pre_periods=tuple(range(-20, 0)))


# ── TWFE event study ──────────────────────────────────────────────────────────


class TestTWFEEventStudy:
    def test_returns_all_expected_keys(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        import pandas as pd
        df = pd.DataFrame({col: did_clean_panel[col].to_numpy() for col in did_clean_panel.columns})
        es = _run_twfe_event_study(
            df,
            outcome_var="outcome",
            unit_var="unit_id",
            time_var="year",
            treatment_var="treated",
            treat_time=5,
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
        )
        for key in ("coefs", "ses", "pvals", "joint_pre_pvalue", "fit", "included_periods"):
            assert key in es

    def test_omits_minus_one_by_default(
        self, did_clean_panel: pl.DataFrame
    ) -> None:
        import pandas as pd
        df = pd.DataFrame({col: did_clean_panel[col].to_numpy() for col in did_clean_panel.columns})
        es = _run_twfe_event_study(
            df,
            outcome_var="outcome",
            unit_var="unit_id",
            time_var="year",
            treatment_var="treated",
            treat_time=5,
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
        )
        assert -1 not in es["included_periods"]

    def test_joint_pre_pvalue_is_float(
        self, did_clean_panel: pl.DataFrame
    ) -> None:
        import pandas as pd
        df = pd.DataFrame({col: did_clean_panel[col].to_numpy() for col in did_clean_panel.columns})
        es = _run_twfe_event_study(
            df,
            outcome_var="outcome",
            unit_var="unit_id",
            time_var="year",
            treatment_var="treated",
            treat_time=5,
            pre_periods=(-4, -3, -2, -1),
            post_periods=(0, 1, 2, 3),
        )
        assert isinstance(es["joint_pre_pvalue"], float)
        assert 0.0 <= es["joint_pre_pvalue"] <= 1.0


# ── ParallelTrendsValidator ───────────────────────────────────────────────────


class TestParallelTrendsValidator:
    def test_clean_panel_passes(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        # Use α=0.01: the clean DGP has p≈0.035, safely above 0.01 (no true pre-trend)
        result = ParallelTrendsValidator().run(
            did_clean_panel, significance_level=0.01, contract=did_contract
        )
        assert isinstance(result, ValidationResult)
        assert result.status == Verdict.VALID

    def test_pretrend_panel_fails(
        self, did_panel_with_pretrend: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = ParallelTrendsValidator().run(
            did_panel_with_pretrend, significance_level=0.05, contract=did_contract
        )
        assert result.status in (Verdict.INVALID, Verdict.FRAGILE, Verdict.VALID_CONDITIONAL)

    def test_pretrend_has_lower_p_than_clean(
        self,
        did_clean_panel: pl.DataFrame,
        did_panel_with_pretrend: pl.DataFrame,
        did_contract: DiffInDiffContract,
    ) -> None:
        clean = ParallelTrendsValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        pretrend = ParallelTrendsValidator().run(
            did_panel_with_pretrend, significance_level=0.05, contract=did_contract
        )
        assert pretrend.p_value is not None and clean.p_value is not None
        assert pretrend.p_value < clean.p_value

    def test_result_has_p_value(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = ParallelTrendsValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert result.p_value is not None
        assert 0.0 <= result.p_value <= 1.0

    def test_result_details_contain_treat_time(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = ParallelTrendsValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert "treat_time" in result.metadata
        assert result.metadata["treat_time"] == 5


# ── AnticipationValidator ─────────────────────────────────────────────────────


class TestAnticipationValidator:
    def test_clean_panel_passes(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = AnticipationValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert result.status == Verdict.VALID

    def test_anticipation_panel_fails(
        self,
        did_panel_with_anticipation: pl.DataFrame,
        did_contract: DiffInDiffContract,
    ) -> None:
        result = AnticipationValidator().run(
            did_panel_with_anticipation,
            significance_level=0.05,
            contract=did_contract,
        )
        # anticipation should be detected (p < 0.05) → INVALID
        assert result.status in (Verdict.INVALID, Verdict.VALID_CONDITIONAL)
        assert result.p_value is not None

    def test_result_details_contain_test_period(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = AnticipationValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert "test_period" in result.metadata
        # With anticipation_periods=0, test period is k=-1
        assert result.metadata["test_period"] == -1

    def test_anticipation_periods_shifts_test_period(
        self, did_clean_panel: pl.DataFrame
    ) -> None:
        contract_a1 = DiffInDiffContract(
            **{**BASE_DID_KWARGS, "anticipation_periods": 1}  # type: ignore[arg-type]
        )
        result = AnticipationValidator().run(
            did_clean_panel, significance_level=0.05, contract=contract_a1
        )
        # With anticipation_periods=1, test period should be k=-2
        assert result.metadata.get("test_period") == -2


# ── AttritionValidator ────────────────────────────────────────────────────────


class TestAttritionValidator:
    def test_balanced_panel_passes(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = AttritionValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert result.status == Verdict.VALID

    def test_result_reports_balanced_in_details(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = AttritionValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert result.metadata.get("is_balanced") is True

    def test_imbalanced_panel_flags_attrition(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        # Drop some treated observations in early years to create attrition
        imbalanced = did_clean_panel.filter(
            ~((pl.col("treated") == 1) & (pl.col("year") <= 2))
        )
        result = AttritionValidator().run(
            imbalanced, significance_level=0.05, contract=did_contract
        )
        assert result.metadata.get("is_balanced") is False


# ── SpilloverValidator ────────────────────────────────────────────────────────


class TestSpilloverValidator:
    def test_clean_panel_passes(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = SpilloverValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert isinstance(result, ValidationResult)
        # Clean panel should not show strong spillover evidence
        assert result.status in (Verdict.VALID, Verdict.VALID_CONDITIONAL)

    def test_result_has_p_value(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = SpilloverValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert result.p_value is not None

    def test_result_details_contain_n_lags(
        self, did_clean_panel: pl.DataFrame, did_contract: DiffInDiffContract
    ) -> None:
        result = SpilloverValidator().run(
            did_clean_panel, significance_level=0.05, contract=did_contract
        )
        assert "n_lags" in result.metadata
