# tests/contracts/test_types.py
"""Tests for core type primitives — enums, TypeAliases, Annotated types."""
from __future__ import annotations

import pytest

from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    RDDDesign,
    SensitivityMethod,
    TreatmentTiming,
    Verdict,
)


class TestEstimand:
    def test_att_string_compat(self) -> None:
        assert Estimand.ATT == "average_treatment_effect_on_treated"
        assert str(Estimand.ATT) == "average_treatment_effect_on_treated"

    def test_all_members_are_strings(self) -> None:
        for member in Estimand:
            assert isinstance(member, str)

    def test_round_trip_from_string(self) -> None:
        assert Estimand("average_treatment_effect") is Estimand.ATE

    def test_all_five_estimands_exist(self) -> None:
        assert len(Estimand) == 5


class TestAssumption:
    def test_parallel_trends_value(self) -> None:
        assert Assumption.PARALLEL_TRENDS == "parallel_trends"

    def test_all_members_are_strings(self) -> None:
        for member in Assumption:
            assert isinstance(member, str)

    def test_fourteen_assumptions_exist(self) -> None:
        assert len(Assumption) == 14

    def test_assumption_usable_in_frozenset(self) -> None:
        s = frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION])
        assert Assumption.PARALLEL_TRENDS in s


class TestVerdict:
    def test_verdict_string_ordering_follows_lexical_order(self) -> None:
        """StrEnum inherits str comparison — ordering is lexical, not severity-ordered."""
        # "fragile" < "invalid" < "valid" < "valid_conditional" lexically
        assert Verdict.FRAGILE < Verdict.INVALID  # "f" < "i"
        assert Verdict.INVALID < Verdict.VALID    # "i" < "v"

    def test_verdict_equality_works(self) -> None:
        assert Verdict.VALID == "valid"
        assert Verdict.INVALID == "invalid"

    def test_four_verdict_levels_exist(self) -> None:
        assert len(Verdict) == 4

    def test_valid_conditional_value(self) -> None:
        assert Verdict.VALID_CONDITIONAL == "valid_conditional"


class TestIdentificationStrategy:
    def test_diff_in_diff_value(self) -> None:
        assert IdentificationStrategy.DIFF_IN_DIFF == "difference_in_differences"

    def test_six_strategies_exist(self) -> None:
        assert len(IdentificationStrategy) == 6


class TestTreatmentTiming:
    def test_three_timings_exist(self) -> None:
        assert len(TreatmentTiming) == 3

    def test_sharp_value(self) -> None:
        assert TreatmentTiming.SHARP == "sharp"


class TestRDDDesign:
    def test_two_designs_exist(self) -> None:
        assert len(RDDDesign) == 2


class TestSensitivityMethod:
    def test_four_methods_exist(self) -> None:
        assert len(SensitivityMethod) == 4


class TestAnnotatedPrimitives:
    def test_pvalue_rejects_negative(self) -> None:
        from pydantic import BaseModel, ValidationError

        from econguard.types import PValue

        class M(BaseModel):
            p: PValue

        with pytest.raises(ValidationError):
            M(p=-0.01)

    def test_pvalue_rejects_above_one(self) -> None:
        from pydantic import BaseModel, ValidationError

        from econguard.types import PValue

        class M(BaseModel):
            p: PValue

        with pytest.raises(ValidationError):
            M(p=1.01)

    def test_pvalue_accepts_zero_and_one(self) -> None:
        from pydantic import BaseModel

        from econguard.types import PValue

        class M(BaseModel):
            p: PValue

        assert M(p=0.0).p == 0.0
        assert M(p=1.0).p == 1.0

    def test_significance_level_rejects_too_small(self) -> None:
        from pydantic import BaseModel, ValidationError

        from econguard.types import SignificanceLevel

        class M(BaseModel):
            alpha: SignificanceLevel

        with pytest.raises(ValidationError):
            M(alpha=0.0005)

    def test_significance_level_rejects_too_large(self) -> None:
        from pydantic import BaseModel, ValidationError

        from econguard.types import SignificanceLevel

        class M(BaseModel):
            alpha: SignificanceLevel

        with pytest.raises(ValidationError):
            M(alpha=0.25)

    def test_significance_level_accepts_005(self) -> None:
        from pydantic import BaseModel

        from econguard.types import SignificanceLevel

        class M(BaseModel):
            alpha: SignificanceLevel

        assert M(alpha=0.05).alpha == 0.05
