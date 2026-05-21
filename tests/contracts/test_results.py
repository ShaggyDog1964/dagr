# tests/contracts/test_results.py
"""Tests for ValidationResult and ValidationSuiteResult models."""
from __future__ import annotations

import pytest

from econguard.contracts.results import ValidationResult, ValidationSuiteResult
from econguard.exceptions import IdentificationError
from econguard.types import Assumption, Verdict


def _make_result(
    status: Verdict,
    assumption: Assumption = Assumption.PARALLEL_TRENDS,
) -> ValidationResult:
    return ValidationResult(
        assumption=assumption,
        status=status,
        test_name="test_parallel_trends",
        interpretation="Pre-trend test passed at α=0.05.",
    )


def _make_suite(
    results: list[ValidationResult],
    verdict: Verdict,
) -> ValidationSuiteResult:
    return ValidationSuiteResult(
        contract_id="eg:abc123",
        strategy="difference_in_differences",
        results=results,
        verdict=verdict,
    )


class TestValidationResult:
    def test_passed_is_true_for_valid(self) -> None:
        r = _make_result(Verdict.VALID)
        assert r.passed is True

    def test_passed_is_true_for_valid_conditional(self) -> None:
        r = _make_result(Verdict.VALID_CONDITIONAL)
        assert r.passed is True

    def test_passed_is_false_for_invalid(self) -> None:
        r = _make_result(Verdict.INVALID)
        assert r.passed is False

    def test_passed_is_false_for_fragile(self) -> None:
        r = _make_result(Verdict.FRAGILE)
        assert r.passed is False

    def test_model_is_frozen(self) -> None:
        r = _make_result(Verdict.VALID)
        with pytest.raises(Exception):
            r.status = Verdict.INVALID  # type: ignore[misc]

    def test_metadata_defaults_to_empty_dict(self) -> None:
        r = _make_result(Verdict.VALID)
        assert r.metadata == {}

    def test_optional_fields_default_to_none(self) -> None:
        r = _make_result(Verdict.VALID)
        assert r.statistic is None
        assert r.p_value is None
        assert r.degrees_freedom is None


class TestValidationSuiteResult:
    def test_failed_assumptions_returns_only_invalid(self) -> None:
        results = [
            _make_result(Verdict.VALID, Assumption.PARALLEL_TRENDS),
            _make_result(Verdict.INVALID, Assumption.NO_ANTICIPATION),
            _make_result(Verdict.VALID_CONDITIONAL, Assumption.SUTVA),
        ]
        suite = _make_suite(results, Verdict.INVALID)
        assert suite.failed_assumptions == [Assumption.NO_ANTICIPATION]

    def test_marginal_assumptions_returns_only_valid_conditional(self) -> None:
        results = [
            _make_result(Verdict.VALID, Assumption.PARALLEL_TRENDS),
            _make_result(Verdict.VALID_CONDITIONAL, Assumption.SUTVA),
        ]
        suite = _make_suite(results, Verdict.VALID_CONDITIONAL)
        assert suite.marginal_assumptions == [Assumption.SUTVA]

    def test_pass_rate_all_passing(self) -> None:
        results = [_make_result(Verdict.VALID), _make_result(Verdict.VALID_CONDITIONAL)]
        suite = _make_suite(results, Verdict.VALID_CONDITIONAL)
        assert suite.pass_rate == 1.0

    def test_pass_rate_half_passing(self) -> None:
        results = [_make_result(Verdict.VALID), _make_result(Verdict.INVALID)]
        suite = _make_suite(results, Verdict.INVALID)
        assert suite.pass_rate == 0.5

    def test_pass_rate_empty_results(self) -> None:
        suite = _make_suite([], Verdict.VALID)
        assert suite.pass_rate == 0.0

    def test_assert_valid_raises_on_invalid(self) -> None:
        suite = _make_suite(
            [_make_result(Verdict.INVALID, Assumption.PARALLEL_TRENDS)],
            Verdict.INVALID,
        )
        with pytest.raises(IdentificationError, match="Identification INVALID"):
            suite.assert_valid()

    def test_assert_valid_raises_on_fragile_by_default(self) -> None:
        suite = _make_suite([], Verdict.FRAGILE)
        with pytest.raises(IdentificationError, match="FRAGILE"):
            suite.assert_valid()

    def test_assert_valid_does_not_raise_on_fragile_when_disabled(self) -> None:
        suite = _make_suite([], Verdict.FRAGILE)
        suite.assert_valid(raise_on_fragile=False)  # must not raise

    def test_assert_valid_passes_on_valid(self) -> None:
        suite = _make_suite([], Verdict.VALID)
        suite.assert_valid()  # must not raise

    def test_assert_valid_error_message_contains_assumption_names(self) -> None:
        results = [
            _make_result(Verdict.INVALID, Assumption.PARALLEL_TRENDS),
            _make_result(Verdict.INVALID, Assumption.NO_ANTICIPATION),
        ]
        suite = _make_suite(results, Verdict.INVALID)
        with pytest.raises(IdentificationError) as exc_info:
            suite.assert_valid()
        msg = str(exc_info.value)
        assert "parallel_trends" in msg or "no_anticipation" in msg
