# tests/server/test_guard.py
"""Tests for @requires_contract decorator and activate_contract context manager."""
from __future__ import annotations

import threading

import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.guard import activate_contract, get_active_contract, requires_contract
from econguard.exceptions import ContractViolationError
from econguard.types import Assumption, Estimand


def _make_contract() -> DiffInDiffContract:
    return DiffInDiffContract(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="id",
        assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
        pre_periods=(-3, -2, -1),
        post_periods=(0, 1, 2),
    )


class TestRequiresContract:
    def test_raises_without_active_contract(self) -> None:
        @requires_contract
        def my_estimator() -> str:
            return "ok"

        with pytest.raises(ContractViolationError, match="requires an active"):
            my_estimator()

    def test_passes_with_active_contract(self) -> None:
        @requires_contract
        def my_estimator() -> str:
            return "ok"

        contract = _make_contract()
        with activate_contract(contract):
            result = my_estimator()
        assert result == "ok"

    def test_error_message_contains_function_name(self) -> None:
        @requires_contract
        def compute_twfe() -> None:
            pass

        with pytest.raises(ContractViolationError, match="compute_twfe"):
            compute_twfe()

    def test_raises_again_after_context_exits(self) -> None:
        @requires_contract
        def my_fn() -> str:
            return "ok"

        contract = _make_contract()
        with activate_contract(contract):
            my_fn()  # fine

        with pytest.raises(ContractViolationError):
            my_fn()  # stack is empty again

    def test_decorator_preserves_function_name(self) -> None:
        @requires_contract
        def well_named_fn() -> None:
            pass

        assert well_named_fn.__name__ == "well_named_fn"


class TestActivateContract:
    def test_get_active_contract_none_outside(self) -> None:
        assert get_active_contract() is None

    def test_get_active_contract_returns_contract_inside(self) -> None:
        contract = _make_contract()
        with activate_contract(contract):
            assert get_active_contract() is contract

    def test_get_active_contract_none_after_exit(self) -> None:
        contract = _make_contract()
        with activate_contract(contract):
            pass
        assert get_active_contract() is None

    def test_nested_contracts_inner_is_active(self) -> None:
        c1 = _make_contract()
        c2 = _make_contract()
        with activate_contract(c1):
            with activate_contract(c2):
                assert get_active_contract() is c2
            assert get_active_contract() is c1

    def test_thread_isolation(self) -> None:
        """Each thread has its own contract stack."""
        contract = _make_contract()
        result: list[object | None] = []

        def other_thread() -> None:
            # Should see no active contract even though main thread has one
            result.append(get_active_contract())

        with activate_contract(contract):
            t = threading.Thread(target=other_thread)
            t.start()
            t.join()

        assert result == [None]
