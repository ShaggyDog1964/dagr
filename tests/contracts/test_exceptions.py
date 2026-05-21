# tests/contracts/test_exceptions.py
"""Tests for the EconGuard exception hierarchy."""
from __future__ import annotations

import pytest

from econguard.exceptions import (
    BridgeError,
    ContractViolationError,
    DataCompatibilityError,
    EconGuardError,
    EstimatorDispatchError,
    IdentificationError,
    SensitivityError,
)


def test_all_exceptions_inherit_from_base() -> None:
    for exc_class in (
        IdentificationError,
        ContractViolationError,
        DataCompatibilityError,
        EstimatorDispatchError,
        SensitivityError,
        BridgeError,
    ):
        assert issubclass(exc_class, EconGuardError), (
            f"{exc_class.__name__} must inherit from EconGuardError"
        )


def test_identification_error_is_raiseable() -> None:
    with pytest.raises(IdentificationError, match="parallel trends"):
        raise IdentificationError("parallel trends violated")


def test_contract_violation_error_is_raiseable() -> None:
    with pytest.raises(ContractViolationError):
        raise ContractViolationError("no active contract")


def test_bridge_error_is_raiseable() -> None:
    with pytest.raises(BridgeError):
        raise BridgeError("rpy2 not installed")


def test_econguard_error_catches_all_subclasses() -> None:
    for exc_class in (
        IdentificationError,
        ContractViolationError,
        DataCompatibilityError,
        EstimatorDispatchError,
        SensitivityError,
        BridgeError,
    ):
        with pytest.raises(EconGuardError):
            raise exc_class("test")
