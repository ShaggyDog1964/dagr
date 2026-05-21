# src/econguard/exceptions.py
"""EconGuard exception hierarchy. All library exceptions inherit from EconGuardError."""
from __future__ import annotations


class EconGuardError(Exception):
    """Base exception for all EconGuard errors."""


class IdentificationError(EconGuardError):
    """Raised when an identification contract fails validation."""


class ContractViolationError(EconGuardError):
    """Raised when an estimator is called without a validated contract."""


class DataCompatibilityError(EconGuardError):
    """Raised when the dataset is incompatible with the declared contract."""


class EstimatorDispatchError(EconGuardError):
    """Raised when no estimator can be dispatched for the given contract."""


class SensitivityError(EconGuardError):
    """Raised during sensitivity analysis computation."""


class BridgeError(EconGuardError):
    """Raised when the rpy2 bridge to R packages fails."""
