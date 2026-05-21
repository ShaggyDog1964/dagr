# src/econguard/contracts/__init__.py
"""EconGuard identification contract classes."""
from __future__ import annotations

from econguard.contracts.base import IdentificationContract
from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationResult, ValidationSuiteResult

__all__ = [
    "IdentificationContract",
    "DiffInDiffContract",
    "IVContract",
    "ValidationResult",
    "ValidationSuiteResult",
]
