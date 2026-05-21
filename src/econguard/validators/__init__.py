# src/econguard/validators/__init__.py
"""
EconGuard assumption validators.

Public API
----------
Base:
    AssumptionValidator   — Protocol for all validators
    BaseValidator         — Mixin with _build_result() verdict logic

DiD validators:
    ParallelTrendsValidator
    AnticipationValidator
    AttritionValidator
    SpilloverValidator

IV validators:
    FirstStageValidator
    ExclusionValidator
    OveridentificationValidator

Orchestration:
    ValidationSuite       — runs the full battery and produces ValidationSuiteResult
"""
from __future__ import annotations

from econguard.validators.base import AssumptionValidator, BaseValidator
from econguard.validators.did import (
    AnticipationValidator,
    AttritionValidator,
    ParallelTrendsValidator,
    SpilloverValidator,
)
from econguard.validators.iv import (
    ExclusionValidator,
    FirstStageValidator,
    OveridentificationValidator,
)
from econguard.validators.suite import ValidationSuite

__all__ = [
    "AssumptionValidator",
    "BaseValidator",
    "ParallelTrendsValidator",
    "AnticipationValidator",
    "AttritionValidator",
    "SpilloverValidator",
    "FirstStageValidator",
    "ExclusionValidator",
    "OveridentificationValidator",
    "ValidationSuite",
]
