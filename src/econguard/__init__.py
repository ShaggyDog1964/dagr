# src/econguard/__init__.py
"""
EconGuard: Causal identification contracts for production econometrics.

Usage:
    import econguard as eg
    from econguard.contracts import DiffInDiffContract, IVContract
    from econguard.types import Assumption, Estimand

The four core modules:
    econguard.contracts  — Identification contract schemas (Pydantic v2)
    econguard.validators — Assumption test battery (Phase 2)
    econguard.sensitivity — Robustness and sensitivity engine (Phase 3)
    econguard.ledger     — Audit ledger and MCP integration (Phase 4)
"""
from __future__ import annotations

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.guard import activate_contract, get_active_contract, requires_contract
from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationResult, ValidationSuiteResult
from econguard.estimators.base import BaseEstimator
from econguard.estimators.did import (
    CallawaySantAnnaEstimator,
    ConditionalDiDEstimator,
    TwoWayFEEstimator,
)
from econguard.estimators.dispatcher import dispatch_did_estimator, dispatch_iv_estimator
from econguard.estimators.iv import GMMIVEstimator, LIMLEstimator, TwoSLSEstimator
from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.exceptions import ContractViolationError, IdentificationError
from econguard.ledger.ledger import AuditLedger
from econguard.ledger.report import (
    EstimatesSection,
    IdentificationReport,
    IdentificationSection,
    SensitivitySummary,
)
from econguard.sensitivity.config import SensitivityConfig
from econguard.sensitivity.oster import OsterConfig, OsterDelta, OsterReport
from econguard.sensitivity.rambachan_roth import (
    RambachanRothReport,
    RambachanRothSensitivity,
    RRConfig,
)
from econguard.sensitivity.spec_curve import (
    SpecCurveReport,
    SpecificationCurveEngine,
    SpecificationUniverse,
)
from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    TreatmentTiming,
    Verdict,
)

__version__: str = "0.1.0"

__all__: list[str] = [
    "DiffInDiffContract",
    "IVContract",
    "ValidationResult",
    "ValidationSuiteResult",
    "PointEstimate",
    "EconGuardResults",
    "BaseEstimator",
    "dispatch_did_estimator",
    "dispatch_iv_estimator",
    "TwoWayFEEstimator",
    "ConditionalDiDEstimator",
    "CallawaySantAnnaEstimator",
    "TwoSLSEstimator",
    "LIMLEstimator",
    "GMMIVEstimator",
    "SensitivityConfig",
    "OsterConfig",
    "OsterDelta",
    "OsterReport",
    "RRConfig",
    "RambachanRothReport",
    "RambachanRothSensitivity",
    "SpecificationUniverse",
    "SpecCurveReport",
    "SpecificationCurveEngine",
    "AuditLedger",
    "IdentificationReport",
    "IdentificationSection",
    "EstimatesSection",
    "SensitivitySummary",
    "activate_contract",
    "get_active_contract",
    "requires_contract",
    "IdentificationError",
    "ContractViolationError",
    "Assumption",
    "Estimand",
    "IdentificationStrategy",
    "TreatmentTiming",
    "Verdict",
    "__version__",
]
