"""
DAGger — The identification contract engine for the LLM era.

DAGger re-exports the full econguard API under the `dagr` namespace.

    import dagr as dg
    contract = dg.DiffInDiffContract(...)
    preflight = contract.validate(data)

The underlying implementation lives in `econguard`. This module provides
the clean `dagr` import surface for end users.
"""
from __future__ import annotations

# Version
from econguard import __version__

# Contracts
from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.guard import activate_contract, get_active_contract, requires_contract
from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationResult, ValidationSuiteResult

# Types
from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    SensitivityMethod,
    TreatmentTiming,
    Verdict,
)

# Exceptions
from econguard.exceptions import (
    BridgeError,
    ContractViolationError,
    DataCompatibilityError,
    EstimatorDispatchError,
    IdentificationError,
    SensitivityError,
)

# Estimators
from econguard.estimators.base import BaseEstimator
from econguard.estimators.did import (
    CallawaySantAnnaEstimator,
    ConditionalDiDEstimator,
    TwoWayFEEstimator,
)
from econguard.estimators.dispatcher import dispatch_did_estimator, dispatch_iv_estimator
from econguard.estimators.iv import GMMIVEstimator, LIMLEstimator, TwoSLSEstimator
from econguard.estimators.results import EconGuardResults, PointEstimate

# Sensitivity
from econguard.sensitivity.config import SensitivityConfig
from econguard.sensitivity.oster import OsterConfig, OsterDelta, OsterReport
from econguard.sensitivity.rambachan_roth import (
    RRConfig,
    RambachanRothReport,
    RambachanRothSensitivity,
)
from econguard.sensitivity.spec_curve import (
    SpecCurveReport,
    SpecificationCurveEngine,
    SpecificationUniverse,
)

# Ledger
from econguard.ledger.ledger import AuditLedger
from econguard.ledger.report import (
    EstimatesSection,
    IdentificationReport,
    IdentificationSection,
    SensitivitySummary,
)

__all__ = [
    # Meta
    "__version__",
    # Contracts
    "DiffInDiffContract",
    "IVContract",
    "ValidationResult",
    "ValidationSuiteResult",
    # Guard
    "activate_contract",
    "get_active_contract",
    "requires_contract",
    # Types
    "Assumption",
    "Estimand",
    "IdentificationStrategy",
    "SensitivityMethod",
    "TreatmentTiming",
    "Verdict",
    # Exceptions
    "BridgeError",
    "ContractViolationError",
    "DataCompatibilityError",
    "EstimatorDispatchError",
    "IdentificationError",
    "SensitivityError",
    # Estimators
    "BaseEstimator",
    "CallawaySantAnnaEstimator",
    "ConditionalDiDEstimator",
    "TwoWayFEEstimator",
    "dispatch_did_estimator",
    "dispatch_iv_estimator",
    "GMMIVEstimator",
    "LIMLEstimator",
    "TwoSLSEstimator",
    "EconGuardResults",
    "PointEstimate",
    # Sensitivity
    "SensitivityConfig",
    "OsterConfig",
    "OsterDelta",
    "OsterReport",
    "RRConfig",
    "RambachanRothReport",
    "RambachanRothSensitivity",
    "SpecCurveReport",
    "SpecificationCurveEngine",
    "SpecificationUniverse",
    # Ledger
    "AuditLedger",
    "EstimatesSection",
    "IdentificationReport",
    "IdentificationSection",
    "SensitivitySummary",
]
