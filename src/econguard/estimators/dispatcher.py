# src/econguard/estimators/dispatcher.py
"""
Dispatch identification contracts to the appropriate estimator implementation.

Decision trees
--------------
DiffInDiffContract:
  STAGGERED                                  → CallawaySantAnnaEstimator
  SHARP + covariates / PARALLEL_TRENDS_CONDITIONAL → ConditionalDiDEstimator
  SHARP + no covariates                      → TwoWayFEEstimator

IVContract:
  estimator_preference == 'LIML'   → LIMLEstimator
  estimator_preference == 'GMM-IV' → GMMIVEstimator
  estimator_preference == '2SLS'   → TwoSLSEstimator  (default)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from econguard.estimators.base import BaseEstimator
from econguard.types import Assumption, TreatmentTiming

if TYPE_CHECKING:
    from econguard.contracts.did import DiffInDiffContract
    from econguard.contracts.iv import IVContract


def dispatch_did_estimator(contract: DiffInDiffContract) -> BaseEstimator:
    """Return the appropriate DiD estimator for *contract*."""
    from econguard.estimators.did import (
        CallawaySantAnnaEstimator,
        ConditionalDiDEstimator,
        TwoWayFEEstimator,
    )

    if contract.treatment_timing == TreatmentTiming.STAGGERED:
        return CallawaySantAnnaEstimator(contract)
    if (
        Assumption.PARALLEL_TRENDS_CONDITIONAL in contract.assumptions
        or contract.covariates
    ):
        return ConditionalDiDEstimator(contract)
    return TwoWayFEEstimator(contract)


def dispatch_iv_estimator(contract: IVContract) -> BaseEstimator:
    """Return the appropriate IV estimator for *contract*."""
    from econguard.estimators.iv import (
        GMMIVEstimator,
        LIMLEstimator,
        TwoSLSEstimator,
    )

    if contract.estimator_preference == "LIML":
        return LIMLEstimator(contract)
    if contract.estimator_preference == "GMM-IV":
        return GMMIVEstimator(contract)
    return TwoSLSEstimator(contract)
