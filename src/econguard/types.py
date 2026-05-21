# src/econguard/types.py
"""Core type primitives for EconGuard. All enums and TypeAliases used library-wide."""
from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

if TYPE_CHECKING:
    import numpy as np


# ── Estimand ──────────────────────────────────────────────────────────────────
class Estimand(StrEnum):
    ATE = "average_treatment_effect"
    ATT = "average_treatment_effect_on_treated"
    ATU = "average_treatment_effect_on_untreated"
    LATE = "local_average_treatment_effect"
    CATE = "conditional_average_treatment_effect"


# ── Identification strategies ─────────────────────────────────────────────────
class IdentificationStrategy(StrEnum):
    DIFF_IN_DIFF = "difference_in_differences"
    INSTRUMENTAL_VAR = "instrumental_variables"
    REGRESSION_DISC = "regression_discontinuity"
    SYNTHETIC_CONTROL = "synthetic_control"
    MATCHING = "matching"
    DOUBLE_ML = "double_machine_learning"


# ── Treatment timing ──────────────────────────────────────────────────────────
class TreatmentTiming(StrEnum):
    SHARP = "sharp"       # single cohort, single period
    STAGGERED = "staggered"   # multiple cohorts, multiple adoption dates
    FUZZY = "fuzzy"       # non-compliance present


# ── RDD design type ───────────────────────────────────────────────────────────
class RDDDesign(StrEnum):
    SHARP = "sharp"
    FUZZY = "fuzzy"


# ── Assumption identifiers ────────────────────────────────────────────────────
class Assumption(StrEnum):
    PARALLEL_TRENDS = "parallel_trends"
    PARALLEL_TRENDS_CONDITIONAL = "parallel_trends_conditional"
    NO_ANTICIPATION = "no_anticipation"
    SUTVA = "stable_unit_treatment_value"
    NO_INTERFERENCE = "no_interference"
    NO_ATTRITION_BIAS = "no_differential_attrition"
    INSTRUMENT_RELEVANCE = "instrument_relevance"
    INSTRUMENT_EXCLUSION = "instrument_exclusion_restriction"
    INSTRUMENT_MONOTONICITY = "instrument_monotonicity"
    RDD_CONTINUITY = "rdd_running_variable_continuity"
    RDD_NO_MANIPULATION = "rdd_no_manipulation_of_running_variable"
    COVARIATE_BALANCE = "covariate_balance_at_threshold"
    DONOR_POOL_CONVEXITY = "synthetic_control_convex_hull"
    COMMON_SUPPORT = "common_support_overlap"


# ── Verdict taxonomy ──────────────────────────────────────────────────────────
class Verdict(StrEnum):
    VALID = "valid"
    VALID_CONDITIONAL = "valid_conditional"  # marginal; proceed with caveat
    FRAGILE = "fragile"            # weak; sensitivity required
    INVALID = "invalid"            # hard failure; do not estimate


# ── Sensitivity methods ───────────────────────────────────────────────────────
class SensitivityMethod(StrEnum):
    RAMBACHAN_ROTH = "rambachan_roth_2023"
    OSTER_DELTA = "oster_2019"
    ROSENBAUM = "rosenbaum_bounds"
    SPEC_CURVE = "specification_curve"


# ── Type aliases (Python 3.12 `type` keyword) ────────────────────────────────
type UnitID = str | int
type TimeID = str | int
type FloatArray = np.ndarray  # shape (n,) or (n, k)

# ── Annotated numeric primitives ──────────────────────────────────────────────
type Probability = Annotated[float, Field(ge=0.0, le=1.0)]
type PValue = Annotated[float, Field(ge=0.0, le=1.0)]
type SignificanceLevel = Annotated[float, Field(ge=0.001, le=0.20)]
