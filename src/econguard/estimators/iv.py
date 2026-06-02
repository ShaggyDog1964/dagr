# src/econguard/estimators/iv.py
"""
Instrumental Variables estimators for EconGuard.

Three estimators backed by the linearmodels package:

TwoSLSEstimator   — Two-Stage Least Squares (default for just- and over-identified)
LIMLEstimator     — Limited Information Maximum Likelihood
GMMIVEstimator    — Generalized Method of Moments IV (efficient for overidentification)

All require: pip install 'econguard[estimators]'
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
from scipy.stats import norm

from econguard.estimators.base import BaseEstimator
from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.exceptions import EstimatorDispatchError
from econguard.types import IdentificationStrategy

if TYPE_CHECKING:
    import pandas as pd

    from econguard.contracts.iv import IVContract


def _require_linearmodels() -> Any:
    try:
        import linearmodels.iv as lm_iv  # type: ignore[import-untyped]
        return lm_iv
    except ImportError as exc:
        raise EstimatorDispatchError(
            "linearmodels is required for IV estimators but is not installed.\n"
            "Install it with: pip install 'dagr-py[estimators]'\n"
            "Or directly:     pip install linearmodels"
        ) from exc


def _build_iv_arrays(
    df: pd.DataFrame,  # type: ignore[name-defined]
    c: IVContract,
) -> tuple[Any, Any, Any, Any]:
    """
    Build (dependent, exog, endog, instruments) arrays for linearmodels.

    exog includes an intercept column.  If no exogenous controls are declared,
    exog is a constant-only DataFrame.
    """
    import pandas as pd  # type: ignore[import-untyped]

    y = df[[c.outcome_var]]
    endog = df[list(c.endogenous_vars)]
    instruments = df[list(c.instruments)]

    const = pd.Series(1.0, index=df.index, name="Intercept")
    if c.exogenous_controls:
        exog = pd.concat([const.to_frame(), df[list(c.exogenous_controls)]], axis=1)
    else:
        exog = const.to_frame()

    return y, exog, endog, instruments


def _extract_iv_results(
    res: Any,
    c: IVContract,
    n_obs: int,
    n_units: int,
    n_periods: int,
    estimator_name: str,
) -> EconGuardResults:
    """Extract standardised results from a linearmodels IV fit object."""
    endog_name = c.endogenous_vars[0]

    coef = float(res.params[endog_name])
    se = float(res.std_errors[endog_name])
    pval = float(res.pvalues[endog_name])
    z = float(norm.ppf(0.975))

    # First-stage F-statistic (stored in res.first_stage if available)
    first_stage_f: float = 0.0
    try:
        fs = res.first_stage
        if hasattr(fs, "diagnostics") and "f.stat" in fs.diagnostics:
            first_stage_f = float(fs.diagnostics.loc["f.stat", "statistic"])
        elif hasattr(fs, "f_statistic"):
            first_stage_f = float(fs.f_statistic.stat)
    except Exception:
        pass

    return EconGuardResults(
        point_estimate=PointEstimate(
            value=coef,
            std_err=se,
            ci_lower=coef - z * se,
            ci_upper=coef + z * se,
            p_value=pval,
            n_obs=n_obs,
        ),
        estimand=c.estimand,
        strategy=IdentificationStrategy.INSTRUMENTAL_VAR,
        estimator=estimator_name,
        contract_id=c.contract_id,
        n_units=n_units,
        n_periods=n_periods,
        raw_metadata={
            "first_stage_f": first_stage_f,
            "is_overidentified": c.is_overidentified,
            "n_instruments": len(c.instruments),
            "n_endogenous": len(c.endogenous_vars),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# TwoSLSEstimator
# ─────────────────────────────────────────────────────────────────────────────

class TwoSLSEstimator(BaseEstimator):
    """Two-Stage Least Squares IV estimator via linearmodels.IV2SLS."""

    def __init__(self, contract: IVContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "IV2SLS"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        lm_iv = _require_linearmodels()
        c = self._contract
        df = data.to_pandas()

        y, exog, endog, instruments = _build_iv_arrays(df, c)
        mod = lm_iv.IV2SLS(y, exog, endog, instruments)
        res = mod.fit(cov_type="robust")

        return _extract_iv_results(
            res=res,
            c=c,
            n_obs=len(data),
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            estimator_name=self.estimator_name,
        )


# ─────────────────────────────────────────────────────────────────────────────
# LIMLEstimator
# ─────────────────────────────────────────────────────────────────────────────

class LIMLEstimator(BaseEstimator):
    """Limited Information Maximum Likelihood IV estimator via linearmodels.IVLIML."""

    def __init__(self, contract: IVContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "IVLIML"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        lm_iv = _require_linearmodels()
        c = self._contract
        df = data.to_pandas()

        y, exog, endog, instruments = _build_iv_arrays(df, c)
        mod = lm_iv.IVLIML(y, exog, endog, instruments)
        res = mod.fit(cov_type="robust")

        return _extract_iv_results(
            res=res,
            c=c,
            n_obs=len(data),
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            estimator_name=self.estimator_name,
        )


# ─────────────────────────────────────────────────────────────────────────────
# GMMIVEstimator
# ─────────────────────────────────────────────────────────────────────────────

class GMMIVEstimator(BaseEstimator):
    """
    Generalized Method of Moments IV estimator via linearmodels.IVGMM.

    Efficient for overidentified systems; runs GMM with robust (2-step) weighting.
    """

    def __init__(self, contract: IVContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "IVGMM"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        lm_iv = _require_linearmodels()
        c = self._contract
        df = data.to_pandas()

        y, exog, endog, instruments = _build_iv_arrays(df, c)
        mod = lm_iv.IVGMM(y, exog, endog, instruments)
        res = mod.fit(cov_type="robust")

        return _extract_iv_results(
            res=res,
            c=c,
            n_obs=len(data),
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            estimator_name=self.estimator_name,
        )
