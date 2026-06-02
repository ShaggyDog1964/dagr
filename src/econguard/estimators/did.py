# src/econguard/estimators/did.py
"""
Difference-in-Differences estimators for EconGuard.

Three estimators covering the full DiD design space:

TwoWayFEEstimator
    TWFE via pyfixest (unit + time FE, clustered SEs).
    Dispatched for SHARP DiD without covariates.

ConditionalDiDEstimator
    Regression-adjustment estimator via statsmodels OLS.
    First-differences outcome regressed on treatment indicator + covariates.
    Dispatched for SHARP DiD with covariates / PARALLEL_TRENDS_CONDITIONAL.

CallawaySantAnnaEstimator
    Cohort-time ATT(g, t) via 2x2 DiD against never-treated controls,
    aggregated with cohort-size weights (Callaway & Sant'Anna 2021).
    Dispatched for STAGGERED DiD.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.stats import norm

from econguard.estimators.base import BaseEstimator
from econguard.estimators.results import EconGuardResults, PointEstimate
from econguard.exceptions import EconGuardError, EstimatorDispatchError
from econguard.types import IdentificationStrategy

if TYPE_CHECKING:
    import pandas as pd

    from econguard.contracts.did import DiffInDiffContract


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _group_mean_var_n(
    df: pd.DataFrame,  # type: ignore[name-defined]
    unit_var: str,
    time_var: str,
    outcome_var: str,
    units: Any,
    t: int,
) -> tuple[float, float, int]:
    """Return (mean, variance, n) for *units* at time *t*."""
    sub = df[df[unit_var].isin(units) & (df[time_var] == t)][outcome_var]
    n = len(sub)
    if n == 0:
        return float("nan"), 0.0, 0
    return float(sub.mean()), (float(sub.var()) if n > 1 else 0.0), n


def _pre_period_max_abs(
    df: pd.DataFrame,  # type: ignore[name-defined]
    c: DiffInDiffContract,
) -> float:
    """
    Estimate max absolute pre-period event-study coefficient via 2x2 DiD.

    For each pre-period k != -1, compares (k, -1) using the reference period
    (one period before treatment) as baseline.  Returns max abs coefficient.
    """
    try:
        ever_treated_s = df.groupby(c.unit_var)[c.treatment_var].max()
        df2 = df.copy()
        df2["_ever"] = df2[c.unit_var].map(ever_treated_s)

        treated_starts = (
            df2[(df2["_ever"] == 1) & (df2[c.treatment_var] == 1)]
            .groupby(c.unit_var)[c.time_var]
            .min()
        )
        if len(treated_starts) == 0:
            return 0.0

        treat_time = int(treated_starts.mode().iloc[0])
        ref_time = treat_time - 1  # relative time = -1

        coefs: list[float] = []
        for rel_t in c.pre_periods:
            if rel_t == -1:
                continue
            actual_t = treat_time + rel_t
            mask = df2[c.time_var].isin([ref_time, actual_t])
            sub = df2[mask].copy()
            if len(sub) == 0:
                continue

            sub["_post"] = (sub[c.time_var] == actual_t).astype(int)
            sub["_inter"] = sub["_ever"] * sub["_post"]
            X_mat = np.column_stack([
                np.ones(len(sub)),
                sub["_ever"].values,
                sub["_post"].values,
                sub["_inter"].values,
            ])
            beta, *_ = np.linalg.lstsq(X_mat, sub[c.outcome_var].values.astype(float), rcond=None)
            coefs.append(abs(float(beta[3])))

        return max(coefs) if coefs else 0.0
    except Exception:
        return 0.0


def _simple_by_period(
    df: pd.DataFrame,  # type: ignore[name-defined]
    c: DiffInDiffContract,
) -> dict[str, Any]:
    """Naive treated-vs-control mean difference by time period."""
    by_period: dict[str, Any] = {}
    for t in sorted(df[c.time_var].unique()):
        sub = df[df[c.time_var] == t]
        treated = sub[sub[c.treatment_var] == 1][c.outcome_var]
        control = sub[sub[c.treatment_var] == 0][c.outcome_var]
        if len(treated) > 0 and len(control) > 0:
            by_period[str(int(t))] = {"att": float(treated.mean() - control.mean())}
    return by_period


# ─────────────────────────────────────────────────────────────────────────────
# TwoWayFEEstimator
# ─────────────────────────────────────────────────────────────────────────────

class TwoWayFEEstimator(BaseEstimator):
    """Two-way fixed effects DiD estimator backed by pyfixest."""

    def __init__(self, contract: DiffInDiffContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "TwoWayFE"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        try:
            import pyfixest as pf  # type: ignore[import-untyped]
        except ImportError as exc:
            raise EstimatorDispatchError(
                "pyfixest is required for TwoWayFEEstimator but is not installed.\n"
                "Install it with: pip install 'dagr-py[estimators]'\n"
                "Or directly:     pip install pyfixest"
            ) from exc

        c = self._contract
        df = data.to_pandas()
        cluster = c.cluster_var or c.unit_var

        formula = f"{c.outcome_var} ~ {c.treatment_var} | {c.unit_var} + {c.time_var}"
        fit = pf.feols(formula, data=df, vcov={"CRV1": cluster})

        coef = float(fit.coef()[c.treatment_var])
        se = float(fit.se()[c.treatment_var])
        pval = float(fit.pvalue()[c.treatment_var])
        z = float(norm.ppf(0.975))

        return EconGuardResults(
            point_estimate=PointEstimate(
                value=coef,
                std_err=se,
                ci_lower=coef - z * se,
                ci_upper=coef + z * se,
                p_value=pval,
                n_obs=len(data),
            ),
            estimand=c.estimand,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator=self.estimator_name,
            contract_id=c.contract_id,
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            by_period=_simple_by_period(df, c),
            raw_metadata={"pre_period_max_abs": _pre_period_max_abs(df, c)},
        )


# ─────────────────────────────────────────────────────────────────────────────
# ConditionalDiDEstimator
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalDiDEstimator(BaseEstimator):
    """
    Regression-adjustment conditional DiD estimator (statsmodels OLS, HC1 SEs).

    Computes unit-level first differences (post mean - pre mean), then regresses
    delta_Y on a treatment dummy and any declared covariates.  The treatment
    coefficient is the ATT.
    """

    def __init__(self, contract: DiffInDiffContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "ConditionalDiD"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        import statsmodels.api as sm  # type: ignore[import-untyped]

        c = self._contract
        df = data.to_pandas()

        # Identify ever-treated units and infer treatment start from data.
        # c.pre_periods / c.post_periods are RELATIVE period labels, not absolute years.
        treat_status_max = df.groupby(c.unit_var)[c.treatment_var].max()
        treat_units_set = treat_status_max[treat_status_max > 0].index
        if len(treat_units_set) == 0:
            raise EconGuardError("ConditionalDiDEstimator: no treated units found.")
        treat_start = int(
            df[df[c.unit_var].isin(treat_units_set) & (df[c.treatment_var] > 0)][c.time_var].min()
        )

        df_post = (
            df[df[c.time_var] >= treat_start]
            .groupby(c.unit_var)[c.outcome_var]
            .mean()
            .rename("_y_post")
        )
        df_pre = (
            df[df[c.time_var] < treat_start]
            .groupby(c.unit_var)[c.outcome_var]
            .mean()
            .rename("_y_pre")
        )
        treat_status = treat_status_max.rename("_D")

        unit_df = (
            df_post.to_frame()
            .join(df_pre.to_frame())
            .join(treat_status.to_frame())
        )
        unit_df["_delta_y"] = unit_df["_y_post"] - unit_df["_y_pre"]

        if c.covariates:
            for cov in c.covariates:
                cov_avg = df.groupby(c.unit_var)[cov].mean().rename(f"_cov_{cov}")
                unit_df = unit_df.join(cov_avg)

        unit_df = unit_df.dropna(subset=["_delta_y", "_D"])

        X_cols = ["_D"] + [f"_cov_{cov}" for cov in c.covariates]
        X = sm.add_constant(unit_df[X_cols].values.astype(float), has_constant="add")
        y = unit_df["_delta_y"].values.astype(float)
        ols = sm.OLS(y, X).fit(cov_type="HC1")

        att = float(ols.params[1])
        se = float(ols.bse[1])
        pval = float(ols.pvalues[1])
        z = float(norm.ppf(0.975))

        return EconGuardResults(
            point_estimate=PointEstimate(
                value=att,
                std_err=se,
                ci_lower=att - z * se,
                ci_upper=att + z * se,
                p_value=pval,
                n_obs=len(data),
            ),
            estimand=c.estimand,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator=self.estimator_name,
            contract_id=c.contract_id,
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            raw_metadata={"pre_period_max_abs": _pre_period_max_abs(df, c)},
        )


# ─────────────────────────────────────────────────────────────────────────────
# CallawaySantAnnaEstimator
# ─────────────────────────────────────────────────────────────────────────────

class CallawaySantAnnaEstimator(BaseEstimator):
    """
    Simplified Callaway & Sant'Anna (2021) staggered DiD estimator.

    Computes ATT(g, t) for each cohort g and post-period t via 2x2 DiD
    against never-treated controls, then aggregates with cohort-size weights.
    """

    def __init__(self, contract: DiffInDiffContract) -> None:
        self._contract = contract

    @property
    def estimator_name(self) -> str:
        return "CallawaySantAnna"

    def fit(self, data: pl.DataFrame) -> EconGuardResults:
        c = self._contract
        assert c.treatment_date_var is not None  # enforced by contract validator

        df = data.to_pandas()

        # Identify ever-treated vs never-treated via the treatment indicator column.
        # This is robust to treatment_date encoding conventions (NaN or 0 for never-treated).
        unit_max_treat = df.groupby(c.unit_var)[c.treatment_var].max()
        never_treated_units = unit_max_treat[unit_max_treat == 0].index.to_numpy()

        # Infer cohort (g) for each ever-treated unit as first year where treated==1
        ever_treated_set = unit_max_treat[unit_max_treat > 0].index
        treatment_starts = (
            df[df[c.unit_var].isin(ever_treated_set) & (df[c.treatment_var] > 0)]
            .groupby(c.unit_var)[c.time_var]
            .min()
        )
        cohort_map: dict[int, list[int]] = {}
        for uid, g_val in treatment_starts.items():
            g_int = int(g_val)
            if g_int not in cohort_map:
                cohort_map[g_int] = []
            cohort_map[g_int].append(uid)

        cohorts = sorted(cohort_map.keys())
        all_times = sorted(int(t) for t in df[c.time_var].unique())

        atts: list[float] = []
        ses: list[float] = []
        weights: list[float] = []
        by_cohort: dict[str, Any] = {}

        for g in cohorts:
            cohort_units = cohort_map[g]
            n_g = len(cohort_units)
            if n_g == 0 or len(never_treated_units) == 0:
                continue

            pre_t = g - 1
            post_times = [t for t in all_times if t >= g]
            g_atts: list[float] = []

            for t in post_times:
                att_gt, se_gt = _att_gt(
                    df=df,
                    unit_var=c.unit_var,
                    time_var=c.time_var,
                    outcome_var=c.outcome_var,
                    cohort_units=cohort_units,
                    control_units=never_treated_units,
                    pre_t=pre_t,
                    post_t=t,
                )
                if np.isfinite(se_gt) and se_gt > 0:
                    atts.append(att_gt)
                    ses.append(se_gt)
                    weights.append(float(n_g))
                    g_atts.append(att_gt)

            if g_atts:
                by_cohort[str(g)] = {
                    "att": float(np.mean(g_atts)),
                    "n_units": n_g,
                    "n_post_periods": len(g_atts),
                }

        if not atts:
            raise EconGuardError(
                "CallawaySantAnnaEstimator: no valid ATT(g,t) estimates. "
                "Verify that never-treated units exist and treatment_date_var is correct."
            )

        w = np.array(weights)
        w_norm = w / w.sum()
        att_overall = float(np.dot(w_norm, np.array(atts)))
        se_overall = float(np.sqrt(np.dot(w_norm**2, np.array(ses) ** 2)))
        if se_overall <= 0:
            se_overall = float(np.std(atts) / max(np.sqrt(len(atts)), 1.0))

        z = float(norm.ppf(0.975))
        pval = float(2.0 * float(norm.sf(abs(att_overall / max(se_overall, 1e-12)))))

        return EconGuardResults(
            point_estimate=PointEstimate(
                value=att_overall,
                std_err=se_overall,
                ci_lower=att_overall - z * se_overall,
                ci_upper=att_overall + z * se_overall,
                p_value=pval,
                n_obs=len(data),
            ),
            estimand=c.estimand,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator=self.estimator_name,
            contract_id=c.contract_id,
            n_units=data[c.unit_var].n_unique(),
            n_periods=data[c.time_var].n_unique(),
            by_cohort=by_cohort,
            raw_metadata={"pre_period_max_abs": _pre_period_max_abs(df, c)},
        )


def _att_gt(
    df: pd.DataFrame,  # type: ignore[name-defined]
    unit_var: str,
    time_var: str,
    outcome_var: str,
    cohort_units: Any,
    control_units: Any,
    pre_t: int,
    post_t: int,
) -> tuple[float, float]:
    """
    Compute ATT(g, t) via 2x2 DiD against never-treated controls.

    ATT(g,t) = [E[Y|cohort,post_t] - E[Y|cohort,pre_t]]
             - [E[Y|control,post_t] - E[Y|control,pre_t]]
    """
    c_post_m, c_post_v, c_post_n = _group_mean_var_n(
        df, unit_var, time_var, outcome_var, cohort_units, post_t
    )
    c_pre_m, c_pre_v, c_pre_n = _group_mean_var_n(
        df, unit_var, time_var, outcome_var, cohort_units, pre_t
    )
    k_post_m, k_post_v, k_post_n = _group_mean_var_n(
        df, unit_var, time_var, outcome_var, control_units, post_t
    )
    k_pre_m, k_pre_v, k_pre_n = _group_mean_var_n(
        df, unit_var, time_var, outcome_var, control_units, pre_t
    )

    if any(np.isnan([c_post_m, c_pre_m, k_post_m, k_pre_m])):
        return 0.0, float("nan")
    if 0 in (c_post_n, c_pre_n, k_post_n, k_pre_n):
        return 0.0, float("nan")

    att_gt = (c_post_m - c_pre_m) - (k_post_m - k_pre_m)
    var_gt = (
        c_post_v / c_post_n
        + c_pre_v / c_pre_n
        + k_post_v / k_post_n
        + k_pre_v / k_pre_n
    )
    return float(att_gt), float(np.sqrt(max(var_gt, 1e-12)))
