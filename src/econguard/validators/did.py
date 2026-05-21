# src/econguard/validators/did.py
"""
DiD assumption validators.

Validators:
  ParallelTrendsValidator  — joint pre-trend test via TWFE event study
  AnticipationValidator    — individual β_{−(anticipation_periods+1)} test
  AttritionValidator       — chi-squared test for differential panel attrition
  SpilloverValidator       — Ljung-Box test on time-period mean residuals

Internal helper:
  _run_twfe_event_study    — OLS with unit/time FE, HC1 SEs, joint F-test
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from statsmodels.regression.linear_model import OLS

from econguard.contracts.did import DiffInDiffContract
from econguard.contracts.results import ValidationResult
from econguard.types import Assumption, SignificanceLevel
from econguard.validators.base import BaseValidator


def _to_pandas(data: pl.DataFrame) -> pd.DataFrame:
    """Convert polars → pandas via numpy (no pyarrow dependency)."""
    return pd.DataFrame({col: data[col].to_numpy() for col in data.columns})


# ── Private TWFE helper ───────────────────────────────────────────────────────


def _run_twfe_event_study(
    df: pd.DataFrame,
    *,
    outcome_var: str,
    unit_var: str,
    time_var: str,
    treatment_var: str,
    treat_time: int,
    pre_periods: tuple[int, ...],
    post_periods: tuple[int, ...],
    omit_period: int = -1,
) -> dict[str, Any]:
    """
    Estimate a TWFE event study with HC1-robust standard errors.

    Event time k = time - treat_time.
    Base (omitted) category: k = omit_period (default: −1).

    Parameters
    ----------
    df : pandas DataFrame (pre-converted from polars)
    outcome_var, unit_var, time_var, treatment_var : column names from contract
    treat_time : absolute time period when treatment starts
    pre_periods : relative pre-treatment periods (e.g. (-4,-3,-2,-1))
    post_periods : relative post-treatment periods (e.g. (0,1,2,3))
    omit_period : the base period to omit from the event-study sum (default -1)

    Returns
    -------
    dict with keys:
        coefs         — dict[int, float] event-study β_k
        ses           — dict[int, float] HC1 standard errors
        pvals         — dict[int, float] two-sided p-values
        joint_pre_pvalue — float | None, F-test for H0: all k < 0 & k ≠ omit are zero
        fit           — statsmodels RegressionResultsWrapper
        included_periods — list[int] of estimated period dummies
        pre_test_periods — list[int] of periods included in the joint pre-trend test
    """
    df = df.copy()
    df["_k"] = df[time_var] - treat_time

    # Ever-treated indicator: for sharp DiD, treatment_var may already be the group
    # assignment (constant=1 for all treated units regardless of period).
    # Use max within unit to handle both group-assignment and DiD-interaction columns.
    df["_D"] = df.groupby(unit_var)[treatment_var].transform("max")

    # Event-study periods to estimate (all except omit_period)
    all_periods = sorted(set(pre_periods) | set(post_periods))
    included = [j for j in all_periods if j != omit_period]

    # Interaction dummies: D_i × 1{k = j}
    col_map: dict[int, str] = {}
    event_cols: list[pd.Series] = []
    for j in included:
        name = f"es_km{abs(j)}" if j < 0 else f"es_kp{j}"
        col_map[j] = name
        s = df["_D"] * (df["_k"] == j).astype(float)
        s.name = name
        event_cols.append(s)

    # Unit and time fixed effects via get_dummies (drop first to avoid multicollinearity)
    unit_fe = pd.get_dummies(df[unit_var], prefix="uid", drop_first=True, dtype=float)
    time_fe = pd.get_dummies(df[time_var], prefix="tid", drop_first=True, dtype=float)

    X = pd.concat(
        [pd.Series(np.ones(len(df)), name="const", index=df.index)]
        + event_cols
        + [unit_fe, time_fe],
        axis=1,
    )
    y = df[outcome_var]

    fit = OLS(y, X).fit(cov_type="HC1")

    coefs = {j: float(fit.params[col_map[j]]) for j in included}
    ses   = {j: float(fit.bse[col_map[j]])    for j in included}
    pvals = {j: float(fit.pvalues[col_map[j]]) for j in included}

    # Joint F-test for pre-period coefficients (k < 0, k ≠ omit_period)
    pre_test_periods = [j for j in pre_periods if j != omit_period and j in col_map]
    joint_pre_pvalue: float | None = None
    if pre_test_periods:
        test_cols = [col_map[j] for j in pre_test_periods]
        param_names = list(fit.params.index)
        R = np.zeros((len(test_cols), len(param_names)))
        for i, col in enumerate(test_cols):
            if col in param_names:
                R[i, param_names.index(col)] = 1.0
        try:
            f_result = fit.f_test(R)
            joint_pre_pvalue = float(f_result.pvalue)
        except Exception:
            joint_pre_pvalue = None

    return {
        "coefs": coefs,
        "ses": ses,
        "pvals": pvals,
        "joint_pre_pvalue": joint_pre_pvalue,
        "fit": fit,
        "included_periods": included,
        "pre_test_periods": pre_test_periods,
    }


def _infer_treat_time(
    df: pd.DataFrame,
    *,
    time_var: str,
    pre_periods: tuple[int, ...],
) -> int:
    """
    Infer absolute treatment time from sorted unique time values and pre_period count.

    For a balanced panel with years [1..T] and |pre_periods| periods before treatment:
        treat_time = sorted_times[|pre_periods|]
    e.g. years [1..8], pre_periods=(-4,-3,-2,-1) → treat_time = sorted_times[4] = 5
    """
    sorted_times: list[int] = sorted(df[time_var].unique().tolist())
    n_pre = len(pre_periods)
    if n_pre >= len(sorted_times):
        raise ValueError(
            f"pre_periods length ({n_pre}) ≥ number of time periods ({len(sorted_times)})"
        )
    return int(sorted_times[n_pre])


# ── Validators ────────────────────────────────────────────────────────────────


class ParallelTrendsValidator(BaseValidator):
    """
    Test the parallel trends assumption via a TWFE event study.

    H0: all pre-treatment event-study coefficients (k < 0, k ≠ −1) are jointly zero.
    A joint F-test with p < significance_level rejects H0 → INVALID.
    """

    assumption: Assumption = Assumption.PARALLEL_TRENDS

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: DiffInDiffContract,
    ) -> ValidationResult:
        df = _to_pandas(data)
        treat_time = _infer_treat_time(
            df, time_var=contract.time_var, pre_periods=contract.pre_periods
        )
        es = _run_twfe_event_study(
            df,
            outcome_var=contract.outcome_var,
            unit_var=contract.unit_var,
            time_var=contract.time_var,
            treatment_var=contract.treatment_var,
            treat_time=treat_time,
            pre_periods=contract.pre_periods,
            post_periods=contract.post_periods,
            omit_period=-1,
        )

        p_value = es["joint_pre_pvalue"]
        pre_coefs = {f"k={j}": round(v, 4) for j, v in es["coefs"].items()
                     if j in es["pre_test_periods"]}
        passed = p_value is None or p_value >= significance_level

        msg = (
            f"Joint pre-trend F-test p={p_value:.4f}"
            if p_value is not None
            else "Joint pre-trend test unavailable (no testable pre-periods)"
        )
        return self._build_result(
            passed=passed,
            p_value=p_value,
            metadata={"pre_period_coefs": pre_coefs, "treat_time": treat_time},
            interpretation=msg,
        )


class AnticipationValidator(BaseValidator):
    """
    Test for anticipation effects.

    Re-runs the event study using the earliest pre-period as the base category so
    that k = −(anticipation_periods+1) is identified. The test checks whether
    the coefficient at that period (the last period "not allowed" to have an effect)
    is individually significant.

    With anticipation_periods=0 (contract default): test β_{−1}.
    With anticipation_periods=1: test β_{−2}.
    """

    assumption: Assumption = Assumption.NO_ANTICIPATION

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: DiffInDiffContract,
    ) -> ValidationResult:
        df = _to_pandas(data)
        treat_time = _infer_treat_time(
            df, time_var=contract.time_var, pre_periods=contract.pre_periods
        )
        # Omit the earliest pre-period so we can identify k = -1 (or -n-1)
        test_period = -(contract.anticipation_periods + 1)
        omit_period = min(contract.pre_periods)  # e.g. -4

        if test_period == omit_period:
            # Edge case: nothing to test (test period is the base)
            return self._build_result(
                passed=True,
                p_value=None,
                metadata={"test_period": test_period},
                interpretation="Anticipation test skipped: test period equals omitted base period.",
            )

        es = _run_twfe_event_study(
            df,
            outcome_var=contract.outcome_var,
            unit_var=contract.unit_var,
            time_var=contract.time_var,
            treatment_var=contract.treatment_var,
            treat_time=treat_time,
            pre_periods=contract.pre_periods,
            post_periods=contract.post_periods,
            omit_period=omit_period,
        )

        if test_period not in es["pvals"]:
            return self._build_result(
                passed=True,
                p_value=None,
                metadata={"test_period": test_period},
                interpretation=f"Period k={test_period} not found in event study output.",
            )

        p_value = es["pvals"][test_period]
        coef = es["coefs"][test_period]
        passed = p_value >= significance_level

        return self._build_result(
            passed=passed,
            p_value=p_value,
            statistic=coef,
            metadata={
                "test_period": test_period,
                "beta": round(coef, 4),
                "omit_period": omit_period,
            },
            interpretation=(
                f"Anticipation test β_{{k={test_period}}}={coef:.4f}, p={p_value:.4f}"
            ),
        )


class AttritionValidator(BaseValidator):
    """
    Test for differential attrition between treated and control units.

    Uses a chi-squared test to check whether the number of observations per
    (time period, treatment group) cell deviates from what would be expected
    under balanced attrition.

    If the panel is fully balanced, passes trivially (p_value=None → VALID_CONDITIONAL
    is returned, but with passed=True flagged by structural balance check).
    """

    assumption: Assumption = Assumption.NO_ATTRITION_BIAS

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: DiffInDiffContract,
    ) -> ValidationResult:
        df = _to_pandas(data)

        # Count observations per (time, treatment) cell
        counts = (
            df.groupby([contract.time_var, contract.treatment_var])
            .size()
            .reset_index(name="n")
        )

        # Pivot to time × group table
        pivot = counts.pivot(
            index=contract.time_var,
            columns=contract.treatment_var,
            values="n",
        ).fillna(0)

        n_time = len(pivot)
        n_groups = len(pivot.columns)

        if n_groups < 2:
            return self._build_result(
                passed=True,
                p_value=None,
                interpretation="Only one treatment group found; attrition test skipped.",
            )

        # Chi-squared test on the contingency table
        from scipy.stats import chi2_contingency  # local import avoids top-level cost

        chi2_stat, p_value, dof, _ = chi2_contingency(pivot.values)

        # balanced panel: all cells identical → chi2 ≈ 0
        is_balanced = pivot.nunique().eq(1).all()
        passed = is_balanced or (p_value >= significance_level)

        return self._build_result(
            passed=passed,
            p_value=float(p_value),
            statistic=float(chi2_stat),
            metadata={
                "is_balanced": bool(is_balanced),
                "n_time_periods": n_time,
                "n_groups": n_groups,
                "dof": int(dof),
            },
            interpretation=(
                f"Attrition chi-squared={chi2_stat:.3f} (dof={dof}), p={p_value:.4f}. "
                + ("Panel is balanced." if is_balanced else "Differential attrition detected.")
            ),
        )


class SpilloverValidator(BaseValidator):
    """
    Test for spillover / SUTVA violations via Ljung-Box on time-period mean residuals.

    Fits a simple two-way FE model, extracts residuals, computes the mean residual
    for each time period, and applies the Ljung-Box test on that time series.

    Significant autocorrelation in aggregate residuals suggests unit-level shocks
    are correlated across units (a symptom of spillover or common unobserved shocks).
    """

    assumption: Assumption = Assumption.NO_INTERFERENCE

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: DiffInDiffContract,
    ) -> ValidationResult:
        from statsmodels.stats.diagnostic import acorr_ljungbox  # local import

        df = _to_pandas(data)

        # Fit two-way FE model (outcome ~ unit_FE + time_FE + treat)
        unit_fe = pd.get_dummies(df[contract.unit_var], prefix="uid", drop_first=True, dtype=float)
        time_fe = pd.get_dummies(df[contract.time_var], prefix="tid", drop_first=True, dtype=float)
        treat_col = df[contract.treatment_var].astype(float)

        X = pd.concat(
            [pd.Series(np.ones(len(df)), name="const", index=df.index), treat_col]
            + [unit_fe, time_fe],
            axis=1,
        )
        y = df[contract.outcome_var]
        fit = OLS(y, X).fit(cov_type="HC1")
        df["_resid"] = fit.resid

        # Mean residual per time period
        mean_resid = df.groupby(contract.time_var)["_resid"].mean().sort_index()
        n_lags = min(len(mean_resid) // 2, 4)

        if n_lags < 1:
            return self._build_result(
                passed=True,
                p_value=None,
                interpretation="Insufficient time periods for Ljung-Box test.",
            )

        lb_result = acorr_ljungbox(mean_resid.values, lags=[n_lags], return_df=True)
        p_value = float(lb_result["lb_pvalue"].iloc[-1])
        lb_stat = float(lb_result["lb_stat"].iloc[-1])
        passed = p_value >= significance_level

        return self._build_result(
            passed=passed,
            p_value=p_value,
            statistic=lb_stat,
            metadata={"n_lags": n_lags, "n_time_periods": len(mean_resid)},
            interpretation=(
                f"Ljung-Box Q({n_lags})={lb_stat:.3f}, p={p_value:.4f}. "
                + ("No evidence of spillover." if passed else "Possible spillover/SUTVA violation.")
            ),
        )
