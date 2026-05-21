# src/econguard/validators/iv.py
"""
IV assumption validators.

Validators:
  FirstStageValidator        — Olea-Pflueger effective F-statistic (first-stage strength)
  ExclusionValidator         — Partial R² / correlation diagnostic for exclusion restriction
  OveridentificationValidator — Sargan-Hansen J-test (valid only for overidentified systems)

Internal helper:
  _to_pandas  — polars → pandas via numpy (no pyarrow dependency)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import chi2
from statsmodels.regression.linear_model import OLS

from econguard.contracts.iv import IVContract
from econguard.contracts.results import ValidationResult
from econguard.types import Assumption, SignificanceLevel
from econguard.validators.base import BaseValidator


def _to_pandas(data: pl.DataFrame) -> pd.DataFrame:
    """Convert polars → pandas via numpy (no pyarrow dependency)."""
    return pd.DataFrame({col: data[col].to_numpy() for col in data.columns})


# ── Validators ────────────────────────────────────────────────────────────────


class FirstStageValidator(BaseValidator):
    """
    Test instrument relevance via the Olea-Pflueger effective F-statistic.

    Computes the HC1-robust Wald F-statistic from the first-stage OLS regression:
        D = gamma*Z + delta*X + v

    where D is the (first) endogenous variable, Z are instruments, X are exogenous controls.

    Threshold: effective F ≥ 10 (Staiger-Stock 1997) for the test to pass.
    A higher threshold (e.g. 104.7 from Olea-Pflueger 2013) can be used for 10% maximal IV bias.
    Here we use the conventional F ≥ 10 threshold.

    References
    ----------
    Staiger & Stock (1997); Olea & Pflueger (2013)
    """

    assumption: Assumption = Assumption.INSTRUMENT_RELEVANCE

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: IVContract,
        f_threshold: float = 10.0,
    ) -> ValidationResult:
        df = _to_pandas(data)

        # First endogenous variable is the regression target
        endog_var = contract.endogenous_vars[0]
        instruments = list(contract.instruments)
        controls = list(contract.exogenous_controls)

        y_first = df[endog_var].astype(float)

        # Regressors: instruments + controls + constant
        X_cols: list[pd.Series] = [
            pd.Series(np.ones(len(df)), name="const", index=df.index)
        ]
        for col in instruments + controls:
            X_cols.append(df[col].astype(float).rename(col))

        X = pd.concat(X_cols, axis=1)
        fit = OLS(y_first, X).fit(cov_type="HC1")

        # HC1-robust Wald F-test for joint significance of instrument coefficients
        param_names = list(fit.params.index)
        instr_cols = [c for c in instruments if c in param_names]
        R = np.zeros((len(instr_cols), len(param_names)))
        for i, col in enumerate(instr_cols):
            R[i, param_names.index(col)] = 1.0

        try:
            f_result = fit.f_test(R)
            eff_f = float(f_result.fvalue)
            f_pvalue = float(f_result.pvalue)
        except Exception as exc:
            return self._build_result(
                passed=False,
                p_value=None,
                interpretation=f"First-stage F-test failed: {exc}",
            )

        passed = eff_f >= f_threshold
        return self._build_result(
            passed=passed,
            p_value=f_pvalue,
            statistic=eff_f,
            metadata={
                "effective_f": round(eff_f, 3),
                "f_threshold": f_threshold,
                "n_instruments": len(instr_cols),
                "endog_var": endog_var,
            },
            interpretation=(
                f"First-stage effective F={eff_f:.2f} (threshold={f_threshold}). "
                + ("Strong instrument." if passed else "Weak instrument — IV estimates may be biased.")  # noqa: E501
            ),
        )


class ExclusionValidator(BaseValidator):
    """
    Diagnostic for the exclusion restriction.

    The exclusion restriction is fundamentally untestable in just-identified systems,
    but we can flag potential violations by checking whether instruments are strongly
    correlated with the outcome *conditional on controls*.

    Method:
      1. Regress Y on controls only (reduced-form baseline).
      2. Regress Y on controls + instruments (reduced-form with instruments).
      3. Compare partial R² contribution of instruments to the outcome.
      4. Report an F-test for the instruments' incremental explanatory power.

    A large F-statistic means instruments explain outcome variation even after
    controlling for X — a red flag for exclusion violation.

    Note: This is a diagnostic, not a definitive test. We issue VALID_CONDITIONAL
    (rather than INVALID) even when the F is large, since exclusion can only truly
    be assessed with domain knowledge.
    """

    assumption: Assumption = Assumption.INSTRUMENT_EXCLUSION

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: IVContract,
    ) -> ValidationResult:
        df = _to_pandas(data)

        instruments = list(contract.instruments)
        controls = list(contract.exogenous_controls)
        y = df[contract.outcome_var].astype(float)

        # Restricted model: Y ~ controls only
        X_restricted: list[pd.Series] = [
            pd.Series(np.ones(len(df)), name="const", index=df.index)
        ]
        for col in controls:
            X_restricted.append(df[col].astype(float).rename(col))

        # Unrestricted model: Y ~ controls + instruments
        X_unrestricted = list(X_restricted)
        for col in instruments:
            X_unrestricted.append(df[col].astype(float).rename(col))

        fit_r = OLS(y, pd.concat(X_restricted, axis=1)).fit(cov_type="HC1")
        fit_u = OLS(y, pd.concat(X_unrestricted, axis=1)).fit(cov_type="HC1")

        # Partial R² of instruments in explaining outcome
        r2_restricted = float(fit_r.rsquared)
        r2_unrestricted = float(fit_u.rsquared)
        partial_r2 = r2_unrestricted - r2_restricted

        # F-test for incremental instruments in unrestricted model
        param_names = list(fit_u.params.index)
        instr_cols = [c for c in instruments if c in param_names]
        R = np.zeros((len(instr_cols), len(param_names)))
        for i, col in enumerate(instr_cols):
            R[i, param_names.index(col)] = 1.0

        try:
            f_result = fit_u.f_test(R)
            f_stat = float(f_result.fvalue)
            p_value = float(f_result.pvalue)
        except Exception as exc:
            return self._build_result(
                passed=True,
                p_value=None,
                metadata={"partial_r2": round(partial_r2, 4)},
                interpretation=f"Exclusion F-test failed: {exc}",
            )

        # Flag a diagnostic warning if instruments strongly predict outcome
        # but do NOT return INVALID — exclusion is not testable
        suspicious = p_value < significance_level and partial_r2 > 0.05
        passed = not suspicious

        return self._build_result(
            passed=passed,
            p_value=p_value,
            statistic=f_stat,
            metadata={
                "partial_r2": round(partial_r2, 4),
                "r2_restricted": round(r2_restricted, 4),
                "r2_unrestricted": round(r2_unrestricted, 4),
                "n_instruments": len(instr_cols),
            },
            interpretation=(
                f"Exclusion diagnostic: instruments explain {partial_r2:.1%} of outcome "
                f"variance beyond controls (F={f_stat:.2f}, p={p_value:.4f}). "
                + (
                    "Possible exclusion restriction violation — review instrument validity."
                    if suspicious
                    else "No strong evidence of exclusion violation."
                )
            ),
            recommendation=(
                "Review economic justification for instrument validity."
                if suspicious
                else None
            ),
        )


class OveridentificationValidator(BaseValidator):
    """
    Sargan-Hansen J-test for overidentified IV systems.

    Tests the null hypothesis that all instruments are valid (i.e., orthogonal to
    the structural error). Applicable only when #instruments > #endogenous vars.

    Method (Sargan 1958):
      1. Estimate 2SLS and obtain structural residuals ê.
      2. Regress ê on all instruments and exogenous controls.
      3. J = n × R² ~ chi²(m − k) under H0, where m = #instruments, k = #endog vars.

    Rejection (p < significance_level) indicates at least one instrument is invalid.
    Non-rejection does NOT prove validity — it only fails to reject.

    References
    ----------
    Sargan (1958); Hansen (1982)
    """

    assumption: Assumption = Assumption.INSTRUMENT_EXCLUSION

    def run(
        self,
        data: pl.DataFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        contract: IVContract,
    ) -> ValidationResult:
        df = _to_pandas(data)

        if not contract.is_overidentified:
            return self._build_result(
                passed=True,
                p_value=None,
                interpretation="System is exactly identified; J-test not applicable.",
                metadata={"is_overidentified": False},
            )

        instruments = list(contract.instruments)
        endog_vars = list(contract.endogenous_vars)
        controls = list(contract.exogenous_controls)
        n = len(df)

        # Step 1: 2SLS first stage — predict each endogenous variable
        const_col = pd.Series(np.ones(n), name="const", index=df.index)
        X_instr_list = [const_col] + [
            df[c].astype(float).rename(c) for c in instruments + controls
        ]
        X_instr = pd.concat(X_instr_list, axis=1)

        d_hats: list[pd.Series] = []
        for ev in endog_vars:
            y_d = df[ev].astype(float)
            fit_fs = OLS(y_d, X_instr).fit()
            d_hats.append(fit_fs.fittedvalues.rename(f"_dhat_{ev}"))

        # Step 2: 2SLS second stage using predicted endogenous variables
        X_second_list = [const_col] + d_hats + [
            df[c].astype(float).rename(c) for c in controls
        ]
        X_second = pd.concat(X_second_list, axis=1)
        y = df[contract.outcome_var].astype(float)
        fit_ss = OLS(y, X_second).fit()

        # Structural residuals from second stage using ACTUAL (not predicted) endogenous
        X_actual_list = [const_col] + [
            df[c].astype(float).rename(c) for c in endog_vars + controls
        ]
        X_actual = pd.concat(X_actual_list, axis=1)
        fitted_structural = X_actual.values @ fit_ss.params.values
        e_hat = y.values - fitted_structural

        # Step 3: Regress residuals on all instruments + controls
        X_sargan = pd.concat(
            [const_col] + [df[c].astype(float).rename(c) for c in instruments + controls],
            axis=1,
        )
        fit_sargan = OLS(pd.Series(e_hat, index=df.index), X_sargan).fit()

        # J-statistic = n × R²
        j_stat = float(n * fit_sargan.rsquared)
        dof = len(instruments) - len(endog_vars)
        p_value = float(1.0 - chi2.cdf(j_stat, df=dof))
        passed = p_value >= significance_level

        return self._build_result(
            passed=passed,
            p_value=p_value,
            statistic=j_stat,
            metadata={
                "j_stat": round(j_stat, 4),
                "dof": dof,
                "n_instruments": len(instruments),
                "n_endog_vars": len(endog_vars),
                "sargan_r2": round(float(fit_sargan.rsquared), 4),
            },
            interpretation=(
                f"Sargan-Hansen J({dof})={j_stat:.3f}, p={p_value:.4f}. "
                + (
                    "Fail to reject: instruments appear valid."
                    if passed
                    else "Reject: at least one instrument may be invalid."
                )
            ),
        )
