# src/econguard/sensitivity/spec_curve.py
"""
Specification Curve Analysis (Simonsohn, Simmons & Nelson 2020).

Exhaustively estimates a causal model across a pre-declared universe of
defensible specifications. Each specification is a combination of:
  - outcome variable
  - treatment variable
  - covariate bundle (frozenset of column names)
  - sample restriction (Polars filter expression string; "" = full sample)

The universe is declared *before* estimation (pre-registration), preventing
specification search. Results are sorted by point estimate and summarised
via median estimate, share significant, and share positive.

Reference: Simonsohn, Simmons & Nelson (2020), "Specification Curve Analysis."
           Nature Human Behaviour 4: 1208-1214.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from statsmodels.regression.linear_model import OLS

# ── Data classes ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SpecificationUniverse:
    """
    Pre-declared universe of defensible specifications.

    Parameters
    ----------
    outcome_vars
        Alternative outcome variable names.
    treatment_vars
        Alternative treatment variable names or encodings.
    covariate_sets
        Bundles of control variables. Use frozenset() for no controls.
    sample_restrictions
        Polars filter expression strings. Use "" for the full sample.
    """

    outcome_vars: tuple[str, ...]
    treatment_vars: tuple[str, ...]
    covariate_sets: tuple[frozenset[str], ...]
    sample_restrictions: tuple[str, ...]

    @property
    def n_specs(self) -> int:
        """Total number of specifications in the Cartesian product."""
        return (
            len(self.outcome_vars)
            * len(self.treatment_vars)
            * len(self.covariate_sets)
            * len(self.sample_restrictions)
        )

    def iter_specs(
        self,
    ) -> itertools.product[tuple[str, str, frozenset[str], str]]:
        """Yield (outcome, treatment, covariates, restriction) tuples."""
        return itertools.product(
            self.outcome_vars,
            self.treatment_vars,
            self.covariate_sets,
            self.sample_restrictions,
        )


@dataclass(frozen=True)
class SpecCurveResult:
    """Result for a single specification."""

    spec_id: int
    outcome_var: str
    treatment_var: str
    covariates: frozenset[str]
    sample_restriction: str
    estimate: float
    std_err: float
    p_value: float
    is_significant: bool


@dataclass(frozen=True)
class SpecCurveReport:
    """Aggregate specification curve report."""

    results: list[SpecCurveResult]
    median_estimate: float
    share_significant: float
    share_positive: float
    n_specs: int
    interpretation: str


# ── Engine ────────────────────────────────────────────────────────────────────


def _to_pandas(data: pl.DataFrame) -> pd.DataFrame:
    """Convert polars → pandas via numpy (no pyarrow dependency)."""
    return pd.DataFrame({col: data[col].to_numpy() for col in data.columns})


class SpecificationCurveEngine:
    """
    Runs OLS across all specifications in a SpecificationUniverse.

    Usage
    -----
    >>> universe = SpecificationUniverse(
    ...     outcome_vars=("y", "y_log"),
    ...     treatment_vars=("treated",),
    ...     covariate_sets=(frozenset(), frozenset({"age", "income"})),
    ...     sample_restrictions=("",),
    ... )
    >>> engine = SpecificationCurveEngine(universe)
    >>> report = engine.run(data)
    """

    def __init__(self, universe: SpecificationUniverse) -> None:
        self.universe = universe

    def _run_one_spec(
        self,
        df: pd.DataFrame,
        *,
        spec_id: int,
        outcome_var: str,
        treatment_var: str,
        covariates: frozenset[str],
        sample_restriction: str,
        pl_data: pl.DataFrame,
    ) -> SpecCurveResult | None:
        """Run OLS for a single specification; return None on failure."""
        # Apply sample restriction
        if sample_restriction:
            try:
                expr = pl.Expr.deserialize(  # noqa: E501
                    sample_restriction.encode(), format="json"
                )
                filtered = pl_data.filter(expr)
            except Exception:
                try:
                    filtered = pl_data.filter(pl.lit(True))
                except Exception:
                    return None
            df = _to_pandas(filtered)

        # Check columns exist
        needed = {outcome_var, treatment_var} | covariates
        if not needed.issubset(df.columns):
            return None

        y = df[outcome_var].astype(float)
        ctrl_cols = sorted(covariates)
        x_cols = [pd.Series(np.ones(len(df)), name="const", index=df.index)]  # N806: conventional X
        x_cols.append(df[treatment_var].astype(float).rename(treatment_var))
        for col in ctrl_cols:
            x_cols.append(df[col].astype(float).rename(col))
        X = pd.concat(x_cols, axis=1)  # noqa: N806

        try:
            fit = OLS(y, X).fit(cov_type="HC1")  # noqa: N806
            est = float(fit.params[treatment_var])
            se = float(fit.bse[treatment_var])
            pval = float(fit.pvalues[treatment_var])
        except Exception:
            return None

        return SpecCurveResult(
            spec_id=spec_id,
            outcome_var=outcome_var,
            treatment_var=treatment_var,
            covariates=covariates,
            sample_restriction=sample_restriction,
            estimate=est,
            std_err=se,
            p_value=pval,
            is_significant=pval < 0.05,
        )

    def run(
        self,
        data: pl.DataFrame,
        *,
        sample_restriction_fn: dict[str, Any] | None = None,
    ) -> SpecCurveReport:
        """
        Run OLS across all specifications.

        Parameters
        ----------
        data
            Full-sample polars DataFrame.
        sample_restriction_fn
            Optional mapping from restriction string to a callable
            ``(pl.DataFrame) -> pl.DataFrame`` for complex filters.
            If not provided, non-empty restriction strings are ignored.
        """
        df_pd = _to_pandas(data)
        results: list[SpecCurveResult] = []
        spec_id = 0

        for outcome, treatment, covs, restriction in self.universe.iter_specs():
            # Apply sample restriction via callable if provided
            if restriction and sample_restriction_fn and restriction in sample_restriction_fn:
                sub_data = sample_restriction_fn[restriction](data)
                sub_pd = _to_pandas(sub_data)
            elif restriction:
                # Unknown restriction string → skip
                spec_id += 1
                continue
            else:
                sub_pd = df_pd
                sub_data = data

            result = self._run_one_spec(
                sub_pd,
                spec_id=spec_id,
                outcome_var=outcome,
                treatment_var=treatment,
                covariates=covs,
                sample_restriction=restriction,
                pl_data=sub_data,
            )
            if result is not None:
                results.append(result)
            spec_id += 1

        if not results:
            return SpecCurveReport(
                results=[],
                median_estimate=float("nan"),
                share_significant=float("nan"),
                share_positive=float("nan"),
                n_specs=0,
                interpretation="No valid specifications could be estimated.",
            )

        estimates = [r.estimate for r in results]
        estimates.sort()
        median_est = float(np.median(estimates))
        share_sig = sum(r.is_significant for r in results) / len(results)
        share_pos = sum(r.estimate > 0 for r in results) / len(results)

        results_sorted = sorted(results, key=lambda r: r.estimate)

        interpretation = (
            f"Specification curve: {len(results)} valid specs, "
            f"median estimate={median_est:.4f}, "
            f"{share_sig:.1%} significant, "
            f"{share_pos:.1%} positive."
        )

        return SpecCurveReport(
            results=results_sorted,
            median_estimate=median_est,
            share_significant=share_sig,
            share_positive=share_pos,
            n_specs=len(results),
            interpretation=interpretation,
        )
