# src/econguard/sensitivity/rambachan_roth.py
"""
Rambachan & Roth (2023) honest parallel trends sensitivity analysis.

Tests the robustness of DiD estimates to violations of the parallel trends
assumption. The analysis relaxes the assumption by allowing pre-treatment
trends to differ by at most M̄ times the maximum observed pre-period deviation.

Identified set (Assumption: parallel trends holds up to M̄-extrapolation):
    ATT_set = [ATT − M̄ × Δ_pre, ATT + M̄ × Δ_pre]

Robust confidence interval (alpha level):
    CI = [ATT − M̄ × Δ_pre − z_{α/2} × SE,  ATT + M̄ × Δ_pre + z_{α/2} × SE]

where Δ_pre = max absolute pre-period event-study coefficient (excluding base).

Breakdown point (breakdown_m_bar):
    - None   → all tested M̄ values produce CIs that exclude zero (fully robust)
    - 0.0    → even M̄=0 fails to exclude zero (identification fails at baseline)
    - float  → largest M̄ in the grid where CI excludes zero

Reference: Rambachan & Roth (2023), "A More Credible Approach to Parallel
           Trends." The Review of Economic Studies 90(5): 2555-2591.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from scipy.stats import norm

from econguard.types import Verdict

if TYPE_CHECKING:
    from econguard.estimators.results import EconGuardResults


@dataclass(frozen=True)
class RRConfig:
    """Configuration for Rambachan-Roth sensitivity analysis."""

    m_bar_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
    """M̄ values to evaluate. Each represents a multiple of the pre-period deviation."""

    alpha: float = 0.05
    """Significance level for robust confidence intervals."""

    violation_type: str = "relative_magnitudes"
    """Violation type: 'relative_magnitudes' or 'smoothness'."""


@dataclass(frozen=True)
class RRBandResult:
    """Sensitivity result for a single M̄ value."""

    m_bar: float
    excludes_zero: bool
    # Python-native computation fields (may be 0.0 for bridge-produced bands)
    att_lower: float = 0.0
    att_upper: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    # Bridge-produced fields (tuple bounds from LP)
    identified_set: tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    robust_ci: tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))


@dataclass(frozen=True)
class RambachanRothReport:
    """Full Rambachan-Roth sensitivity report."""

    bands: list[RRBandResult]
    breakdown_m_bar: float | None
    pre_period_max_abs: float
    alpha: float
    interpretation: str
    verdict: Verdict = field(default=Verdict.VALID)
    # Phase 8 additions
    att: float = 0.0
    att_se: float = 0.0
    method: str = "python_native"  # "python_native" or "honestdid_r_bridge"


class RambachanRothSensitivity:
    """
    Rambachan-Roth (2023) sensitivity analysis engine.

    Usage
    -----
    >>> config = RRConfig(m_bar_grid=(0.0, 0.5, 1.0, 1.5, 2.0))
    >>> engine = RambachanRothSensitivity(config)
    >>> report = engine.compute(results, pre_period_max_abs=0.3)
    """

    def __init__(self, config: RRConfig | None = None) -> None:
        self.config = config or RRConfig()

    @staticmethod
    def _compute_band(
        *,
        att: float,
        std_err: float,
        m_bar: float,
        delta_pre: float,
        z_crit: float,
    ) -> RRBandResult:
        half_width = m_bar * delta_pre
        att_lower = att - half_width
        att_upper = att + half_width
        ci_lower = att_lower - z_crit * std_err
        ci_upper = att_upper + z_crit * std_err
        excludes_zero = ci_upper < 0.0 or ci_lower > 0.0
        return RRBandResult(
            m_bar=m_bar,
            att_lower=att_lower,
            att_upper=att_upper,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            excludes_zero=excludes_zero,
        )

    @staticmethod
    def _compute_breakdown(bands: list[RRBandResult]) -> float | None:
        """
        Compute breakdown_m_bar.

        Returns
        -------
        None  if ALL bands exclude zero (fully robust)
        0.0   if NO bands exclude zero (identification fails at baseline)
        float the largest M̄ where excludes_zero is True
        """
        robust = [b for b in bands if b.excludes_zero]
        if len(robust) == len(bands):
            return None
        if len(robust) == 0:
            return 0.0
        return max(b.m_bar for b in robust)

    def compute(
        self,
        results: EconGuardResults,
        *,
        pre_period_max_abs: float | None = None,
        use_r_bridge: bool = False,
        betahat: list[float] | None = None,
        sigma: list[list[float]] | None = None,
        num_pre_periods: int | None = None,
        num_post_periods: int | None = None,
    ) -> RambachanRothReport:
        """
        Run Rambachan-Roth sensitivity analysis.

        Parameters
        ----------
        results
            EconGuardResults with ATT point estimate and standard error.
        pre_period_max_abs
            Maximum absolute pre-period event-study coefficient (Δ_pre).
            If None, falls back to results.raw_metadata["pre_period_max_abs"].
        use_r_bridge
            If True, delegate to the HonestDiD R package for LP-based bounds.
            Requires R + rpy2 (pip install 'econguard[r-bridge]').
        betahat
            Event-study coefficients (required when use_r_bridge=True).
        sigma
            Covariance matrix of betahat (required when use_r_bridge=True).
        num_pre_periods
            Number of pre-treatment periods (required when use_r_bridge=True).
        num_post_periods
            Number of post-treatment periods (required when use_r_bridge=True).
        """
        if pre_period_max_abs is None:
            pre_period_max_abs = float(
                results.raw_metadata["pre_period_max_abs"]
            )

        att = results.point_estimate.value
        std_err = results.point_estimate.std_err

        # ── R bridge path (LP-based HonestDiD bounds) ────────────────────────
        if use_r_bridge:
            import numpy as np

            from econguard.bridge.honest_did import compute_lp_bounds_relative_magnitudes

            if (
                betahat is None
                or sigma is None
                or num_pre_periods is None
                or num_post_periods is None
            ):
                raise ValueError(
                    "use_r_bridge=True requires betahat, sigma, "
                    "num_pre_periods, and num_post_periods."
                )

            bands: list[RRBandResult] = compute_lp_bounds_relative_magnitudes(
                betahat=np.array(betahat),
                sigma=np.array(sigma),
                num_pre_periods=num_pre_periods,
                num_post_periods=num_post_periods,
                m_bar_grid=list(self.config.m_bar_grid),
                alpha=self.config.alpha,
            )
            breakdown = self._compute_breakdown(bands)
            bd_str = self._breakdown_str(breakdown)
            interpretation = (
                f"RR sensitivity (HonestDiD R bridge): ATT={att:.4f} (SE={std_err:.4f}), "
                f"Δ_pre={pre_period_max_abs:.4f}. "
                f"Estimate excludes zero up to {bd_str}."
            )
            return RambachanRothReport(
                bands=bands,
                breakdown_m_bar=breakdown,
                pre_period_max_abs=pre_period_max_abs,
                alpha=self.config.alpha,
                interpretation=interpretation,
                verdict=self._breakdown_verdict(breakdown),
                att=att,
                att_se=std_err,
                method="honestdid_r_bridge",
            )

        # ── Python-native path ────────────────────────────────────────────────
        z_crit = float(norm.ppf(1.0 - self.config.alpha / 2.0))

        bands = [
            self._compute_band(
                att=att,
                std_err=std_err,
                m_bar=m_bar,
                delta_pre=pre_period_max_abs,
                z_crit=z_crit,
            )
            for m_bar in self.config.m_bar_grid
        ]

        breakdown = self._compute_breakdown(bands)
        bd_str = self._breakdown_str(breakdown)
        interpretation = (
            f"RR sensitivity: ATT={att:.4f} (SE={std_err:.4f}), "
            f"Δ_pre={pre_period_max_abs:.4f}. "
            f"Estimate excludes zero up to {bd_str}."
        )

        return RambachanRothReport(
            bands=bands,
            breakdown_m_bar=breakdown,
            pre_period_max_abs=pre_period_max_abs,
            alpha=self.config.alpha,
            interpretation=interpretation,
            verdict=self._breakdown_verdict(breakdown),
            att=att,
            att_se=std_err,
            method="python_native",
        )

    @staticmethod
    def _breakdown_str(breakdown: float | None) -> str:
        if breakdown is None:
            return "all tested M̄ values"
        if breakdown == 0.0:
            return "no M̄ value (estimate not identified even at M̄=0)"
        return f"M̄={breakdown}"

    @staticmethod
    def _breakdown_verdict(breakdown: float | None) -> Verdict:
        if breakdown is None:
            return Verdict.VALID
        if breakdown == 0.0:
            return Verdict.INVALID
        return Verdict.VALID_CONDITIONAL
