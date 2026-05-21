# src/econguard/sensitivity/oster.py
"""
Oster (2019) coefficient-stability sensitivity analysis.

Computes the selection-on-observables delta (δ) — the degree to which
selection on unobservables would need to be proportionally stronger than
selection on observables to fully explain the estimated treatment effect.

δ formula (Oster 2019, eq. 2):
    δ = (β_s - β_l) × (R²_max - R²_l)
        ──────────────────────────────────
        (β_l - β*) × (R²_l - R²_s)

where:
    β_s   = treatment coefficient from short (uncontrolled) regression
    β_l   = treatment coefficient from long (controlled) regression
    R²_s  = R² from short regression
    R²_l  = R² from long regression
    R²_max = maximum achievable R² (default: 1.3 × R²_l, capped at 1.0)
    β*    = treatment effect under full selection (default: 0.0)

Interpretation:
    δ > 1.0  → selection on unobservables would need to be *stronger* than on
               observables to nullify results. Estimate is robust.
    δ < 1.0  → estimate is not robust to proportional selection.

Reference: Oster (2019), "Unobservable Selection and Coefficient Stability:
           Theory and Evidence." JBES 37(2): 187-204.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from econguard.estimators.results import EconGuardResults


@dataclass(frozen=True)
class OsterConfig:
    """Configuration for Oster delta computation."""

    r2_max_multiplier: float = 1.3
    """R²_max = r2_max_multiplier × R²_l (capped at 1.0)."""

    r2_max_override: float | None = None
    """If set, use this value directly as R²_max instead of the multiplier."""

    beta_zero: float = 0.0
    """Hypothesized treatment effect under full selection (H0: no effect)."""


@dataclass(frozen=True)
class OsterReport:
    """Result of Oster delta computation."""

    delta: float
    beta_short: float
    beta_long: float
    r2_short: float
    r2_long: float
    r2_max: float
    beta_zero: float
    is_robust: bool
    interpretation: str


class OsterDelta:
    """
    Computes the Oster (2019) δ stability statistic.

    Usage
    -----
    >>> config = OsterConfig()
    >>> engine = OsterDelta(config)
    >>> report = engine.compute(results, beta_short=1.5, r2_short=0.10, r2_long=0.45)
    """

    def __init__(self, config: OsterConfig | None = None) -> None:
        self.config = config or OsterConfig()

    @staticmethod
    def _compute_delta(
        *,
        beta_s: float,
        beta_l: float,
        r2_s: float,
        r2_l: float,
        r2_max: float,
        beta_zero: float = 0.0,
    ) -> float:
        """
        Compute Oster δ.

        Raises
        ------
        ValueError
            If denominators are zero (collinear inputs).
        """
        denom_beta = beta_l - beta_zero
        denom_r2 = r2_l - r2_s
        if abs(denom_beta) < 1e-12:
            raise ValueError(
                f"beta_l ({beta_l}) equals beta_zero ({beta_zero}); δ is undefined."
            )
        if abs(denom_r2) < 1e-12:
            raise ValueError(
                f"r2_l ({r2_l}) equals r2_s ({r2_s}); controls explain no variance."
            )
        return (beta_s - beta_l) * (r2_max - r2_l) / (denom_beta * denom_r2)

    @staticmethod
    def _interpret(delta: float, *, beta_zero: float) -> str:
        sign = "robust" if delta >= 1.0 else "not robust"
        return (
            f"Oster δ={delta:.4f}. "
            f"Selection on unobservables must be {delta:.2f}× as strong as on observables "
            f"to reduce the effect to {beta_zero:.3g}. "
            f"Estimate is {sign} (threshold: δ ≥ 1.0)."
        )

    def compute(
        self,
        results: EconGuardResults,
        *,
        beta_short: float,
        r2_short: float,
        r2_long: float,
    ) -> OsterReport:
        """
        Compute Oster δ for the given estimation results.

        Parameters
        ----------
        results
            EconGuardResults containing the long-regression point estimate.
        beta_short
            Treatment coefficient from the uncontrolled (short) regression.
        r2_short
            R² from the short regression.
        r2_long
            R² from the long (controlled) regression.
        """
        beta_long = results.point_estimate.value
        cfg = self.config

        if cfg.r2_max_override is not None:
            r2_max = cfg.r2_max_override
        else:
            r2_max = min(cfg.r2_max_multiplier * r2_long, 1.0)

        delta = self._compute_delta(
            beta_s=beta_short,
            beta_l=beta_long,
            r2_s=r2_short,
            r2_l=r2_long,
            r2_max=r2_max,
            beta_zero=cfg.beta_zero,
        )

        interpretation = self._interpret(delta, beta_zero=cfg.beta_zero)

        return OsterReport(
            delta=delta,
            beta_short=beta_short,
            beta_long=beta_long,
            r2_short=r2_short,
            r2_long=r2_long,
            r2_max=r2_max,
            beta_zero=cfg.beta_zero,
            is_robust=delta >= 1.0,
            interpretation=interpretation,
        )
