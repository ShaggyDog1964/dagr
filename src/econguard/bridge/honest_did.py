# src/econguard/bridge/honest_did.py
"""
HonestDiD R package bridge for Rambachan-Roth (2023) LP-based sensitivity.

Reference:
    Rambachan, Ashesh and Jonathan Roth. 2023. "A More Credible Approach to
    Parallel Trends." The Review of Economic Studies, 90(5), 2555-2591.

    R package: https://github.com/asheshrambachan/HonestDiD

This bridge replaces the simplified Python-native approximation in
RambachanRothSensitivity when use_r_bridge=True is passed to compute().

Requires:
    pip install "econguard[r-bridge]"   # rpy2
    R installation with HonestDiD:      install.packages("HonestDiD")
"""
from __future__ import annotations

import numpy as np

from econguard.bridge.r_bridge import (
    _check_r_available,
    _ensure_r_package,
    _py_to_r_matrix,
    _py_to_r_vector,
)
from econguard.exceptions import BridgeError
from econguard.sensitivity.rambachan_roth import RRBandResult


def compute_lp_bounds_relative_magnitudes(
    betahat: np.ndarray,
    sigma: np.ndarray,
    num_pre_periods: int,
    num_post_periods: int,
    m_bar_grid: list[float],
    alpha: float = 0.05,
) -> list[RRBandResult]:
    """
    Compute LP-based identified sets using HonestDiD R package (RelMag type).

    Args:
        betahat:          Event-study coefficients EXCLUDING the reference period.
                          Layout: [pre-period coefficients, post-period coefficients].
                          Length = num_pre_periods + num_post_periods.
        sigma:            Covariance matrix of betahat. Shape (len, len).
        num_pre_periods:  Number of pre-treatment periods (k < -1 in the event study,
                          since k=-1 is the omitted reference).
        num_post_periods: Number of post-treatment periods (k >= 0).
        m_bar_grid:       Grid of M̄ values to test.
        alpha:            Significance level for robust CIs.

    Returns:
        list[RRBandResult] — one per M̄ in m_bar_grid.

    Raises:
        BridgeError: If R, rpy2, or HonestDiD are unavailable.
    """
    if not _check_r_available():
        raise BridgeError(
            "R bridge unavailable. Cannot use HonestDiD LP bounds.\n"
            "Falling back to Python-native approximation is recommended.\n"
            "To use the bridge: pip install 'econguard[r-bridge]' and install R."
        )

    _ensure_r_package("HonestDiD")

    try:
        from rpy2.robjects.packages import importr  # type: ignore[import-untyped]

        honest_did = importr("HonestDiD")

        r_betahat = _py_to_r_vector(betahat)
        r_sigma = _py_to_r_matrix(sigma)
        r_mbarvec = _py_to_r_vector(np.array(m_bar_grid))

        result = honest_did.createSensitivityResults_relativeMagnitudes(
            betahat=r_betahat,
            sigma=r_sigma,
            numPrePeriods=int(num_pre_periods),
            numPostPeriods=int(num_post_periods),
            Mbarvec=r_mbarvec,
            alpha=float(alpha),
        )

        return _parse_honestdid_result(result, m_bar_grid)

    except BridgeError:
        raise
    except Exception as exc:
        raise BridgeError(
            f"HonestDiD computation failed: {type(exc).__name__}: {exc}"
        ) from exc


def compute_lp_bounds_smoothness(
    betahat: np.ndarray,
    sigma: np.ndarray,
    num_pre_periods: int,
    num_post_periods: int,
    m_grid: list[float],
    alpha: float = 0.05,
) -> list[RRBandResult]:
    """
    Compute LP-based identified sets using HonestDiD (Smoothness / bounded 2nd differences).

    Args:
        betahat, sigma: Same as compute_lp_bounds_relative_magnitudes.
        m_grid: Grid of M values (smoothness parameter, bounding |Delta^2 delta_t|).

    Returns:
        list[RRBandResult] — one per M in m_grid.
    """
    if not _check_r_available():
        raise BridgeError("R bridge unavailable for smoothness bounds.")

    _ensure_r_package("HonestDiD")

    try:
        from rpy2.robjects.packages import importr  # type: ignore[import-untyped]

        honest_did = importr("HonestDiD")

        r_betahat = _py_to_r_vector(betahat)
        r_sigma = _py_to_r_matrix(sigma)
        r_mvec = _py_to_r_vector(np.array(m_grid))

        result = honest_did.createSensitivityResults(
            betahat=r_betahat,
            sigma=r_sigma,
            numPrePeriods=int(num_pre_periods),
            numPostPeriods=int(num_post_periods),
            Mvec=r_mvec,
            alpha=float(alpha),
        )

        return _parse_honestdid_result(result, m_grid)

    except BridgeError:
        raise
    except Exception as exc:
        raise BridgeError(
            f"HonestDiD smoothness computation failed: {exc}"
        ) from exc


def _parse_honestdid_result(
    r_result: object,
    m_grid: list[float],
) -> list[RRBandResult]:
    """
    Parse the HonestDiD R data.frame result into a list of RRBandResult.

    The R result is a data.frame with columns: lb, ub (or lb_CI, ub_CI).
    Each row corresponds to one M̄ value in the grid.
    """
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]

        r_result_obj = ro.r["as.data.frame"](r_result)
        col_names = list(ro.r["colnames"](r_result_obj))

        lb_col = next(
            (c for c in col_names if "lb" in c.lower() or "lower" in c.lower()),
            col_names[0],
        )
        ub_col = next(
            (c for c in col_names if "ub" in c.lower() or "upper" in c.lower()),
            col_names[1] if len(col_names) > 1 else col_names[0],
        )

        lb_values = list(r_result_obj.rx2(lb_col))
        ub_values = list(r_result_obj.rx2(ub_col))

        bands: list[RRBandResult] = []
        for i, m_bar in enumerate(m_grid):
            if i >= len(lb_values):
                break
            lb = float(lb_values[i])
            ub = float(ub_values[i])
            excludes_zero = (ub < 0.0) or (lb > 0.0)
            bands.append(
                RRBandResult(
                    m_bar=m_bar,
                    excludes_zero=excludes_zero,
                    identified_set=(round(lb, 6), round(ub, 6)),
                    robust_ci=(round(lb, 6), round(ub, 6)),
                )
            )
        return bands

    except Exception as exc:
        raise BridgeError(f"Failed to parse HonestDiD output: {exc}") from exc
