# tests/conftest.py
"""Synthetic DGP fixtures for EconGuard Phase 2 validator tests.

All DGPs use fixed seeds for reproducibility regardless of test ordering.
The module-level RNG is seeded at 42; per-fixture RNGs use derived seeds.

Column conventions:
  DiD panels      : unit_id (int), year (int), treated (int 0/1), post (int 0/1), outcome (float)
  DiD P8 panels   : unit (int), year (int 0-indexed), treated (float), y (float), log_gdp (float)
  IV panels       : unit_id (int), outcome (float), treatment (float), instrument[N] (float),
                    control (float)
  IV P8 panels    : unit (int), y (float), d (float), z[N] (float), x (float)
  Staggered panel : unit (int), year (int 0-indexed), treated (float), treatment_date (float),
                    y (float), log_gdp (float)
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "r_bridge: mark test as requiring R, rpy2, and HonestDiD to be installed",
    )

RNG = np.random.default_rng(42)  # module-level, shared across all fixtures


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_panel_index(n_units: int, n_periods: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (unit_col, year_col) for a balanced panel (units=1..N, years=1..T)."""
    units = np.arange(1, n_units + 1)
    years = np.arange(1, n_periods + 1)
    unit_col = np.repeat(units, n_periods)
    year_col = np.tile(years, n_units)
    return unit_col, year_col


# ── DiD fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def did_clean_panel() -> pl.DataFrame:
    """
    Clean balanced panel satisfying all DiD assumptions.

    Design:
        N = 200 units  (units 1-100 treated, 101-200 control)
        T = 8 years    (years 1-8)
        treat_time = 5 (units treated from year 5 onwards)
        ATT = -0.50
        Errors ~ N(0, 0.3)

    Pre-treatment parallel trends hold exactly (no group-specific pre-trend).
    No anticipation effects.
    No attrition (balanced panel).
    """
    rng = np.random.default_rng(42)
    n_units, n_periods, treat_time = 200, 8, 5

    unit_col, year_col = _make_panel_index(n_units, n_periods)
    treated_col = (unit_col <= 100).astype(int)
    post_col = (year_col >= treat_time).astype(int)
    treat_post = treated_col * post_col

    unit_fe = rng.normal(0, 1.0, n_units)[unit_col - 1]
    time_fe = (0.2 * (year_col - 1)).astype(float)  # common linear time trend
    eps = rng.normal(0, 0.3, n_units * n_periods)

    outcome = unit_fe + time_fe + (-0.50) * treat_post + eps

    return pl.DataFrame(
        {
            "unit_id": unit_col,
            "year": year_col,
            "treated": treated_col,
            "post": post_col,
            "outcome": outcome,
        }
    )


@pytest.fixture
def did_panel_with_pretrend() -> pl.DataFrame:
    """
    Panel where the treated group trends 0.15 extra per pre-treatment period.

    Violates parallel trends — ParallelTrendsValidator should produce INVALID verdict.
    All other assumptions hold.
    """
    rng = np.random.default_rng(43)
    n_units, n_periods, treat_time = 200, 8, 5

    unit_col, year_col = _make_panel_index(n_units, n_periods)
    treated_col = (unit_col <= 100).astype(int)
    post_col = (year_col >= treat_time).astype(int)
    treat_post = treated_col * post_col

    unit_fe = rng.normal(0, 1.0, n_units)[unit_col - 1]
    time_fe = (0.2 * (year_col - 1)).astype(float)
    eps = rng.normal(0, 0.3, n_units * n_periods)

    # Group-specific pre-treatment trend (+0.15 per period for treated units)
    pre_trend = treated_col * (1 - post_col) * 0.15 * (year_col - 1).astype(float)

    outcome = unit_fe + time_fe + pre_trend + (-0.50) * treat_post + eps

    return pl.DataFrame(
        {
            "unit_id": unit_col,
            "year": year_col,
            "treated": treated_col,
            "post": post_col,
            "outcome": outcome,
        }
    )


@pytest.fixture
def did_panel_with_anticipation() -> pl.DataFrame:
    """
    Panel with anticipation effect: β_{−1} ≈ −0.30 at year=4 (k=−1 relative to treat_time=5).

    AnticipationValidator should flag this INVALID when anticipation_periods=0.
    """
    rng = np.random.default_rng(44)
    n_units, n_periods, treat_time = 200, 8, 5

    unit_col, year_col = _make_panel_index(n_units, n_periods)
    treated_col = (unit_col <= 100).astype(int)
    post_col = (year_col >= treat_time).astype(int)
    treat_post = treated_col * post_col

    unit_fe = rng.normal(0, 1.0, n_units)[unit_col - 1]
    time_fe = (0.2 * (year_col - 1)).astype(float)
    eps = rng.normal(0, 0.3, n_units * n_periods)

    # Anticipation: treated units show effect one period before treatment (year=4, k=-1)
    anticipation = treated_col * (year_col == (treat_time - 1)).astype(int) * (-0.30)

    outcome = unit_fe + time_fe + anticipation + (-0.50) * treat_post + eps

    return pl.DataFrame(
        {
            "unit_id": unit_col,
            "year": year_col,
            "treated": treated_col,
            "post": post_col,
            "outcome": outcome,
        }
    )


# ── IV fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def iv_panel_strong_first_stage() -> pl.DataFrame:
    """
    Cross-sectional IV panel with a strong first stage.

    Design:
        n = 500 observations
        Z  ~ Bernoulli(0.5)      — binary instrument (e.g., randomised offer)
        ε_D, ε_Y ~ bivariate normal with ρ=0.6 (endogeneity)
        D  = 0.75 * Z + ε_D     — strong first stage (γ=0.75)
        Y  = 0.75 * D + ε_Y     — LATE = 0.75
        X  ~ N(0,1)              — exogenous control (enters both stages)

    First-stage F >> 10 (Staiger-Stock threshold).
    Exclusion restriction holds: Z independent of ε_Y.
    """
    rng = np.random.default_rng(45)
    n = 500
    gamma, beta = 0.75, 0.75

    z = rng.binomial(1, 0.5, n).astype(float)
    x = rng.standard_normal(n)

    # Correlated errors (endogeneity)
    eps = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    eps_d, eps_y = eps[:, 0], eps[:, 1]

    treatment = gamma * z + 0.3 * x + eps_d
    outcome = beta * treatment + 0.5 * x + eps_y

    return pl.DataFrame(
        {
            "unit_id": np.arange(1, n + 1),
            "outcome": outcome,
            "treatment": treatment,
            "instrument": z,
            "control": x,
        }
    )


@pytest.fixture
def iv_panel_weak_instrument() -> pl.DataFrame:
    """
    Cross-sectional IV panel with a weak first stage (first-stage coefficient = 0.05).

    FirstStageValidator should produce INVALID verdict (F << 10).
    """
    rng = np.random.default_rng(46)
    n = 500
    gamma, beta = 0.05, 0.75  # weak first stage

    z = rng.standard_normal(n)
    x = rng.standard_normal(n)

    eps = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    eps_d, eps_y = eps[:, 0], eps[:, 1]

    treatment = gamma * z + 0.3 * x + eps_d  # z barely moves D
    outcome = beta * treatment + 0.5 * x + eps_y

    return pl.DataFrame(
        {
            "unit_id": np.arange(1, n + 1),
            "outcome": outcome,
            "treatment": treatment,
            "instrument": z,
            "control": x,
        }
    )


@pytest.fixture
def iv_panel_overidentified() -> pl.DataFrame:
    """
    Cross-sectional IV panel with 2 valid instruments and 1 endogenous variable.

    Design:
        Z1 ~ N(0,1), Z2 ~ N(0,1), both valid (exclusion holds)
        D  = 0.6*Z1 + 0.5*Z2 + ε_D  (strong first stage)
        Y  = 0.75*D + ε_Y

    Overidentified (2 instruments > 1 endogenous var).
    Both instruments are valid → Sargan-Hansen J-test should not reject.
    """
    rng = np.random.default_rng(47)
    n = 500
    beta = 0.75

    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    x = rng.standard_normal(n)

    eps = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    eps_d, eps_y = eps[:, 0], eps[:, 1]

    treatment = 0.6 * z1 + 0.5 * z2 + 0.3 * x + eps_d
    outcome = beta * treatment + 0.5 * x + eps_y

    return pl.DataFrame(
        {
            "unit_id": np.arange(1, n + 1),
            "outcome": outcome,
            "treatment": treatment,
            "instrument1": z1,
            "instrument2": z2,
            "control": x,
        }
    )


# ── Phase 8 fixtures (column names match Phase 8 contract conventions) ────────


@pytest.fixture
def did_clean_panel_p8() -> pl.DataFrame:
    """
    Clean balanced panel satisfying all DiD assumptions (Phase 8 column names).

    Design:
        N = 200 units  (units 0-99 treated, 100-199 control)
        T = 8 years    (years 0-7, 0-indexed)
        treat_time = 4 (units treated from year 4 onwards)
        ATT = -0.50
        Errors ~ N(0, 0.3)
        Columns: unit, year, treated, y, log_gdp

    treatment_period = 4, so raw_metadata["treatment_period"] == 4 in TWFE estimator.
    Pre-treatment parallel trends hold exactly (no group-specific pre-trend).
    """
    rng = np.random.default_rng(100)
    n_units, n_periods, treat_time = 200, 8, 4

    unit_col = np.repeat(np.arange(n_units), n_periods)
    year_col = np.tile(np.arange(n_periods), n_units)
    treated_col = (unit_col < 100).astype(float)
    post_col = (year_col >= treat_time).astype(float)
    treat_post = treated_col * post_col

    unit_fe = rng.normal(0, 1.0, n_units)[unit_col]
    time_fe = (0.2 * year_col).astype(float)
    eps = rng.normal(0, 0.3, n_units * n_periods)
    log_gdp = rng.normal(10, 1, n_units * n_periods)

    y = unit_fe + time_fe + (-0.50) * treat_post + eps

    return pl.DataFrame(
        {
            "unit": unit_col.astype(int),
            "year": year_col.astype(int),
            "treated": treat_post,
            "post": post_col,
            "y": y,
            "log_gdp": log_gdp,
        }
    )


@pytest.fixture
def iv_panel_p8() -> pl.DataFrame:
    """
    Cross-sectional IV panel with strong first stage (Phase 8 column names).

    Design:
        n = 500 observations
        z  ~ Bernoulli(0.5)  — binary instrument
        d  = 0.75*z + 0.3*x + eps_d  — strong first stage (LATE=0.75)
        y  = 0.75*d + 0.5*x + eps_y
        Columns: unit, y, d, z, x
    """
    rng = np.random.default_rng(55)
    n = 500
    gamma, beta = 0.75, 0.75

    z = rng.binomial(1, 0.5, n).astype(float)
    x = rng.standard_normal(n)
    eps = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    eps_d, eps_y = eps[:, 0], eps[:, 1]

    d = gamma * z + 0.3 * x + eps_d
    y = beta * d + 0.5 * x + eps_y

    return pl.DataFrame(
        {
            "unit": np.arange(1, n + 1).astype(int),
            "year": np.ones(n, dtype=int),
            "y": y,
            "d": d,
            "z": z,
            "x": x,
        }
    )


@pytest.fixture
def iv_panel_overidentified_p8() -> pl.DataFrame:
    """
    Cross-sectional IV panel with 2 instruments (Phase 8 column names).

    Design:
        z1, z2 both valid (exclusion holds)
        d  = 0.6*z1 + 0.5*z2 + 0.3*x + eps_d
        y  = 0.75*d + 0.5*x + eps_y
        Columns: unit, y, d, z1, z2, x
    """
    rng = np.random.default_rng(57)
    n = 500

    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    x = rng.standard_normal(n)
    eps = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    eps_d, eps_y = eps[:, 0], eps[:, 1]

    d = 0.6 * z1 + 0.5 * z2 + 0.3 * x + eps_d
    y = 0.75 * d + 0.5 * x + eps_y

    return pl.DataFrame(
        {
            "unit": np.arange(1, n + 1).astype(int),
            "year": np.ones(n, dtype=int),
            "y": y,
            "d": d,
            "z1": z1,
            "z2": z2,
            "x": x,
        }
    )


@pytest.fixture
def did_staggered_panel() -> pl.DataFrame:
    """
    Staggered DiD panel with 3 cohorts + never-treated units.

    Design:
      N=300 units (T=8 periods, years 0-7):
        - Units 0-99:    never-treated (control group)
        - Units 100-199: Cohort g=2  (first treated at year=2)
        - Units 200-299: Cohort g=5  (first treated at year=5)
      True cohort ATTs (post-treatment): g=2 → -0.40, g=5 → -0.60.
      Common parallel trends pre-treatment by construction.
      treatment_date: 0 for never-treated, 2 for cohort 2, 5 for cohort 5.

    Used by: CallawaySantAnnaEstimator tests, staggered DiD dispatch tests.
    """
    n_per_group = 100
    t = 8
    n_total = 3 * n_per_group

    unit_ids = np.repeat(np.arange(n_total), t)
    time_ids = np.tile(np.arange(t), n_total)

    # Treatment date for each unit (0 = never-treated)
    treatment_date = np.repeat(
        np.concatenate([
            np.zeros(n_per_group),       # never-treated
            np.full(n_per_group, 2.0),   # cohort g=2
            np.full(n_per_group, 5.0),   # cohort g=5
        ]),
        t,
    )

    # Treatment indicator: 1 if unit is treated AND time >= treatment_date
    treated = np.where(
        (treatment_date > 0) & (time_ids >= treatment_date),
        1.0,
        0.0,
    )

    unit_fe = np.repeat(RNG.normal(0, 1, n_total), t)
    time_fe = np.tile(np.linspace(-1, 1, t), n_total)
    noise = RNG.normal(0, 0.3, n_total * t)

    # Cohort-specific treatment effects
    att_g2 = -0.40
    att_g5 = -0.60
    att_effect = np.where(
        (treatment_date == 2) & (time_ids >= 2), att_g2,
        np.where(
            (treatment_date == 5) & (time_ids >= 5), att_g5,
            0.0,
        ),
    )

    y = 2.0 + unit_fe + time_fe + att_effect + noise

    return pl.DataFrame({
        "unit": unit_ids.astype(int),
        "year": time_ids.astype(int),
        "treated": treated,
        "treatment_date": treatment_date,
        "y": y,
        "log_gdp": RNG.normal(10, 1, n_total * t),
    })


@pytest.fixture(scope="session")
def r_available() -> bool:
    """Session-scoped fixture: True if R + rpy2 + HonestDiD are all available."""
    try:
        import rpy2.robjects as ro  # noqa: F401
        ro.r("1 + 1")
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def did_large_panel() -> pl.DataFrame:
    """
    Large panel DGP for performance testing.
    N=2000 units, T=20 periods, treatment at t=10.
    ~40,000 observations — realistic for county-year panels.
    Used by benchmark tests only (session scope for efficiency).
    """
    n, t = 2000, 20
    rng_large = np.random.default_rng(99)
    unit_ids = np.repeat(np.arange(n), t)
    time_ids = np.tile(np.arange(t), n)
    treated = (unit_ids >= 1000).astype(float)
    post = (time_ids >= 10).astype(float)
    unit_fe = np.repeat(rng_large.normal(0, 1, n), t)
    time_fe = np.tile(np.linspace(-1, 1, t), n)
    noise = rng_large.normal(0, 0.3, n * t)
    y = 2.0 + unit_fe + time_fe - 0.50 * treated * post + noise
    return pl.DataFrame({
        "unit": unit_ids.astype(int),
        "year": time_ids.astype(int),
        "treated": treated,
        "post": post,
        "y": y,
    })
