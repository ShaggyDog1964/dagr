# tests/test_performance.py
"""
Performance tests: verify preflight completes within time bounds on
realistic panel sizes. These tests guard against scalability regressions.

Marked @pytest.mark.slow — excluded from the default suite.
Run explicitly: pytest -m slow
"""
from __future__ import annotations

import time

import polars as pl
import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.types import Assumption, Estimand


@pytest.mark.slow
class TestPerformance:
    def test_did_preflight_large_panel_under_10s(
        self, did_large_panel: pl.DataFrame
    ) -> None:
        """
        DiD preflight on N=2000, T=20 (40,000 obs) must complete in ≤ 10 seconds.
        If this fails, the TWFE implementation needs pyfixest acceleration.
        """
        contract = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="y",
            treatment_var="treated",
            time_var="year",
            unit_var="unit",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-5, -4, -3, -2, -1),
            post_periods=(0, 1, 2, 3, 4),
        )
        start = time.perf_counter()
        preflight = contract.validate(did_large_panel, verbose=False)
        elapsed = time.perf_counter() - start

        assert elapsed < 10.0, (
            f"Preflight took {elapsed:.2f}s on N=2000,T=20 panel. "
            "Threshold is 10s. Consider using pyfixest for TWFE instead of statsmodels OLS."
        )
        assert preflight.verdict is not None
        print(f"\nPreflight completed in {elapsed:.2f}s on 40,000 obs")

    def test_did_large_panel_shape(self, did_large_panel: pl.DataFrame) -> None:
        """Verify the large panel fixture has correct dimensions."""
        assert len(did_large_panel) == 2000 * 20
        assert did_large_panel["unit"].n_unique() == 2000
        assert did_large_panel["year"].n_unique() == 20
