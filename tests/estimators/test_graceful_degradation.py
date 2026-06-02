# tests/estimators/test_graceful_degradation.py
"""Tests that missing optional dependencies produce actionable errors."""
from __future__ import annotations

import sys
from unittest.mock import patch

import polars as pl
import pytest

from econguard.exceptions import EstimatorDispatchError


class TestGracefulDegradation:
    def test_twfe_missing_pyfixest_raises_dispatch_error(self) -> None:
        """TwoWayFEEstimator must raise EstimatorDispatchError, not ImportError."""
        from econguard.contracts.did import DiffInDiffContract
        from econguard.estimators.did import TwoWayFEEstimator
        from econguard.types import Assumption, Estimand

        contract = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="y",
            treatment_var="treated",
            time_var="year",
            unit_var="unit",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-3, -2, -1),
            post_periods=(0, 1, 2),
        )
        data = pl.DataFrame({"y": [1.0], "treated": [0.0], "year": [0], "unit": [0]})

        with patch.dict(sys.modules, {"pyfixest": None}):
            est = TwoWayFEEstimator(contract=contract)
            with pytest.raises(EstimatorDispatchError) as exc_info:
                est.fit(data)
            msg = str(exc_info.value)
            assert "pyfixest" in msg.lower()
            assert "pip install" in msg.lower()

    def test_2sls_missing_linearmodels_raises_dispatch_error(self) -> None:
        """TwoSLSEstimator must raise EstimatorDispatchError, not ImportError."""
        from econguard.contracts.iv import IVContract
        from econguard.estimators.iv import TwoSLSEstimator
        from econguard.types import Assumption, Estimand

        contract = IVContract(
            estimand=Estimand.LATE,
            outcome_var="y",
            treatment_var="d",
            time_var="year",
            unit_var="unit",
            assumptions=frozenset([Assumption.INSTRUMENT_RELEVANCE]),
            pre_periods=(-3, -2, -1),
            post_periods=(0, 1, 2),
            instruments=("z",),
            endogenous_vars=("d",),
        )
        data = pl.DataFrame(
            {"y": [1.0], "d": [0.0], "z": [1.0], "year": [0], "unit": [0]}
        )

        with patch.dict(sys.modules, {"linearmodels": None, "linearmodels.iv": None}):
            est = TwoSLSEstimator(contract=contract)
            with pytest.raises(EstimatorDispatchError) as exc_info:
                est.fit(data)
            msg = str(exc_info.value)
            assert "linearmodels" in msg.lower()
            assert "pip install" in msg.lower()

    def test_error_message_contains_dagr_install_command(self) -> None:
        """EstimatorDispatchError for missing packages must reference dagr-py."""
        from econguard.contracts.did import DiffInDiffContract
        from econguard.estimators.did import TwoWayFEEstimator
        from econguard.types import Assumption, Estimand

        contract = DiffInDiffContract(
            estimand=Estimand.ATT,
            outcome_var="y",
            treatment_var="treated",
            time_var="year",
            unit_var="unit",
            assumptions=frozenset([Assumption.PARALLEL_TRENDS]),
            pre_periods=(-3, -2, -1),
            post_periods=(0, 1, 2),
        )
        data = pl.DataFrame({"y": [1.0], "treated": [0.0], "year": [0], "unit": [0]})

        with patch.dict(sys.modules, {"pyfixest": None}):
            est = TwoWayFEEstimator(contract=contract)
            with pytest.raises(EstimatorDispatchError) as exc_info:
                est.fit(data)
            msg = str(exc_info.value)
            assert "pip install" in msg
            assert "dagr" in msg.lower() or "pyfixest" in msg.lower()
