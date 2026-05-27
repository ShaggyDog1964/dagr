# tests/bridge/test_r_bridge.py
"""Tests for the rpy2 R bridge utilities.

Tests that require a live R + rpy2 installation are marked @pytest.mark.r_bridge
and are skipped unless R is actually available (r_available fixture).
"""
from __future__ import annotations

import pytest

from econguard.bridge.r_bridge import (
    _check_r_available,
    _check_rpy2_importable,
    _ensure_r_package,
)
from econguard.exceptions import BridgeError


class TestCheckRAvailable:
    def test_returns_bool(self) -> None:
        result = _check_r_available()
        assert isinstance(result, bool)

    def test_false_when_rpy2_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Simulate rpy2 import failure — should return False, not raise."""
        import builtins
        real_import = builtins.__import__

        def fake_import(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
            if name.startswith("rpy2"):
                raise ImportError("simulated rpy2 missing")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert _check_r_available() is False


class TestCheckRpy2Importable:
    def test_returns_bool(self) -> None:
        result = _check_rpy2_importable()
        assert isinstance(result, bool)

    def test_false_when_rpy2_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins
        real_import = builtins.__import__

        def fake_import(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
            if name == "rpy2":
                raise ImportError("simulated")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert _check_rpy2_importable() is False


class TestEnsureRPackage:
    def test_raises_bridge_error_when_r_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_ensure_r_package should raise BridgeError when R is not available."""
        monkeypatch.setattr(
            "econguard.bridge.r_bridge._check_r_available",
            lambda: False,
        )
        with pytest.raises(BridgeError, match="R is not available"):
            _ensure_r_package("HonestDiD")


class TestVectorMatrixConversions:
    @pytest.mark.r_bridge
    def test_py_to_r_vector_roundtrip(self, r_available: bool) -> None:
        if not r_available:
            pytest.skip("R not available")
        import numpy as np

        from econguard.bridge.r_bridge import _py_to_r_vector, _r_to_py_vector

        arr = np.array([1.0, 2.0, 3.0])
        r_vec = _py_to_r_vector(arr)
        back = _r_to_py_vector(r_vec)
        np.testing.assert_allclose(back, arr)

    @pytest.mark.r_bridge
    def test_py_to_r_matrix_roundtrip(self, r_available: bool) -> None:
        if not r_available:
            pytest.skip("R not available")
        import numpy as np

        from econguard.bridge.r_bridge import _py_to_r_matrix, _r_to_py_matrix

        mat = np.eye(3) * 2.0
        r_mat = _py_to_r_matrix(mat)
        back = _r_to_py_matrix(r_mat)
        np.testing.assert_allclose(back, mat)


class TestHonestDidBridgeRaises:
    def test_relative_magnitudes_raises_without_r(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """compute_lp_bounds_relative_magnitudes should raise BridgeError when R absent."""
        import numpy as np

        from econguard.bridge.honest_did import compute_lp_bounds_relative_magnitudes

        monkeypatch.setattr(
            "econguard.bridge.honest_did._check_r_available",
            lambda: False,
        )
        with pytest.raises(BridgeError):
            compute_lp_bounds_relative_magnitudes(
                betahat=np.zeros(5),
                sigma=np.eye(5),
                num_pre_periods=3,
                num_post_periods=2,
                m_bar_grid=[0.0, 0.5, 1.0],
            )

    def test_smoothness_raises_without_r(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import numpy as np

        from econguard.bridge.honest_did import compute_lp_bounds_smoothness

        monkeypatch.setattr(
            "econguard.bridge.honest_did._check_r_available",
            lambda: False,
        )
        with pytest.raises(BridgeError):
            compute_lp_bounds_smoothness(
                betahat=np.zeros(5),
                sigma=np.eye(5),
                num_pre_periods=3,
                num_post_periods=2,
                m_grid=[0.0, 0.5, 1.0],
            )
