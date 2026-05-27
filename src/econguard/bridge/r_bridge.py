# src/econguard/bridge/r_bridge.py
"""
Optional bridge to R packages via rpy2.

Requires: pip install "econguard[r-bridge]" and a working R installation.

All functions import rpy2 lazily (inside the function body). Importing this
module never fails even if rpy2 is not installed.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from econguard.exceptions import BridgeError


def _check_r_available() -> bool:
    """Return True if rpy2 is importable AND R is running."""
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]
        ro.r("1 + 1")
        return True
    except Exception:
        return False


def _check_rpy2_importable() -> bool:
    """Return True if rpy2 is installed (R may or may not be running)."""
    try:
        import rpy2  # type: ignore[import-untyped]  # noqa: F401
        return True
    except ImportError:
        return False


def _ensure_r_package(package_name: str) -> None:
    """
    Ensure an R package is installed. Auto-installs from CRAN if missing.

    Raises:
        BridgeError: If rpy2 is unavailable or R is not running.
    """
    if not _check_r_available():
        raise BridgeError(
            "R is not available. Install rpy2 and R, then ensure R is on PATH.\n"
            "  pip install 'econguard[r-bridge]'\n"
            "  # Also install R: https://www.r-project.org/"
        )
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]
        from rpy2.robjects.packages import importr  # type: ignore[import-untyped]

        utils = importr("utils")
        installed = list(ro.r('rownames(installed.packages())'))
        if package_name not in installed:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                utils.install_packages(
                    package_name,
                    repos="https://cloud.r-project.org",
                )
    except BridgeError:
        raise
    except Exception as exc:
        raise BridgeError(
            f"Failed to install R package '{package_name}': {exc}"
        ) from exc


def _py_to_r_vector(arr: np.ndarray) -> Any:
    """Convert a 1-D numpy array to an R numeric vector."""
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]
        return ro.FloatVector(arr.tolist())
    except ImportError as exc:
        raise BridgeError("rpy2 is not installed.") from exc


def _py_to_r_matrix(mat: np.ndarray) -> Any:
    """Convert a 2-D numpy array to an R matrix (column-major order)."""
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]
        r_matrix = ro.r["matrix"](
            ro.FloatVector(mat.flatten(order="F").tolist()),
            nrow=mat.shape[0],
            ncol=mat.shape[1],
        )
        return r_matrix
    except ImportError as exc:
        raise BridgeError("rpy2 is not installed.") from exc


def _r_to_py_vector(r_vec: Any) -> np.ndarray:
    """Convert an R numeric vector to a 1-D numpy array."""
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]  # noqa: F401
        return np.array(list(r_vec), dtype=float)
    except ImportError as exc:
        raise BridgeError("rpy2 is not installed.") from exc


def _r_to_py_matrix(r_mat: Any) -> np.ndarray:
    """Convert an R matrix to a 2-D numpy array."""
    try:
        import rpy2.robjects as ro  # type: ignore[import-untyped]  # noqa: F401
        return np.array(r_mat).reshape(int(r_mat.nrow[0]), int(r_mat.ncol[0]))
    except ImportError as exc:
        raise BridgeError("rpy2 is not installed.") from exc
