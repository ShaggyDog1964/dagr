# src/econguard/bridge/__init__.py
"""Optional R package bridges for EconGuard. Requires econguard[r-bridge]."""
from __future__ import annotations

from econguard.bridge.r_bridge import (
    _check_r_available,
    _check_rpy2_importable,
    _ensure_r_package,
)

__all__ = ["_check_r_available", "_check_rpy2_importable", "_ensure_r_package"]
