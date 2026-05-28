"""
DAGger CLI entry point.
Re-exports the econguard CLI as the `dagr` command.
"""
from __future__ import annotations

from econguard.cli import app

__all__ = ["app"]
