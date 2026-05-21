# src/econguard/sensitivity/config.py
"""SensitivityConfig — attaches sensitivity analysis settings to a contract."""
from __future__ import annotations

from pydantic import BaseModel

from econguard.sensitivity.oster import OsterConfig
from econguard.sensitivity.rambachan_roth import RRConfig
from econguard.sensitivity.spec_curve import SpecificationUniverse


class SensitivityConfig(BaseModel):
    """
    Sensitivity analysis configuration for a DiffInDiffContract.

    Attach to a contract via ``sensitivity_config=SensitivityConfig(...)``.
    """

    model_config = {"frozen": True, "arbitrary_types_allowed": True}

    rr_config: RRConfig | None = None
    """Rambachan-Roth honest parallel trends configuration."""

    oster_config: OsterConfig | None = None
    """Oster coefficient-stability configuration."""

    spec_universe: SpecificationUniverse | None = None
    """Pre-declared specification universe for specification curve analysis."""
