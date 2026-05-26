# src/econguard/server/api.py
"""
EconGuard FastAPI REST adapter.

Endpoints
---------
GET  /health           — liveness probe
POST /validate         — validate a contract against inline data
POST /sensitivity      — run Oster or RR sensitivity
POST /report           — generate an IdentificationReport from a ledger path

Run
---
    uvicorn econguard.server.api:app --reload
    # or via CLI:
    econguard serve --port 8080
"""
from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Request / response models ──────────────────────────────────────────────────


class ValidateRequest(BaseModel):
    """Request body for POST /validate."""

    contract_json: str = Field(description="Serialised contract (model_dump_json output).")
    data_json: str = Field(
        description="Dataset as JSON array of row objects, e.g. [{...}, ...]."
    )
    contract_type: str = Field(description="Contract type: 'did' or 'iv'.")


class SensitivityRequest(BaseModel):
    """Request body for POST /sensitivity."""

    method: str = Field(description="'oster' or 'rambachan_roth'.")
    estimate: float = Field(description="Point estimate.")
    std_err: float = Field(description="Standard error.")
    # Oster fields
    beta_short: float | None = Field(default=None)
    r2_short: float | None = Field(default=None)
    r2_long: float | None = Field(default=None)
    r2_max_override: float | None = Field(default=None)
    # RR fields
    pre_period_max_abs: float | None = Field(default=None)
    m_bar_grid: list[float] | None = Field(default=None)


class ReportRequest(BaseModel):
    """Request body for POST /report."""

    ledger_path: str = Field(description="Path to ledger JSON file on server filesystem.")
    format: str = Field(default="markdown", description="'markdown' or 'json'.")


# ── Lifespan ───────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown logic for the EconGuard REST server."""
    yield


# ── App factory ────────────────────────────────────────────────────────────────


def create_app(*, ledger_dir: str = "./artifacts") -> FastAPI:
    """
    Create and return a configured EconGuard FastAPI application.

    Parameters
    ----------
    ledger_dir:
        Directory for audit ledger files.  Stored in ``app.state`` for
        access by future endpoints.

    Returns
    -------
    FastAPI
        Fully-configured application with all routes registered.
    """
    application = FastAPI(
        title="EconGuard API",
        version="0.1.0",
        description="Causal identification contracts for production econometrics.",
        lifespan=lifespan,
    )
    application.state.ledger_dir = ledger_dir

    @application.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "service": "econguard"}

    @application.post("/validate")
    async def validate_contract(req: ValidateRequest) -> dict[str, Any]:
        """Validate a contract (JSON) against an inline dataset (JSON rows)."""
        import polars as pl

        from econguard.contracts.base import IdentificationContract
        from econguard.contracts.did import DiffInDiffContract
        from econguard.contracts.iv import IVContract

        ct = req.contract_type.lower()
        raw: dict[str, Any] = json.loads(req.contract_json)

        contract: IdentificationContract
        if ct == "did":
            contract = DiffInDiffContract.model_validate(raw)
        elif ct == "iv":
            contract = IVContract.model_validate(raw)
        else:
            raise HTTPException(status_code=422, detail=f"Unknown contract_type: {ct!r}")

        rows: list[dict[str, Any]] = json.loads(req.data_json)
        data = pl.from_dicts(rows)
        suite = contract.validate(data, verbose=False)
        result: dict[str, Any] = json.loads(suite.model_dump_json())
        return result

    @application.post("/sensitivity")
    async def run_sensitivity(req: SensitivityRequest) -> dict[str, Any]:
        """Run Oster δ or Rambachan-Roth sensitivity analysis."""
        import dataclasses

        from econguard.estimators.results import EconGuardResults, PointEstimate
        from econguard.sensitivity.oster import OsterConfig, OsterDelta
        from econguard.sensitivity.rambachan_roth import RambachanRothSensitivity, RRConfig
        from econguard.types import Estimand, IdentificationStrategy

        pe = PointEstimate(
            value=req.estimate,
            std_err=req.std_err,
            ci_lower=req.estimate - 1.96 * req.std_err,
            ci_upper=req.estimate + 1.96 * req.std_err,
            p_value=0.05,
            n_obs=0,
        )
        results = EconGuardResults(
            point_estimate=pe,
            estimand=Estimand.ATT,
            strategy=IdentificationStrategy.DIFF_IN_DIFF,
            estimator="api_caller",
        )

        method = req.method.lower()
        if method == "oster":
            if req.beta_short is None or req.r2_short is None or req.r2_long is None:
                raise HTTPException(
                    status_code=422,
                    detail="Oster sensitivity requires beta_short, r2_short, r2_long.",
                )
            oster_cfg = OsterConfig(r2_max_override=req.r2_max_override)
            oster_engine = OsterDelta(oster_cfg)
            oster_report = oster_engine.compute(
                results,
                beta_short=req.beta_short,
                r2_short=req.r2_short,
                r2_long=req.r2_long,
            )
            oster_dict: dict[str, Any] = dataclasses.asdict(oster_report)
            return oster_dict

        if method == "rambachan_roth":
            grid = req.m_bar_grid or [0.0, 0.5, 1.0, 1.5, 2.0]
            rr_cfg = RRConfig(m_bar_grid=tuple(grid))
            rr_engine = RambachanRothSensitivity(rr_cfg)
            rr_report = rr_engine.compute(results, pre_period_max_abs=req.pre_period_max_abs)
            rr_dict: dict[str, Any] = dataclasses.asdict(rr_report)
            return rr_dict

        raise HTTPException(
            status_code=422, detail=f"Unknown sensitivity method: {req.method!r}"
        )

    @application.post("/report")
    async def generate_report(req: ReportRequest) -> dict[str, Any]:
        """Generate an IdentificationReport from a ledger file on the server filesystem."""
        from econguard.ledger.report import IdentificationReport

        path = Path(req.ledger_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Ledger not found: {path}")

        report = IdentificationReport.from_ledger(path)
        fmt = req.format.lower()

        if fmt == "markdown":
            return {"markdown": report.to_markdown()}
        if fmt == "json":
            report_dict: dict[str, Any] = json.loads(report.model_dump_json())
            return report_dict

        raise HTTPException(status_code=422, detail=f"Unknown format: {req.format!r}")

    return application


# ── Module-level default instance (for uvicorn direct use) ─────────────────────

app: FastAPI = create_app()
