# src/econguard/server/mcp_server.py
"""
EconGuard MCP server — exposes 4 tools via the Model Context Protocol.

Tools
-----
1. validate_contract   — validate a JSON contract string against a JSON dataset
2. run_sensitivity     — run Oster / RR sensitivity given estimate parameters
3. load_ledger         — read a ledger file and return its content
4. generate_report     — generate a Markdown identification report from a ledger

Run
---
    python -m econguard.server.mcp_server

Or import `server` and call `server.run(transport="stdio")`.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

server: Server = Server("econguard")

# ── Tool list ──────────────────────────────────────────────────────────────────


@server.list_tools()  # type: ignore[no-untyped-call,untyped-decorator]
async def list_tools() -> list[types.Tool]:
    """Return the four EconGuard MCP tools."""
    return [
        types.Tool(
            name="validate_contract",
            description=(
                "Validate an EconGuard identification contract (JSON) against a "
                "tabular dataset (JSON array of row objects). Returns a validation "
                "suite result with per-assumption verdicts."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "contract_json": {
                        "type": "string",
                        "description": "Serialised contract (model_dump_json output).",
                    },
                    "data_json": {
                        "type": "string",
                        "description": (
                            "Dataset as a JSON array of row objects, "
                            "e.g. [{\"y\": 1.2, \"treated\": 1, ...}, ...]"
                        ),
                    },
                    "contract_type": {
                        "type": "string",
                        "enum": ["did", "iv"],
                        "description": "Contract type: 'did' or 'iv'.",
                    },
                },
                "required": ["contract_json", "data_json", "contract_type"],
            },
        ),
        types.Tool(
            name="run_sensitivity",
            description=(
                "Run Oster δ or Rambachan-Roth sensitivity analysis given estimate "
                "parameters. Returns sensitivity report as JSON."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": ["oster", "rambachan_roth"],
                        "description": "Sensitivity method.",
                    },
                    "estimate": {
                        "type": "number",
                        "description": "Point estimate (β_long / ATT).",
                    },
                    "std_err": {
                        "type": "number",
                        "description": "Standard error of the estimate.",
                    },
                    # Oster-specific
                    "beta_short": {
                        "type": "number",
                        "description": "[Oster] β without controls.",
                    },
                    "r2_short": {
                        "type": "number",
                        "description": "[Oster] R² without controls.",
                    },
                    "r2_long": {
                        "type": "number",
                        "description": "[Oster] R² with controls.",
                    },
                    "r2_max_override": {
                        "type": "number",
                        "description": "[Oster] Maximum R² override (default: 1.3×R²_long).",
                    },
                    # RR-specific
                    "pre_period_max_abs": {
                        "type": "number",
                        "description": "[RR] Max absolute pre-period coefficient.",
                    },
                    "m_bar_grid": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "[RR] Grid of M̄ values (default: [0,0.5,1,1.5,2]).",
                    },
                },
                "required": ["method", "estimate", "std_err"],
            },
        ),
        types.Tool(
            name="load_ledger",
            description=(
                "Read an AuditLedger JSON file from disk and return its contents as "
                "a JSON string."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ledger_path": {
                        "type": "string",
                        "description": "Absolute or relative path to the ledger JSON file.",
                    },
                },
                "required": ["ledger_path"],
            },
        ),
        types.Tool(
            name="generate_report",
            description=(
                "Generate a Markdown or JSON IdentificationReport from an "
                "AuditLedger JSON file."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ledger_path": {
                        "type": "string",
                        "description": "Path to the ledger JSON file.",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "json"],
                        "description": "Output format (default: markdown).",
                        "default": "markdown",
                    },
                },
                "required": ["ledger_path"],
            },
        ),
    ]


# ── Tool call handler ──────────────────────────────────────────────────────────


@server.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(
    name: str, arguments: dict[str, Any]
) -> list[types.TextContent]:
    """Dispatch MCP tool calls to the appropriate handler."""
    try:
        if name == "validate_contract":
            return await _tool_validate_contract(arguments)
        if name == "run_sensitivity":
            return await _tool_run_sensitivity(arguments)
        if name == "load_ledger":
            return await _tool_load_ledger(arguments)
        if name == "generate_report":
            return await _tool_generate_report(arguments)
        return [types.TextContent(type="text", text=f"Unknown tool: {name}")]
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"error": str(exc), "traceback": tb}),
            )
        ]


# ── Individual tool implementations ───────────────────────────────────────────


async def _tool_validate_contract(
    args: dict[str, Any],
) -> list[types.TextContent]:
    import polars as pl

    from econguard.contracts.did import DiffInDiffContract
    from econguard.contracts.iv import IVContract

    contract_type = args["contract_type"].lower()
    raw = json.loads(args["contract_json"])

    from econguard.contracts.base import IdentificationContract

    contract: IdentificationContract
    if contract_type == "did":
        contract = DiffInDiffContract.model_validate(raw)
    elif contract_type == "iv":
        contract = IVContract.model_validate(raw)
    else:
        return [types.TextContent(type="text", text=f"Unknown contract_type: {contract_type}")]

    rows: list[dict[str, Any]] = json.loads(args["data_json"])
    data = pl.from_dicts(rows)

    suite = contract.validate(data, verbose=False)
    result_json = suite.model_dump_json(indent=2)
    return [types.TextContent(type="text", text=result_json)]


async def _tool_run_sensitivity(
    args: dict[str, Any],
) -> list[types.TextContent]:
    from econguard.estimators.results import EconGuardResults, PointEstimate
    from econguard.sensitivity.oster import OsterConfig, OsterDelta
    from econguard.sensitivity.rambachan_roth import RambachanRothSensitivity, RRConfig
    from econguard.types import Estimand, IdentificationStrategy

    method = args["method"]
    estimate = float(args["estimate"])
    std_err = float(args["std_err"])

    pe = PointEstimate(
        value=estimate,
        std_err=std_err,
        ci_lower=estimate - 1.96 * std_err,
        ci_upper=estimate + 1.96 * std_err,
        p_value=0.05,  # placeholder; caller supplies real SE
        n_obs=0,
    )
    results = EconGuardResults(
        point_estimate=pe,
        estimand=Estimand.ATT,
        strategy=IdentificationStrategy.DIFF_IN_DIFF,
        estimator="mcp_caller",
    )

    import dataclasses

    if method == "oster":
        r2_max_override: float | None = args.get("r2_max_override")
        oster_cfg = OsterConfig(
            r2_max_override=r2_max_override if r2_max_override is not None else None
        )
        oster_engine = OsterDelta(oster_cfg)
        oster_report = oster_engine.compute(
            results,
            beta_short=float(args["beta_short"]),
            r2_short=float(args["r2_short"]),
            r2_long=float(args["r2_long"]),
        )
        return [types.TextContent(type="text", text=json.dumps(dataclasses.asdict(oster_report)))]

    if method == "rambachan_roth":
        m_bar_grid = args.get("m_bar_grid", [0.0, 0.5, 1.0, 1.5, 2.0])
        rr_cfg = RRConfig(m_bar_grid=tuple(float(x) for x in m_bar_grid))
        rr_engine = RambachanRothSensitivity(rr_cfg)
        pre_abs = args.get("pre_period_max_abs")
        rr_report = rr_engine.compute(
            results,
            pre_period_max_abs=float(pre_abs) if pre_abs is not None else None,
        )
        return [types.TextContent(type="text", text=json.dumps(dataclasses.asdict(rr_report)))]

    return [types.TextContent(type="text", text=f"Unknown method: {method}")]


async def _tool_load_ledger(args: dict[str, Any]) -> list[types.TextContent]:
    path = Path(args["ledger_path"])
    if not path.exists():
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"error": f"Ledger not found: {path}"}),
            )
        ]
    return [types.TextContent(type="text", text=path.read_text())]


async def _tool_generate_report(args: dict[str, Any]) -> list[types.TextContent]:
    from econguard.ledger.report import IdentificationReport

    path = Path(args["ledger_path"])
    if not path.exists():
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"error": f"Ledger not found: {path}"}),
            )
        ]

    report = IdentificationReport.from_ledger(path)
    fmt = args.get("format", "markdown")
    if fmt == "json":
        output = report.model_dump_json(indent=2)
    else:
        output = report.to_markdown()

    return [types.TextContent(type="text", text=output)]


# ── Entry point ────────────────────────────────────────────────────────────────


async def _main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
