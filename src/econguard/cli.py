# src/econguard/cli.py
"""EconGuard command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_version(args: argparse.Namespace) -> int:  # noqa: ANN001
    """Print the EconGuard version."""
    from econguard import __version__

    print(f"DAGger {__version__}  (package: dagr)")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """
    Load a contract from a JSON file and validate it against a Parquet/CSV dataset.

    Usage
    -----
    econguard validate --contract path/to/contract.json --data path/to/data.parquet
    """
    import polars as pl

    contract_path = Path(args.contract)
    data_path = Path(args.data)

    if not contract_path.exists():
        print(f"Error: contract file not found: {contract_path}", file=sys.stderr)
        return 1
    if not data_path.exists():
        print(f"Error: data file not found: {data_path}", file=sys.stderr)
        return 1

    # Load data
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        data = pl.read_parquet(data_path)
    elif suffix in (".csv", ".tsv"):
        data = pl.read_csv(data_path)
    else:
        print(
            f"Error: unsupported data format '{suffix}'. Use .parquet or .csv.",
            file=sys.stderr,
        )
        return 1

    # Detect contract type and load
    raw = json.loads(contract_path.read_text())
    contract_type = raw.get("strategy", "")

    from econguard.contracts.base import IdentificationContract
    from econguard.contracts.did import DiffInDiffContract
    from econguard.contracts.iv import IVContract

    contract_cls: type[IdentificationContract] | None = None
    if "difference_in_differences" in contract_type:
        contract_cls = DiffInDiffContract
    elif "instrumental" in contract_type:
        contract_cls = IVContract

    if contract_cls is None:
        print(
            f"Error: cannot determine contract type from strategy='{contract_type}'.",
            file=sys.stderr,
        )
        return 1

    contract = contract_cls.model_validate(raw)
    suite = contract.validate(data, verbose=not args.quiet)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(suite.model_dump_json(indent=2))
        print(f"Validation results written to {out_path}")

    from econguard.types import Verdict

    passed = suite.verdict in (Verdict.VALID, Verdict.VALID_CONDITIONAL)
    print(f"\nValidation {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 2


def _cmd_report(args: argparse.Namespace) -> int:
    """
    Generate an IdentificationReport from a ledger JSON file.

    Usage
    -----
    econguard report --ledger path/to/session.json [--format markdown|json]
    """
    from econguard.ledger.report import IdentificationReport

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print(f"Error: ledger file not found: {ledger_path}", file=sys.stderr)
        return 1

    report = IdentificationReport.from_ledger(ledger_path)

    fmt = args.format.lower()
    if fmt == "markdown":
        output = report.to_markdown()
    elif fmt == "json":
        output = report.model_dump_json(indent=2)
    else:
        print(f"Error: unknown format '{fmt}'. Use 'markdown' or 'json'.", file=sys.stderr)
        return 1

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(output)
        print(f"Report written to {out_path}")
    else:
        print(output)

    return 0


def _cmd_serve(args: argparse.Namespace) -> None:
    """Start the EconGuard FastAPI REST API via uvicorn."""
    try:
        import uvicorn
    except ImportError:
        print(
            "Error: uvicorn is required for 'econguard serve'.\n"
            "It should be installed automatically with econguard.\n"
            "Try: pip install 'uvicorn[standard]'",
            file=sys.stderr,
        )
        sys.exit(1)

    from econguard.server.api import create_app

    host: str = args.host
    port: int = args.port
    ledger_dir: str = args.ledger_dir
    reload: bool = getattr(args, "reload", False)

    print(f"DAGger API starting on http://{host}:{port}")
    print(f"  Ledger directory: {ledger_dir}")
    print(f"  OpenAPI docs:     http://{host}:{port}/docs")
    print(f"  Health check:     http://{host}:{port}/health")
    print()

    application = create_app(ledger_dir=ledger_dir)

    uvicorn.run(
        application,
        host=host,
        port=port,
        log_level="info",
        reload=reload,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="dagr",
        description=(
            "DAGger — The identification contract engine for the LLM era.\n"
            "Causal validity: enforced before estimation, not assumed after."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ── version ───────────────────────────────────────────────────────────────
    subparsers.add_parser("version", help="Print the EconGuard version and exit.")

    # ── validate ──────────────────────────────────────────────────────────────
    val_p = subparsers.add_parser(
        "validate",
        help="Validate a contract against a dataset.",
    )
    val_p.add_argument("--contract", required=True, help="Path to contract JSON file.")
    val_p.add_argument("--data", required=True, help="Path to dataset (.parquet or .csv).")
    val_p.add_argument("--output", default=None, help="Write validation results to this path.")
    val_p.add_argument("--quiet", action="store_true", help="Suppress verbose output.")

    # ── report ────────────────────────────────────────────────────────────────
    rep_p = subparsers.add_parser(
        "report",
        help="Generate an identification report from a ledger file.",
    )
    rep_p.add_argument("--ledger", required=True, help="Path to ledger JSON file.")
    rep_p.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "json"],
        help="Output format (default: markdown).",
    )
    rep_p.add_argument("--output", default=None, help="Write report to this path.")

    # ── serve ─────────────────────────────────────────────────────────────────
    serve_p = subparsers.add_parser(
        "serve",
        help="Start the EconGuard REST API server (FastAPI + uvicorn).",
    )
    serve_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind to (default: 127.0.0.1).",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to listen on (default: 8080).",
    )
    serve_p.add_argument(
        "--ledger-dir",
        default="./artifacts",
        dest="ledger_dir",
        metavar="DIR",
        help="Directory for audit ledger files (default: ./artifacts).",
    )
    serve_p.add_argument(
        "--reload",
        action="store_true",
        default=False,
        help="Enable auto-reload on code changes (development mode).",
    )

    return parser


def app() -> None:
    """Entry point for the econguard CLI."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "version": _cmd_version,
        "validate": _cmd_validate,
        "report": _cmd_report,
        "serve": _cmd_serve,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    result = handler(args)
    sys.exit(0 if result is None else result)
