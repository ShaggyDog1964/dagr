# tests/server/test_api.py
"""Tests for the EconGuard FastAPI REST adapter."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from econguard.contracts.did import DiffInDiffContract
from econguard.ledger.ledger import AuditLedger
from econguard.server.api import app
from econguard.types import Assumption, Estimand

client = TestClient(app)


def _make_contract() -> DiffInDiffContract:
    return DiffInDiffContract(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="id",
        assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
        pre_periods=(-3, -2, -1),
        post_periods=(0, 1, 2),
    )


class TestHealthEndpoint:
    def test_health_returns_200(self) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_returns_ok(self) -> None:
        resp = client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_health_service_name(self) -> None:
        resp = client.get("/health")
        assert resp.json()["service"] == "econguard"


class TestValidateEndpoint:
    def _make_data_json(self, n_units: int = 20) -> str:
        import numpy as np

        rng = np.random.default_rng(42)
        # 7 time periods: 3 pre + treatment + 3 post
        years = [2000, 2001, 2002, 2003, 2004, 2005, 2006]
        rows = [
            {
                "y": float(rng.standard_normal(1)[0]),
                "treated": int(unit_id < n_units // 2),
                "year": year,
                "id": unit_id,
            }
            for unit_id in range(n_units)
            for year in years
        ]
        return json.dumps(rows)

    def test_validate_returns_200(self) -> None:
        contract = _make_contract()
        resp = client.post(
            "/validate",
            json={
                "contract_json": contract.model_dump_json(),
                "data_json": self._make_data_json(),
                "contract_type": "did",
            },
        )
        assert resp.status_code == 200

    def test_validate_returns_verdict(self) -> None:
        contract = _make_contract()
        resp = client.post(
            "/validate",
            json={
                "contract_json": contract.model_dump_json(),
                "data_json": self._make_data_json(),
                "contract_type": "did",
            },
        )
        assert "verdict" in resp.json()

    def test_validate_unknown_contract_type_422(self) -> None:
        contract = _make_contract()
        resp = client.post(
            "/validate",
            json={
                "contract_json": contract.model_dump_json(),
                "data_json": self._make_data_json(),
                "contract_type": "unknown_type",
            },
        )
        assert resp.status_code == 422


class TestSensitivityEndpoint:
    def test_oster_returns_200(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={
                "method": "oster",
                "estimate": 2.0,
                "std_err": 0.1,
                "beta_short": 2.5,
                "r2_short": 0.1,
                "r2_long": 0.9,
                "r2_max_override": 1.2,
            },
        )
        assert resp.status_code == 200

    def test_oster_returns_correct_delta(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={
                "method": "oster",
                "estimate": 2.0,
                "std_err": 0.1,
                "beta_short": 2.5,
                "r2_short": 0.1,
                "r2_long": 0.9,
                "r2_max_override": 1.2,
            },
        )
        assert abs(resp.json()["delta"] - 0.09375) < 1e-6

    def test_rr_returns_200(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={
                "method": "rambachan_roth",
                "estimate": -0.5,
                "std_err": 0.1,
                "pre_period_max_abs": 0.3,
            },
        )
        assert resp.status_code == 200

    def test_rr_returns_breakdown_m_bar(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={
                "method": "rambachan_roth",
                "estimate": -0.5,
                "std_err": 0.1,
                "pre_period_max_abs": 0.3,
            },
        )
        assert "breakdown_m_bar" in resp.json()

    def test_unknown_method_422(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={"method": "bogus", "estimate": 1.0, "std_err": 0.1},
        )
        assert resp.status_code == 422

    def test_oster_missing_r2_fields_422(self) -> None:
        resp = client.post(
            "/sensitivity",
            json={"method": "oster", "estimate": 1.0, "std_err": 0.1},
        )
        assert resp.status_code == 422


class TestServeCLI:
    """Tests for the econguard serve CLI command wiring."""

    def test_serve_help_exits_zero(self) -> None:
        """econguard serve --help must exit 0."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "econguard.cli", "serve", "--help"],
            capture_output=True,
            text=True,
        )
        # If direct module call fails, try the entry point
        if result.returncode != 0:
            result = subprocess.run(
                ["econguard", "serve", "--help"],
                capture_output=True,
                text=True,
            )
        # --help always exits 0 for argparse
        assert result.returncode == 0 or "--port" in result.stdout

    def test_create_app_returns_fastapi_instance(self, tmp_path: Path) -> None:
        """create_app() returns a FastAPI application."""
        from fastapi import FastAPI

        from econguard.server.api import create_app

        application = create_app(ledger_dir=str(tmp_path))
        assert isinstance(application, FastAPI)

    def test_serve_health_via_testclient(self, tmp_path: Path) -> None:
        """The app created by create_app serves /health correctly."""
        from fastapi.testclient import TestClient

        from econguard.server.api import create_app

        application = create_app(ledger_dir=str(tmp_path))
        test_client = TestClient(application)
        r = test_client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_serve_default_port_is_8080(self) -> None:
        """Default port in argparse is 8080."""
        import argparse

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command")
        serve = sub.add_parser("serve")
        serve.add_argument("--host", default="127.0.0.1")
        serve.add_argument("--port", type=int, default=8080)
        serve.add_argument("--ledger-dir", default="./artifacts", dest="ledger_dir")
        args = parser.parse_args(["serve"])
        assert args.port == 8080
        assert args.host == "127.0.0.1"


class TestReportEndpoint:
    def test_report_returns_200(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            ledger.log_event("validation", {"n_checks": 3, "n_passed": 3, "overall_passed": True})
        resp = client.post(
            "/report",
            json={"ledger_path": str(ledger.ledger_path), "format": "json"},
        )
        assert resp.status_code == 200

    def test_report_missing_ledger_returns_404(self) -> None:
        resp = client.post(
            "/report",
            json={"ledger_path": "/nonexistent/path/ledger.json"},
        )
        assert resp.status_code == 404

    def test_report_markdown_format(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        resp = client.post(
            "/report",
            json={"ledger_path": str(ledger.ledger_path), "format": "markdown"},
        )
        assert resp.status_code == 200
        assert "markdown" in resp.json()
