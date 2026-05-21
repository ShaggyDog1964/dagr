# tests/ledger/test_ledger.py
"""Tests for AuditLedger context manager."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from econguard.contracts.did import DiffInDiffContract
from econguard.ledger.ledger import AuditLedger
from econguard.types import Assumption, Estimand


def _make_contract(**kwargs: object) -> DiffInDiffContract:
    defaults = dict(
        estimand=Estimand.ATT,
        outcome_var="y",
        treatment_var="treated",
        time_var="year",
        unit_var="id",
        assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
        pre_periods=(-3, -2, -1),
        post_periods=(0, 1, 2),
    )
    defaults.update(kwargs)
    return DiffInDiffContract(**defaults)  # type: ignore[arg-type]


class TestAuditLedgerContextManager:
    def test_enter_returns_self(self, tmp_path: Path) -> None:
        contract = _make_contract()
        ledger = AuditLedger(contract, output_dir=tmp_path)
        with ledger as ctx:
            assert ctx is ledger

    def test_exit_does_not_suppress_exceptions(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with pytest.raises(RuntimeError):
            with AuditLedger(contract, output_dir=tmp_path):
                raise RuntimeError("deliberate error")

    def test_exit_writes_ledger_file(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        assert ledger.ledger_path is not None
        assert ledger.ledger_path.exists()

    def test_ledger_path_is_none_before_exit(self, tmp_path: Path) -> None:
        contract = _make_contract()
        ledger = AuditLedger(contract, output_dir=tmp_path)
        ledger.__enter__()
        assert ledger.ledger_path is None
        ledger.__exit__(None, None, None)

    def test_started_at_set_on_enter(self, tmp_path: Path) -> None:
        contract = _make_contract()
        ledger = AuditLedger(contract, output_dir=tmp_path)
        assert ledger.started_at is None
        with ledger:
            assert ledger.started_at is not None

    def test_completed_at_set_on_exit(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            assert ledger.completed_at is None
        assert ledger.completed_at is not None


class TestAuditLedgerEvents:
    def test_log_event_appends(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            ledger.log_event("validation", {"passed": True})
            assert len(ledger.events) == 1

    def test_log_event_includes_timestamp(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            ledger.log_event("estimation", {"beta": 0.42})
        assert "timestamp" in ledger.events[0]

    def test_log_event_includes_event_type(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            ledger.log_event("validation", {"n_checks": 5})
        assert ledger.events[0]["event_type"] == "validation"

    def test_log_multiple_events(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            ledger.log_event("validation", {"passed": True})
            ledger.log_event("estimation", {"beta": 0.5})
            ledger.log_event("sensitivity_oster", {"delta": 0.09375})
        assert len(ledger.events) == 3

    def test_events_type_annotation(self, tmp_path: Path) -> None:
        """events must be list[dict[str, Any]], never list[dict]."""
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        assert isinstance(ledger.events, list)


class TestAuditLedgerContentHash:
    def test_ledger_file_contains_content_hash(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert "content_hash" in data

    def test_content_hash_starts_with_sha256(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert data["content_hash"].startswith("sha256:")

    def test_content_hash_is_correct(self, tmp_path: Path) -> None:
        """Hash must be computed BEFORE content_hash is inserted."""
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        raw_text = ledger.ledger_path.read_text()  # type: ignore[union-attr]
        data = json.loads(raw_text)
        stored_hash = data.pop("content_hash")

        # Re-compute hash without the content_hash key
        recomputed_raw = json.dumps(data, indent=2, default=str)
        expected_hash = "sha256:" + hashlib.sha256(recomputed_raw.encode()).hexdigest()
        assert stored_hash == expected_hash

    def test_hash_changes_when_events_change(self, tmp_path: Path) -> None:
        """Different events → different hashes."""
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path / "r1", session_id="s1") as l1:
            l1.log_event("validation", {"passed": True})
        with AuditLedger(contract, output_dir=tmp_path / "r2", session_id="s1") as l2:
            l2.log_event("estimation", {"beta": 0.5})

        d1 = json.loads(l1.ledger_path.read_text())  # type: ignore[union-attr]
        d2 = json.loads(l2.ledger_path.read_text())  # type: ignore[union-attr]
        # Different events → different hashes (timestamps also differ, but that's fine)
        assert d1["content_hash"] != d2["content_hash"]


class TestAuditLedgerMetadata:
    def test_contract_id_in_ledger(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert data["contract_id"] == contract.contract_id

    def test_contract_type_in_ledger(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert data["contract_type"] == "DiffInDiffContract"

    def test_session_id_in_ledger(self, tmp_path: Path) -> None:
        contract = _make_contract()
        sid = "my-fixed-session"
        with AuditLedger(contract, output_dir=tmp_path, session_id=sid) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert data["session_id"] == sid

    def test_schema_version_in_ledger(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert data["schema_version"] == "1.0"

    def test_contract_snapshot_in_ledger(self, tmp_path: Path) -> None:
        contract = _make_contract()
        with AuditLedger(contract, output_dir=tmp_path) as ledger:
            pass
        data = json.loads(ledger.ledger_path.read_text())  # type: ignore[union-attr]
        assert "contract_snapshot" in data
        assert isinstance(data["contract_snapshot"], dict)

    def test_repr_contains_contract_id(self, tmp_path: Path) -> None:
        contract = _make_contract()
        ledger = AuditLedger(contract, output_dir=tmp_path)
        assert contract.contract_id in repr(ledger)

    def test_output_dir_created_if_missing(self, tmp_path: Path) -> None:
        contract = _make_contract()
        nested = tmp_path / "deep" / "nested"
        with AuditLedger(contract, output_dir=nested):
            pass
        assert nested.exists()
