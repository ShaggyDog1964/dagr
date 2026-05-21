# src/econguard/ledger/ledger.py
"""
AuditLedger — immutable, content-addressed log of a single EconGuard session.

Each ledger records:
  - The contract that was validated
  - All events emitted during the session (validation results, estimates, sensitivity)
  - A SHA-256 content hash for tamper-evidence

Usage
-----
>>> with AuditLedger(contract, output_dir=Path("ledgers")) as ledger:
...     ledger.log_event("validation", {"passed": True})
...     ledger.log_event("estimation", {"beta": 0.42, "se": 0.08})
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from types import TracebackType

    from econguard.contracts.base import IdentificationContract


class AuditLedger:
    """
    Context-manager audit ledger for a single EconGuard session.

    Parameters
    ----------
    contract
        The IdentificationContract being evaluated.
    output_dir
        Directory in which to write the ledger JSON file.
        Defaults to the current working directory.
    session_id
        Optional override for the session UUID (useful in tests for determinism).
    """

    def __init__(
        self,
        contract: IdentificationContract,
        *,
        output_dir: Path | str | None = None,
        session_id: str | None = None,
    ) -> None:
        self._contract = contract
        self._output_dir = Path(output_dir) if output_dir is not None else Path(".")
        self.session_id: str = session_id or str(uuid.uuid4())
        self.contract_id: str = contract.contract_id
        self.contract_type: str = type(contract).__name__
        self.events: list[dict[str, Any]] = []
        self.started_at: datetime | None = None
        self.completed_at: datetime | None = None
        self._ledger_path: Path | None = None

    # ── Context-manager protocol ───────────────────────────────────────────────

    def __enter__(self) -> AuditLedger:
        self.started_at = datetime.now(tz=UTC)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        self.completed_at = datetime.now(tz=UTC)
        self._write_ledger()
        return False  # never suppress exceptions

    # ── Public API ─────────────────────────────────────────────────────────────

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """
        Append an event to the ledger.

        Parameters
        ----------
        event_type
            Short label describing the event (e.g. "validation", "estimation",
            "sensitivity_oster", "sensitivity_rr", "sensitivity_spec_curve").
        payload
            Arbitrary key→value data associated with this event.
        """
        event: dict[str, Any] = {
            "event_type": event_type,
            "timestamp": datetime.now(tz=UTC).isoformat(),
            **payload,
        }
        self.events.append(event)

    @property
    def ledger_path(self) -> Path | None:
        """Path to the written ledger file; None until __exit__ has run."""
        return self._ledger_path

    # ── Internal ───────────────────────────────────────────────────────────────

    def _write_ledger(self) -> None:
        """
        Write the ledger to disk using content-addressed integrity.

        Algorithm
        ---------
        1. Build ledger_data dict WITHOUT 'content_hash'.
        2. Serialize with json.dumps(indent=2, default=str).
        3. Compute SHA-256 of the raw bytes.
        4. Append 'content_hash' to ledger_data.
        5. Write the final dict to disk.
        """
        contract_snapshot: dict[str, Any] = json.loads(
            self._contract.model_dump_json()
        )

        ledger_data: dict[str, Any] = {
            "schema_version": "1.0",
            "session_id": self.session_id,
            "contract_id": self.contract_id,
            "contract_type": self.contract_type,
            "contract_snapshot": contract_snapshot,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": (
                self.completed_at.isoformat() if self.completed_at else None
            ),
            "events": self.events,
        }

        # Step a-c: hash without content_hash key
        raw: str = json.dumps(ledger_data, indent=2, default=str)
        hash_val: str = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()

        # Step d-e: append hash and write
        ledger_data["content_hash"] = hash_val
        final_json: str = json.dumps(ledger_data, indent=2, default=str)

        self._output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{self.session_id}.json"
        self._ledger_path = self._output_dir / filename
        self._ledger_path.write_text(final_json)

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        n = len(self.events)
        return (
            f"AuditLedger(contract_id={self.contract_id!r}, "
            f"session_id={self.session_id!r}, events={n})"
        )
