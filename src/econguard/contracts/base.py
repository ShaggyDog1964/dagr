# src/econguard/contracts/base.py
"""Abstract base class for all EconGuard identification contracts."""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import polars as pl
from pydantic import BaseModel, Field, computed_field, field_serializer, field_validator

from econguard.contracts.results import ValidationSuiteResult
from econguard.types import (
    Assumption,
    Estimand,
    IdentificationStrategy,
    SignificanceLevel,
)


class IdentificationContract(BaseModel, ABC):
    """
    Abstract base for all EconGuard identification contracts.

    An IdentificationContract is a machine-executable pre-registration of a
    causal identification strategy. It must be validated against data before any
    estimator is permitted to run. Contracts are immutable, content-addressed,
    and serializable to JSON-LD with full provenance metadata.

    Subclasses must:
      1. Declare `_strategy: ClassVar[IdentificationStrategy]`
      2. Implement `validate(data, ...)` → ValidationSuiteResult
      3. Implement `build_estimator(data)` → estimator object
    """

    model_config = {"frozen": True, "extra": "ignore"}

    _strategy: ClassVar[IdentificationStrategy]

    # ── Core fields shared by all contracts ───────────────────────────────────
    estimand: Estimand
    outcome_var: str
    treatment_var: str
    time_var: str
    unit_var: str
    assumptions: frozenset[Assumption]
    covariates: tuple[str, ...] = Field(default_factory=tuple)
    notes: str = ""

    # ── frozenset serialization ───────────────────────────────────────────────
    @field_validator("assumptions", mode="before")
    @classmethod
    def coerce_assumptions_to_frozenset(cls, v: object) -> frozenset[Assumption]:
        """Accept list, set, or frozenset; always return frozenset[Assumption]."""
        if isinstance(v, frozenset):
            return frozenset(Assumption(a) for a in v)
        if isinstance(v, (list, set)):
            return frozenset(Assumption(a) for a in v)
        raise ValueError(f"assumptions must be a frozenset, set, or list; got {type(v)}")

    @field_serializer("assumptions")
    def serialize_assumptions(self, v: frozenset[Assumption]) -> list[str]:
        """Serialize to a sorted list of strings for deterministic JSON output."""
        return sorted(str(a) for a in v)

    # ── Content-addressed identity ────────────────────────────────────────────
    @computed_field  # type: ignore[prop-decorator]
    @property
    def contract_id(self) -> str:
        """
        SHA-256 content hash of the contract's canonical JSON representation.
        Excludes computed fields (contract_id, strategy) to avoid circularity.
        The prefix 'eg:' namespaces the ID to the EconGuard schema.
        """
        payload = self.model_dump_json(exclude={"contract_id", "strategy"})
        return "eg:" + hashlib.sha256(payload.encode()).hexdigest()[:16]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def strategy(self) -> IdentificationStrategy:
        """The identification strategy declared by this contract's subclass."""
        return self._strategy

    # ── Abstract interface ────────────────────────────────────────────────────
    @abstractmethod
    def validate(  # type: ignore[override]  # shadows deprecated Pydantic v1-compat classmethod
        self,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        significance_level: SignificanceLevel = 0.05,
        fail_fast: bool = False,
        verbose: bool = True,
    ) -> ValidationSuiteResult:
        """Run the full assumption validation battery against data."""
        ...

    @abstractmethod
    def build_estimator(self, data: pl.DataFrame) -> Any:
        """Construct and return the appropriate estimator for this contract."""
        ...

    # ── Serialization ─────────────────────────────────────────────────────────
    def to_file(self, path: str | Path) -> Path:
        """Serialize this contract to a JSON file. Returns the Path written."""
        p = Path(path)
        p.write_text(self.model_dump_json(indent=2))
        return p

    @classmethod
    def from_file(cls, path: str | Path) -> IdentificationContract:
        """
        Load a contract from a JSON file.

        Note: Computed fields (contract_id, strategy) in the JSON are silently
        ignored via model_config extra="ignore". The subclass re-derives them.
        """
        raw = json.loads(Path(path).read_text())
        return cls.model_validate(raw)

    def to_jsonld(self) -> dict[str, Any]:
        """W3C JSON-LD representation for provenance tracking and archival."""
        return {
            "@context": {
                "eg": "https://econguard.dev/schema/v1/",
                "prov": "http://www.w3.org/ns/prov#",
            },
            "@type": "eg:IdentificationContract",
            "@id": self.contract_id,
            "eg:strategy": str(self.strategy),
            "eg:estimand": str(self.estimand),
            **json.loads(self.model_dump_json()),
        }
