# DAGger — Changelog

All notable changes to DAGger are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — 2026-05-21

Initial release of DAGger — the identification contract engine for the LLM era.

### Added

#### Package
- Rebranded from EconGuard to **DAGger** (`pip install dagr-py`)
- PyPI distribution name: `dagr-py` (the `dagr` name on PyPI is an unrelated project)
- Python import name: `import dagr as dg` (unchanged)
- `dagr` namespace package re-exports the full `econguard` API
- `dagr` CLI command (alongside `econguard` for backward compatibility)
- `import dagr as dg` works as the primary user import surface

**Phase 1 — Contract Schemas**
- `DiffInDiffContract`: Pydantic v2 identification contract for DiD designs.
  Encodes estimand, outcome/treatment/time/unit variables, required assumptions,
  pre/post periods, and optional `SensitivityConfig`. Content-addressed via
  `SHA-256` (`contract_id = "eg:" + sha256(model_dump_json)[:16]`).
- `IVContract`: Identification contract for instrumental variable designs.
  Declares instruments, endogenous variables, exogenous controls, and required
  IV assumptions.
- `ValidationResult`, `ValidationSuiteResult`: Typed result containers with
  `Verdict` (VALID / VALID_CONDITIONAL / INVALID), p-values, and metadata.
- `Assumption`, `Estimand`, `IdentificationStrategy`, `TreatmentTiming`, `Verdict`:
  core type enumerations.
- `IdentificationError`, `ContractViolationError`: exception hierarchy.
- `to_file()` / `from_file()` roundtrip for contract JSON serialization.

**Phase 2 — Validators**
- `ParallelTrendsValidator`: Joint event-study F-test on pre-period coefficients
  using OLS event-study regression.
- `NoAnticipationValidator`: Checks max absolute pre-period event-study coefficient.
- `FirstStageValidator`: Effective F-statistic (Olea & Pflueger, 2013) with F > 10
  threshold. Returns `VALID_CONDITIONAL` between 5–10.
- `ExclusionRestrictionValidator`: Heuristic plausibility check for instrument
  exclusion.
- `SpilloverValidator`: SUTVA / no-interference assessment.
- `CovariateBalanceValidator`: Pre-treatment balance test.
- `ValidationSuite`: Orchestrator that runs all applicable validators, supports
  `fail_fast` mode, and renders a Rich terminal summary.

**Phase 3 — Sensitivity Engine**
- `RambachanRothSensitivity`: Honest DiD sensitivity bounds (Rambachan & Roth, 2023).
  Computes `RRBandResult` for each M̄ value and finds the breakdown M̄.
  Returns `RambachanRothReport` with `verdict` field.
- `OsterDelta`: Coefficient-stability δ (Oster, 2019). Returns `OsterReport` with
  `delta`, `is_robust`, and `interpretation`.
- `SpecificationCurveEngine`: Pre-declared specification universe with
  `SpecificationUniverse` and `SpecCurveReport`.
- `SensitivityConfig`: Optional sensitivity configuration attachable to contracts.

**Phase 4 — Audit Ledger**
- `AuditLedger`: Context manager that writes an immutable, SHA-256 content-addressed
  JSON ledger on `__exit__`. Supports `experiment_id`, `ledger_path`, and
  `attach_preflight()`, `attach_results()`, `attach_sensitivity()` methods.
- `IdentificationReport`: Structured session report with `experiment_id`,
  `overall_verdict`, `identification` (strategy, estimand, failed assumptions,
  recommendation), `estimates` (ATT, SE, CI, p-value), `sensitivity` (RR and Oster
  verdicts), and `audit_hash`.
- `to_mcp_tool_response()`: Emits `{"type": "text", "text": "<json>"}` with
  `schema_version = "econguard/v1"`.
- `to_jsonld()`: W3C JSON-LD output with `@type = "eg:IdentificationReport"`.
- `from_ledger()`: Reconstructs an `IdentificationReport` from a ledger JSON file.

**Phase 5 — Server, API, CLI**
- `econguard.server.mcp_server`: MCP server exposing four tools:
  `validate_did_contract`, `validate_iv_contract`, `run_sensitivity`,
  `generate_report`.
- `econguard.server.api`: FastAPI REST server with `/health`, `/validate`,
  `/sensitivity`, `/report` endpoints.
- `econguard.cli`: `econguard version`, `econguard validate`, `econguard report`
  CLI commands.
- `@requires_contract` decorator, `activate_contract()` context manager,
  `get_active_contract()` accessor (thread-safe via `threading.local`).

**Phase 6 — Integration Testing, Notebook, Docs**
- 21 end-to-end integration tests covering the full pipeline (contract → validate →
  mock results → sensitivity → AuditLedger → IdentificationReport → MCP response).
- `notebooks/01_the_llm_got_it_wrong.ipynb`: interactive demo showing EconGuard
  catching a parallel-trends violation that an LLM misses.
- Production README with hero code, comparison table, module descriptions, and all
  five primary citations.
- `docs/index.md`: architecture reference, verdict semantics, MCP integration guide.

### Technical

- **321 tests**, **84.84% coverage**, **mypy strict**, **ruff clean**.
- Polars ≥ 1.0 for data manipulation; Pydantic v2 for schemas; SciPy + statsmodels
  for statistical tests.
- SHA-256 content-addressed contracts and ledger entries for reproducibility.
- MCP server excluded from coverage measurement (requires live transport).

---

[Unreleased]: https://github.com/your-org/dagr/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/your-org/dagr/releases/tag/v0.1.0
