# EconGuard v0.1.0 Release Notes

**Release date:** 2026-05-25
**Python support:** 3.12+
**Install:** `pip install econguard`

---

## What is EconGuard?

EconGuard makes causal identification a programmable constraint. It introduces
**Identification Contracts** — Pydantic v2 models that fully specify a causal
identification strategy before any data is touched, execute a machine-powered
assumption test battery, and produce cryptographically signed, LLM-readable
audit reports.

---

## What's in v0.1.0?

### Core contracts
- `DiffInDiffContract` for sharp, staggered, and conditional DiD designs
- `IVContract` for just-identified and overidentified IV/2SLS designs
- Content-addressed `contract_id` (SHA-256) for provenance tracking
- JSON-LD serialization for pre-registration workflows

### Validator battery
- `ParallelTrendsValidator`: TWFE event-study with joint pre-period F-test and practical significance threshold
- `AnticipationValidator`: Tests outcome movement before treatment window
- `AttritionValidator`: Differential attrition regression; fast-path for balanced panels
- `SpilloverValidator`: Ljung-Box autocorrelation on TWFE residuals
- `FirstStageValidator`: **Olea-Pflueger (2013) HC1-robust effective F-statistic** (not the naive Staiger-Stock rule-of-thumb)
- `ExclusionValidator`: Reduced-form plausibility check with hard-fail at p < 0.01
- `OveridentificationValidator`: Sargan-Hansen J-test

### Sensitivity analyses
- `OsterDelta`: Oster (2019) coefficient stability. delta formula verified to 3 decimal places against analytic reference.
- `RambachanRothSensitivity`: Rambachan & Roth (2023) honest sensitivity. Python-native RelMag and Smoothness violation types. Breakdown M-bar analytically verified.
- `SpecificationCurveEngine`: Pre-declared specification universe with share-significant summary.

### Ledger & reporting
- `AuditLedger` context manager with SHA-256 content-addressed event log
- `IdentificationReport` Pydantic model optimized for LLM consumption
- W3C JSON-LD serialization with `prov:generatedAtTime`
- `to_mcp_tool_response()` for MCP-native agent consumption

### Server & CLI
- MCP server with 4 tools: `run_identification_preflight`, `compute_sensitivity`, `generate_identification_report`, `validate_did_contract`
- FastAPI REST adapter: `/health`, `/validate`, `/sensitivity`, `/report`
- `@requires_contract` enforcement decorator
- CLI: `econguard version` / `validate` / `report` / `serve`

---

## Breaking changes
None (first release).

---

## Known limitations
- `build_estimator()` on all contracts raises `NotImplementedError` — real estimator dispatch (pyfixest, linearmodels, Callaway-Sant'Anna) is Phase 8.
- `RambachanRothSensitivity` uses a simplified Python-native formula. The full LP-based identified set (HonestDiD R package) is Phase 8.
- MCP server tools that require data files assume local filesystem access.

---

## Acknowledgements
EconGuard builds on published econometric theory. Statistical implementations cite:
- Rambachan & Roth (2023). *The Review of Economic Studies.*
- Olea & Pflueger (2013). *Journal of Business & Economic Statistics.*
- Oster (2019). *Journal of Business & Economic Statistics.*
- Callaway & Sant'Anna (2021). *Journal of Econometrics.*
- Simonsohn, Simmons & Nelson (2020). *Nature Human Behaviour.*
