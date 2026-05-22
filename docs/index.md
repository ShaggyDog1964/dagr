# EconGuard Documentation

EconGuard is a causal identification contract engine for production econometrics and
AI-native research pipelines. It provides a first-class programmable primitive —
the **Identification Contract** — that enforces assumption validation before estimation,
making "validate before estimate" a hard architectural constraint rather than a manual
checklist step.

---

## Architecture

EconGuard is organized into five layers:

```
econguard/
├── contracts/     # Identification contract schemas (Pydantic v2, content-addressed)
├── validators/    # Assumption test battery (parallel trends, first-stage F, etc.)
├── sensitivity/   # Robustness engine (Rambachan-Roth, Oster δ, spec curve)
├── ledger/        # Audit ledger + IdentificationReport (JSON-LD, MCP)
└── server/        # MCP server + FastAPI REST API
```

### Identification Contracts

Contracts are frozen Pydantic v2 models. Each contract:
- Declares the causal estimand (`ATT`, `LATE`, etc.)
- Lists the required identification assumptions
- Specifies pre/post periods (DiD) or instruments (IV)
- Is content-addressed via SHA-256 (`contract_id = "eg:" + sha256(json)[:16]`)

```python
contract = DiffInDiffContract(
    estimand=Estimand.ATT,
    outcome_var="y",
    treatment_var="d",
    time_var="t",
    unit_var="id",
    assumptions=frozenset([Assumption.PARALLEL_TRENDS, Assumption.NO_ANTICIPATION]),
    pre_periods=(-3, -2, -1),
    post_periods=(0, 1, 2),
)
```

### Assumption Validators

Each assumption maps to a statistical test:

| Assumption | Test | Threshold |
|---|---|---|
| `PARALLEL_TRENDS` | Joint event-study F-test on pre-period coefs | α = 0.05 |
| `NO_ANTICIPATION` | Max absolute pre-period event-study coefficient | < 0.05 |
| `INSTRUMENT_RELEVANCE` | Effective F-statistic (Olea & Pflueger 2013) | F > 10 |
| `INSTRUMENT_EXCLUSION` | Heuristic plausibility check | VALID / VALID_CONDITIONAL |
| `NO_INTERFERENCE` | Spillover / SUTVA assessment | — |
| `NO_ATTRITION_BIAS` | Attrition balance test | — |

Validators run through `ValidationSuite` and return `ValidationSuiteResult` with an
aggregate `Verdict` (VALID, VALID_CONDITIONAL, or INVALID).

### Sensitivity Analysis

Three engines are provided:

**Rambachan-Roth (2023)** — honest DiD sensitivity bounds under bounded violations of
parallel trends. Given `M̄` (the maximum extrapolation of pre-trends), computes
confidence intervals that are valid under `|δₜ - δₜ₋₁| ≤ M̄ × maxₛ|δₛ|`.

**Oster (2019)** — coefficient stability under proportional selection on unobservables.
Computes δ: if |δ| > 1, selection on unobservables must be stronger than on observables
to nullify the result.

**Specification Curve** — pre-declared universe of alternative specifications; runs
all combinations and reports the distribution of estimates.

### Audit Ledger

`AuditLedger` is a context manager that writes an immutable JSON log on exit:

```python
with AuditLedger(contract=contract, experiment_id="study_v1") as ledger:
    ledger.attach_preflight(preflight)
    ledger.attach_results(results)
    ledger.attach_sensitivity(rr_report)

report = ledger.generate_report()
```

The ledger file is content-addressed (`content_hash = sha256(json_without_hash)`).
`IdentificationReport` exposes `to_mcp_tool_response()` and `to_jsonld()` for
downstream consumption.

---

## Verdicts

| Verdict | Meaning | `passed` |
|---|---|---|
| `VALID` | All assumptions pass | `True` |
| `VALID_CONDITIONAL` | Marginal — warrants caution | `True` |
| `INVALID` | Assumption violated | `False` |

`assert_valid()` raises `IdentificationError` for `INVALID` verdicts.
`VALID_CONDITIONAL` does not raise — check `r.status != Verdict.VALID` explicitly
when you need strict screening.

---

## MCP Integration

Start the MCP server:

```bash
econguard serve --transport stdio
```

Four tools are exposed:
- `validate_did_contract` — run DiD assumption tests
- `validate_iv_contract` — run IV assumption tests
- `run_sensitivity` — Rambachan-Roth or Oster analysis
- `generate_report` — produce a structured IdentificationReport

MCP tool responses use `schema_version = "econguard/v1"` and include the contract ID,
audit hash, overall verdict, and structured identification / sensitivity sections.

---

## REST API

```bash
uvicorn econguard.server.api:app --reload
```

Endpoints:
- `POST /validate` — validate a contract against data
- `POST /sensitivity` — run sensitivity analysis
- `POST /report` — generate an IdentificationReport
- `GET /health` — health check

---

## References

1. Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple
   time periods. *Journal of Econometrics*, 225(2), 200–230.

2. Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends.
   *Review of Economic Studies*, 90(5), 2555–2591.

3. Oster, E. (2019). Unobservable selection and coefficient stability: Theory and
   evidence. *Journal of Business & Economic Statistics*, 37(2), 187–204.

4. Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies
   with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175–199.

5. Olea, J. L. M., & Pflueger, C. (2013). A robust test for weak instruments.
   *Journal of Business & Economic Statistics*, 31(3), 358–369.
