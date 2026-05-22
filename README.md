# EconGuard

[![CI](https://github.com/your-org/econguard/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/econguard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/econguard)](https://pypi.org/project/econguard/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)
[![Coverage: 84%](https://img.shields.io/badge/coverage-84%25-brightgreen.svg)]()

> **"Your AI agent doesn't know what parallel trends means. EconGuard does."**

Causal identification contracts for production econometrics and AI-native research
pipelines. EconGuard makes **validate-before-estimate** a hard architectural
constraint — not an optional checklist.

---

## The Problem

AI agents are increasingly being used to run econometric analyses — difference-in-differences,
instrumental variables, regression discontinuity — without ever checking whether the
identifying assumptions hold. The result is causal inference that looks authoritative
but may be fundamentally invalid.

```python
# What AI agents do today — silently invalid
result = did_estimator.fit(data)   # No assumption checks. Causal fraud.
```

---

## The Solution

```python
import econguard as eg
from econguard import AuditLedger

# 1. Declare an identification contract
contract = eg.DiffInDiffContract(
    estimand=eg.Estimand.ATT,
    outcome_var="log_employment",
    treatment_var="min_wage_increase",
    time_var="year",
    unit_var="county_fips",
    assumptions=frozenset([
        eg.Assumption.PARALLEL_TRENDS,
        eg.Assumption.NO_ANTICIPATION,
    ]),
    pre_periods=(-3, -2, -1),
    post_periods=(0, 1, 2),
)

# 2. Validate — raises IdentificationError if assumptions are violated
with AuditLedger(contract=contract, experiment_id="min_wage_study_2024") as ledger:
    preflight = contract.validate(data, verbose=True)
    preflight.assert_valid()          # hard gate: stops execution on violation
    ledger.attach_preflight(preflight)

# 3. Run sensitivity analysis
rr = eg.RambachanRothSensitivity(eg.RRConfig(m_bar_grid=(0.5, 1.0, 1.5)))
rr_report = rr.compute(results, pre_period_max_abs=0.05)

# 4. Generate a structured, auditable report
report = ledger.generate_report()
report.to_mcp_tool_response()   # machine-readable for AI pipelines
report.to_jsonld()              # W3C JSON-LD for semantic web / provenance
```

---

## Features

| Capability | Detail |
|---|---|
| **Identification Contracts** | Pydantic v2 models encoding estimands, assumptions, periods |
| **Assumption Test Battery** | Parallel trends (event-study F-test), no-anticipation, instrument relevance (F > 10), exclusion restriction, SUTVA |
| **Fail-Fast Enforcement** | `assert_valid()` raises `IdentificationError`; `@requires_contract` decorator |
| **Rambachan-Roth Sensitivity** | Honest parallel-trends bounds; breakdown M̄ computation |
| **Oster δ Stability** | Coefficient-stability under proportional selection on unobservables |
| **Specification Curve** | Pre-declared universe of robustness specifications |
| **Audit Ledger** | SHA-256 content-addressed JSON log; context-manager interface |
| **Identification Report** | Structured report with verdict, estimates, sensitivity summary |
| **MCP Server** | Four tools exposable to any MCP-compatible AI host |
| **REST API** | FastAPI endpoints for validation, sensitivity, and reporting |
| **CLI** | `econguard validate` and `econguard report` commands |
| **JSON-LD Output** | W3C-compliant provenance for semantic pipelines |

---

## Comparison

| Feature | EconGuard | Naive LLM Analysis | Manual Checklist |
|---|---|---|---|
| Assumption validation (automated) | ✓ | ✗ | ✗ |
| Pre-trend / first-stage test | ✓ | ✗ | Sometimes |
| Fail-fast on violation | ✓ | ✗ | ✗ |
| Sensitivity bounds (built-in) | ✓ | ✗ | ✗ |
| SHA-256 audit trail | ✓ | ✗ | ✗ |
| Machine-readable MCP output | ✓ | ✗ | ✗ |
| W3C JSON-LD provenance | ✓ | ✗ | ✗ |

---

## Installation

```bash
# Core library
pip install econguard

# With optional estimator integrations (pyfixest, linearmodels, doubleml)
pip install "econguard[estimators]"

# With uv (recommended)
uv add econguard
uv add "econguard[estimators]"
```

Requires Python 3.12+.

---

## Quick Start

### Difference-in-Differences

```python
import polars as pl
import econguard as eg

contract = eg.DiffInDiffContract(
    estimand=eg.Estimand.ATT,
    outcome_var="outcome",
    treatment_var="treated",
    time_var="year",
    unit_var="unit_id",
    assumptions=frozenset([
        eg.Assumption.PARALLEL_TRENDS,
        eg.Assumption.NO_ANTICIPATION,
    ]),
    pre_periods=(-3, -2, -1),
    post_periods=(0, 1, 2),
)

preflight = contract.validate(df, verbose=True)
print(preflight.verdict)       # Verdict.VALID | VALID_CONDITIONAL | INVALID
preflight.assert_valid()       # raises IdentificationError on INVALID
```

### Instrumental Variables

```python
iv_contract = eg.IVContract(
    estimand=eg.Estimand.LATE,
    outcome_var="log_wages",
    treatment_var="education",
    instruments=("proximity_to_college",),
    endogenous_vars=("education",),
    unit_var="person_id",
    time_var="year",
    assumptions=frozenset([
        eg.Assumption.INSTRUMENT_RELEVANCE,
        eg.Assumption.INSTRUMENT_EXCLUSION,
    ]),
)

iv_preflight = iv_contract.validate(df, verbose=True)
# FirstStageValidator checks effective F > 10 (Olea & Pflueger, 2013)
```

### Sensitivity Analysis

```python
# Rambachan-Roth honest sensitivity (2023)
rr = eg.RambachanRothSensitivity(eg.RRConfig(m_bar_grid=(0.5, 1.0, 1.5, 2.0)))
rr_report = rr.compute(results, pre_period_max_abs=0.05)
print(f"Breakdown M̄: {rr_report.breakdown_m_bar}")   # None if always valid

# Oster coefficient stability (2019)
oster = eg.OsterDelta(eg.OsterConfig(r2_max_multiplier=1.3))
oster_report = oster.compute(results, beta_short=-0.10, r2_short=0.05, r2_long=0.40)
print(f"Oster δ: {oster_report.delta:.4f}  Robust: {oster_report.is_robust}")
```

### Audit Ledger + Report

```python
from econguard import AuditLedger

with AuditLedger(contract=contract, experiment_id="my_study") as ledger:
    preflight = contract.validate(df, verbose=False)
    ledger.attach_preflight(preflight)
    ledger.attach_results(results)
    ledger.attach_sensitivity(rr_report)

report = ledger.generate_report()
print(report.overall_verdict)
print(report.audit_hash)          # sha256:...

# For AI pipelines — MCP tool response
mcp = report.to_mcp_tool_response()   # {"type": "text", "text": "<json>"}

# For semantic web / provenance
ld = report.to_jsonld()               # W3C JSON-LD
```

### Contract Decorator

```python
from econguard import activate_contract, requires_contract, DiffInDiffContract

contract = DiffInDiffContract(...)

@requires_contract
def run_analysis(data):
    # Only runs if a valid contract is active
    return fit_twfe(data)

with activate_contract(contract):
    results = run_analysis(data)   # contract validated before execution
```

---

## Modules

**`econguard.contracts`** — Identification contract schemas (Pydantic v2, frozen,
content-addressed via SHA-256). `DiffInDiffContract` and `IVContract` encode
estimands, required assumptions, and period/instrument specifications.

**`econguard.validators`** — Assumption test battery. Implements statistical tests for
parallel trends (joint event-study F-test), no-anticipation (pre-period coefficient
check), instrument relevance (effective F-statistic, Olea & Pflueger 2013), exclusion
restriction plausibility, SUTVA/spillover, and covariate balance.

**`econguard.sensitivity`** — Robustness engine. Rambachan-Roth (2023) honest DiD
sensitivity bounds, Oster (2019) coefficient-stability δ, and pre-declared
specification curve analysis. Returns structured `*Report` dataclasses.

**`econguard.ledger`** — Audit ledger and reporting. Immutable, append-only JSON log
with SHA-256 content hashing. `AuditLedger` is a context manager that writes on exit.
`IdentificationReport` provides `to_mcp_tool_response()` and `to_jsonld()`.

**`econguard.server`** — MCP server (four tools: validate DiD, validate IV, run
sensitivity, generate report) and FastAPI REST API with `/validate`, `/sensitivity`,
and `/report` endpoints.

**`econguard.cli`** — Command-line interface: `econguard validate` and
`econguard report` commands.

---

## Demo Notebook

`notebooks/01_the_llm_got_it_wrong.ipynb` walks through a complete example:

1. An LLM generates a DiD estimate on a panel with a pre-trend violation.
2. EconGuard catches the parallel-trends failure.
3. Rambachan-Roth bounds quantify the damage.
4. A corrected analysis on a clean panel passes all checks.
5. The audit report is emitted as an MCP tool response.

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

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). All contributions require passing
`uv run pytest` (≥ 80% coverage), `uv run mypy src/`, and `uv run ruff check src/`.

## License

Apache 2.0 — see [LICENSE](LICENSE).
