# EconGuard

[![CI](https://github.com/your-org/econguard/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/econguard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/econguard)](https://pypi.org/project/econguard/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

> **"Your AI agent doesn't know what parallel trends means. EconGuard does."**

## What is EconGuard?

AI agents are increasingly being used to run econometric analyses — fitting
difference-in-differences models, instrumental variable regressions, and regression
discontinuity designs — without ever checking whether the identifying assumptions hold.
EconGuard solves this by introducing **Identification Contracts**: a first-class
programmable primitive that encodes causal assumptions, validates them against data,
and refuses to proceed when violations are detected. It is designed for academic
researchers who need reproducible, auditable causal inference and for AI engineering
teams who need to embed econometric rigour as a hard architectural constraint — not an
optional checklist. The key insight is simple: **validate before estimate**, always,
enforced by the library itself.

## The Problem in One Example

```python
# What AI agents do today — silently invalid
result = did_estimator.fit(data)  # No assumption checks. Causal fraud.
```

With EconGuard:

```python
import econguard as eg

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

# Raises IdentificationError if parallel trends are violated
preflight = contract.validate(data, verbose=True)
preflight.assert_valid()
```

## Installation

```bash
pip install econguard
# or with all estimators:
pip install "econguard[estimators]"
```

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv add econguard
uv add "econguard[estimators]"
```

## Comparison

| Feature | EconGuard | Naive LLM Analysis | Manual Checklist |
|---|---|---|---|
| Assumption validation (automated) | Yes | No | No |
| Audit trail | Yes | No | Partial |
| Sensitivity analysis (built-in) | Yes | No | No |
| Machine-readable output | Yes | No | No |
| Fail-fast on violation | Yes | No | No |

## Modules

**`econguard.contracts`** — The identification contract system. Defines the
`DiffInDiffContract`, `IVContract`, and `RDContract` types that encode causal
estimands, required assumptions, and period/instrument specifications as validated
Pydantic models.

**`econguard.validators`** — The assumption test battery. Implements statistical
tests for parallel trends (event-study F-test), no-anticipation (pre-trend
coefficients), instrument relevance (first-stage F > 10), exclusion restriction
plausibility, and running-variable manipulation (McCrary density test).

**`econguard.sensitivity`** — Robustness and sensitivity engine. Implements
Rambachan-Roth honest DiD sensitivity bounds, Oster coefficient-stability
analysis, and Rosenbaum bounds for unobserved confounding. Returns structured
results suitable for inclusion in research appendices.

**`econguard.ledger`** — Audit ledger and MCP integration. Provides an immutable,
append-only log of every contract evaluation and estimation run, serialisable to
JSON-LD. Exposes an MCP server so AI agents can read and attest contract results.

## References

Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends.
*Review of Economic Studies*, 90(5), 2555–2591.

Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple
time periods. *Journal of Econometrics*, 225(2), 200–230.

Oster, E. (2019). Unobservable selection and coefficient stability: Theory and
evidence. *Journal of Business & Economic Statistics*, 37(2), 187–204.

Olea, J. L. M., & Pflueger, C. (2013). A robust test for weak instruments.
*Journal of Business & Economic Statistics*, 31(3), 358–369.

McCrary, J. (2008). Manipulation of the running variable in the regression
discontinuity design: A density test. *Journal of Econometrics*, 142(2), 698–714.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
