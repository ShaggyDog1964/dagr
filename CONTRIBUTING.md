# Contributing to DAGger

Thank you for helping make causal inference more rigorous.

DAGger is the identification contract engine for the LLM era — a production-grade
library that enforces causal validity before estimation runs. Every contribution
matters, from fixing typos to adding new validators backed by published theory.

---

## Development Setup

```bash
git clone https://github.com/your-org/dagr
cd dagr
uv sync --extra dev --extra estimators
uv run pre-commit install
```

Verify your environment:
```bash
dagr version                              # DAGger X.Y.Z  (package: dagr-py)
uv run pytest tests/ -q                  # all tests pass
uv run mypy src/econguard/ src/dagr/     # zero errors
uv run ruff check src/ tests/            # zero violations
```

---

## The One Critical Rule

> **Any modification to a statistical validator must cite the source paper
> and include an analytic test case with a known expected value.**

Statistical correctness is non-negotiable. DAGger's value proposition depends
entirely on producing the RIGHT answer, not just an answer. If you are not
certain a statistical implementation is correct, open a discussion issue first.

Examples of what this looks like:
- `OsterDelta._compute_delta` is tested against `delta = 0.09375` (known analytic case)
- `RambachanRothSensitivity` breakdown M* = 1.0 is verified algebraically
- `FirstStageValidator` uses Olea-Pflueger (2013) HC1-robust Wald F, not naive Staiger-Stock

---

## PR Checklist

Before submitting any PR, confirm every item:

- [ ] Tests added for all new behaviour
- [ ] For statistical implementations: analytic test case with known expected value
- [ ] Source paper cited in module-level docstring
- [ ] `uv run mypy src/econguard/ src/dagr/` passes with zero errors
- [ ] `uv run ruff check src/ tests/` passes with zero violations
- [ ] `uv run pytest tests/` passes, coverage >= 80%
- [ ] CHANGELOG.md entry added under `[Unreleased]`
- [ ] Docstrings on all new public classes and functions

---

## What to Contribute

**Highest impact:**

1. **New validators** — `RDDContract` validators (McCrary density, covariate balance at cutoff, placebo cutoffs). See the good-first-issue label.
2. **Full Callaway-Sant'Anna DR** — doubly-robust IPW-OR with cross-fitting (currently simplified)
3. **HonestDiD LP bounds** — if you have R + HonestDiD, test the bridge and report results
4. **New contract types** — `RDDContract`, `SyntheticControlContract`, `MatchingContract`

**Good first issues:**
- Plot method for `ValidationSuiteResult` (event-study chart via matplotlib)
- `RDDContract` schema following the pattern in `DiffInDiffContract`
- Spanish translations of interpretation strings

---

## Commit Message Format

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(validators): add McCrary density test for RDD continuity
fix(sensitivity): correct Oster delta formula for negative beta_long
test(did): add analytic test for ParallelTrendsValidator
docs(readme): update feature matrix with RDD validators
```

---

## Code Style

- **Python 3.12+** with `from __future__ import annotations` in every module
- **Pydantic v2** with `frozen=True` on all result models
- **mypy --strict** with zero errors (pre-approved `# type: ignore[misc]` for computed_field)
- **ruff** with line-length=100
- **Polars** for data I/O; convert to pandas/numpy for statsmodels calls

---

*DAGger is the mypy of causal inference. Help us make it indispensable.*
