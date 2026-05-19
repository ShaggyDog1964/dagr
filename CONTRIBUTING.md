# Contributing to EconGuard

Thank you for your interest in contributing to EconGuard.

## Development Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/your-org/econguard.git
cd econguard
uv sync --extra dev
pre-commit install
```

## Running Tests

```bash
uv run pytest
```

With verbose output and coverage report:

```bash
uv run pytest -v --cov=econguard --cov-report=html
```

## Running Linters

```bash
uv run ruff check src/ && uv run mypy src/
```

Auto-fix ruff violations:

```bash
uv run ruff check --fix src/
uv run ruff format src/
```

## CRITICAL WARNING

> **The validator battery (`src/econguard/validators/`) contains published
> econometric theory. Do not modify statistical implementations without citing
> the source paper and adding an analytic test case.**
>
> Every statistical test in this module must be traceable to a peer-reviewed
> reference. Untested or uncited modifications will be rejected without review.

## Pull Request Checklist

Before opening a PR, confirm every item:

- [ ] Tests added for all new behaviour
- [ ] `uv run mypy src/` passes with zero errors
- [ ] `uv run ruff check src/` passes with zero violations
- [ ] `CHANGELOG.md` entry added under `[Unreleased]`
- [ ] Statistical implementations cite their source paper in a docstring
- [ ] New assumptions or validators include an analytic test case

## Code Style

- Formatter and linter: [ruff](https://docs.astral.sh/ruff/) (enforced in CI)
- Line length: 100 characters
- Target Python version: 3.12+
- All public functions and classes must have type annotations
- mypy strict mode must pass with zero errors

## Commit Message Format

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add McCrary density test to RD validator
fix: handle empty pre_periods in DiD contract validation
test: add analytic test for Oster delta bound
docs: document IVContract exclusion restriction field
```

Valid types: `feat`, `fix`, `test`, `docs`, `refactor`, `chore`, `ci`, `perf`
