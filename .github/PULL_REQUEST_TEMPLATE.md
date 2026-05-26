## Summary
<!-- One paragraph describing what this PR changes and why. -->

## Type of change
- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New validator (adds an assumption test with cited statistical source)
- [ ] New contract type (adds a new identification strategy)
- [ ] Sensitivity analysis addition
- [ ] Documentation only
- [ ] Breaking change (changes existing API)

## Statistical changes (required for validator / sensitivity PRs)
<!-- If this PR changes any statistical logic: -->
- **Source paper:** <!-- Full citation -->
- **Formula implemented:** <!-- The exact formula, with variable names matching the paper -->
- **Analytic test case:** <!-- The test that verifies numerical correctness -->

## Checklist
- [ ] Tests added for all new behaviour (validators: minimum 4 tests including clean DGP + violation DGP)
- [ ] Analytic test with known expected value added (for statistical implementations)
- [ ] `uv run mypy src/econguard/` passes with zero errors
- [ ] `uv run ruff check src/ tests/` passes with zero violations
- [ ] `uv run pytest tests/` passes with >= 80% coverage
- [ ] CHANGELOG.md updated under `[Unreleased]`
- [ ] Docstring added to all new public classes and functions
- [ ] Source paper cited in module-level docstring (for validators)

## Breaking changes
<!-- If this PR changes any public API, describe the migration path. -->

## Related issues
<!-- Closes #issue_number -->
