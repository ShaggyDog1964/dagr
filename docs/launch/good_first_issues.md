# Good First Issues (paste into GitHub Issues)

## Issue 1: Add RDDContract schema

**Title:** Add `RDDContract` schema following the pattern in `DiffInDiffContract`

**Labels:** `contracts`, `good-first-issue`

**Body:**
EconGuard currently supports DiD and IV designs. Regression Discontinuity (RDD)
is the next most common design in applied economics and is not yet supported.

**Task:** Implement `RDDContract` in `src/econguard/contracts/rdd.py`.

**Spec:**
- Inherit from `IdentificationContract`
- `_strategy: ClassVar = IdentificationStrategy.REGRESSION_DISC`
- Required fields:
  - `running_var: str` — the running variable (score)
  - `cutoff: float` — the threshold value
  - `design: RDDDesign` — SHARP or FUZZY (enum already in types.py)
  - `bandwidth: float | None = None` — None = use optimal bandwidth
- Cross-field validators:
  - FUZZY design requires `treatment_var` to differ from the above-cutoff indicator
  - `bandwidth` must be positive if provided
- `validate()` should call stubs that raise `NotImplementedError` with clear message
  (validators will be added in a follow-up PR)

**Pattern to follow:** `src/econguard/contracts/did.py`

**Tests required:** 5 minimum, following the pattern in `tests/contracts/test_did.py`

**Acceptance criteria:**
- `uv run mypy src/econguard/contracts/rdd.py` clean
- `uv run pytest tests/contracts/test_rdd.py -v` all pass
- `from econguard.contracts.rdd import RDDContract` works

---

## Issue 2: Add plot() method to ValidationSuiteResult

**Title:** Add `plot()` method to `ValidationSuiteResult` for event-study visualisation

**Labels:** `validator`, `good-first-issue`

**Body:**
After `contract.validate(data)`, the `ValidationSuiteResult` contains event-study
coefficients in `metadata["event_study_coefs"]` from `ParallelTrendsValidator`.
Currently there's no built-in way to visualise them.

**Task:** Add a `plot()` method to `ValidationSuiteResult` in
`src/econguard/contracts/results.py`.

**Spec:**
```python
def plot(
    self,
    *,
    figsize: tuple[float, float] = (10, 5),
    zero_line: bool = True,
    confidence_intervals: bool = True,
    title: str | None = None,
) -> "matplotlib.figure.Figure":
    """
    Plot event-study coefficients from ParallelTrendsValidator results.
    Requires matplotlib (not a core dependency -- import inside method).
    Returns the Figure object for further customisation.
    """
```

**Implementation notes:**
- Import matplotlib inside the method body (not at module level)
- Extract coefficients from `result.metadata["event_study_coefs"]` where
  `result.assumption == Assumption.PARALLEL_TRENDS`
- Plot dots at each relative period, with 95% CIs if SEs are available
- Shade pre-periods in light grey, post-periods in light blue
- Add a vertical dashed line at k=0 (treatment period)
- Return `fig` (don't call `plt.show()` -- let the user control display)

**Tests:** Add to `tests/contracts/test_results.py`. Mock matplotlib to avoid
import requirement in CI: `pytest.importorskip("matplotlib")`.

---

## Issue 3: Add Spanish translation of interpretation strings

**Title:** Internationalise interpretation strings (starting with Spanish)

**Labels:** `good-first-issue`, `documentation`

**Body:**
EconGuard's `interpretation` field in `ValidationResult` and `OsterReport` is
always in English. For researchers working in Spanish-speaking institutions,
a Spanish translation would significantly improve usability.

**Task:** Add a `locale` parameter to `BaseValidator` and sensitivity classes
that controls the language of interpretation strings.

**Spec:**
```python
# In BaseValidator.__init__
def __init__(self, *, locale: str = "en") -> None:
    self.locale = locale

# In _build_result, use locale-aware interpretation strings
# Store translations in src/econguard/i18n/es.py
```

**Files to create:**
- `src/econguard/i18n/__init__.py`
- `src/econguard/i18n/es.py` — Spanish translations dict
  Keys: interpretation template names
  Values: Spanish text strings

**What to translate first:**
1. `ParallelTrendsValidator` interpretation (pass and fail variants)
2. `OsterDelta._interpret()` all four robustness levels
3. Verdict names in `ValidationSuite._render_report()`

**Tests:** Add `tests/validators/test_i18n.py` with at least:
- Spanish interpretation is different from English
- Spanish interpretation contains expected keywords
- Both locales produce valid `ValidationResult` objects
