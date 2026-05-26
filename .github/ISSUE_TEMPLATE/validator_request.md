---
name: Validator Request
about: Request a new assumption validator or improvement to an existing one
title: "[VALIDATOR] "
labels: ["validator", "enhancement"]
assignees: []
---

## What assumption should be tested?
<!-- Describe the causal identification assumption in plain English.
     Example: "Density continuity at the RDD cutoff (McCrary 2008)" -->

## Statistical test specification
<!-- Describe the exact test:
     - Test statistic and its distribution under H0
     - Pass/fail criterion
     - Source paper (must be peer-reviewed) -->

**Reference paper:**
<!-- Full citation: Authors (Year). "Title." Journal, Vol(Issue), pages. -->

## Which contract does this apply to?
- [ ] DiffInDiffContract
- [ ] IVContract
- [ ] RDDContract (Phase 8)
- [ ] SyntheticControlContract (Phase 8)
- [ ] New contract type (describe below)

## Proposed validator signature
```python
class MyNewValidator(BaseValidator):
    assumption = Assumption.???   # which Assumption enum value?

    def __init__(self, *, outcome_var: str, ...) -> None: ...

    def validate(
        self,
        data: pl.DataFrame,
        *,
        significance_level: float,
    ) -> ValidationResult: ...
```

## Analytic test case
<!-- REQUIRED: A test case with a known expected value.
     This is how we verify the implementation is statistically correct. -->

```python
def test_new_validator_analytic():
    # Input: DGP where the expected statistic is analytically known
    # Expected: result.metadata["key"] == 1.234  (to 3dp)
```

## Can you implement this?
- [ ] Yes, I can submit a PR
- [ ] No, but I can provide the statistical specification in detail
