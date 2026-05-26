---
name: New Identification Design
about: Request support for a new causal identification design (RDD, Synthetic Control, Matching, etc.)
title: "[DESIGN] "
labels: ["contracts", "enhancement"]
assignees: []
---

## Design type
<!-- Which causal design? RDD / Synthetic Control / Matching / Double ML / other -->

## Estimand
<!-- ATT / ATE / LATE / CATE / other -->

## Required assumptions
<!-- List the identifying assumptions that must hold for this design.
     For each assumption, indicate whether it is testable from data. -->

| Assumption | Testable? | Proposed test |
|---|---|---|
| | | |

## Proposed contract schema
```python
class NewContract(IdentificationContract):
    _strategy = IdentificationStrategy.???
    # What fields are needed?
    # running_var: str         (for RDD)
    # cutoff: float            (for RDD)
    # donor_units: list[str]   (for Synthetic Control)
    # match_vars: tuple[str]   (for Matching)
```

## Analogous existing contract
<!-- Which existing contract is most similar? DiffInDiffContract / IVContract -->

## References
<!-- Primary identification paper (e.g., Calonico et al. 2014 for RDD) -->
<!-- Sensitivity paper (e.g., Cattaneo et al. 2018 for RDD robustness) -->
