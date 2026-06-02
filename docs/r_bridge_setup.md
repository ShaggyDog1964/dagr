# DAGger R Bridge Setup Guide

The R bridge enables the full Rambachan-Roth (2023) LP-based identified sets
via the `HonestDiD` R package. This is optional — without the bridge, DAGger
uses the simplified Python-native approximation.

## Requirements

- R ≥ 4.0 (https://www.r-project.org/)
- Python ≥ 3.12 with `dagr-py[r-bridge]` installed
- rpy2 ≥ 3.5 (`pip install 'dagr-py[r-bridge]'`)

## Installation

### Step 1: Install R

**macOS:**
```bash
# Option A: CRAN binary (recommended)
# Download from https://cloud.r-project.org/bin/macosx/

# Option B: Homebrew
brew install --cask r
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install r-base r-base-dev
```

**Windows:** Download from https://cloud.r-project.org/bin/windows/

### Step 2: Install HonestDiD in R

Open an R console and run:
```r
install.packages("HonestDiD")
# Verify:
library(HonestDiD)
```

### Step 3: Install rpy2

```bash
pip install 'dagr-py[r-bridge]'
```

### Step 4: Verify the bridge

```python
from dagr.bridge.r_bridge import _check_r_available
print(_check_r_available())  # True if everything is configured
```

---

## macOS Apple Silicon (M1/M2/M3) Troubleshooting

rpy2 on macOS arm64 has known installation issues. Try these in order:

**Problem:** `R_HOME not found`
```bash
# Find R_HOME:
R RHOME
# Add to your shell profile (.zshrc or .bash_profile):
export R_HOME=$(R RHOME)
export PATH=$PATH:$R_HOME/bin
```

**Problem:** Architecture mismatch (x86_64 vs arm64)
```bash
# Ensure R is native arm64 (not Rosetta):
file $(which R)
# Should show: arm64

# If R is x86_64, reinstall from CRAN arm64 binary:
# https://cloud.r-project.org/bin/macosx/big-sur-arm64/
```

**Problem:** rpy2 build fails with compiler errors
```bash
# Install required build tools:
xcode-select --install
brew install pkg-config
# Then retry:
pip install rpy2 --no-binary rpy2
```

**Problem:** `libR.dylib not found` at runtime
```bash
export DYLD_LIBRARY_PATH=$(R RHOME)/lib:$DYLD_LIBRARY_PATH
# Add this to .zshrc for persistence
```

---

## Graceful Degradation

If R or rpy2 is unavailable, DAGger automatically falls back to the
Python-native Rambachan-Roth approximation with a warning:

```python
import warnings
from dagr import RambachanRothSensitivity

rr = RambachanRothSensitivity(results=results)
with warnings.catch_warnings(record=True) as w:
    report = rr.compute(pre_period_max_abs=0.05, use_r_bridge=True)
    if w:
        print("Fell back to Python-native:", w[0].message)
    print("Method used:", report.method)  # "python_native" or "honestdid_r_bridge"
```

The Python-native approximation is conservative (may have slightly different
breakdown M̄* than the LP bounds). For publication, use the R bridge.
