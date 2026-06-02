## Quick Install

EconGuard is installed from source (not yet on PyPI).

### Prerequisites
- Python >= 3.12
- uv (recommended): https://docs.astral.sh/uv/

### Commands

```bash
# Core install
uv sync

# With causal estimators (pyfixest, linearmodels, doubleml)
uv sync --extra estimators

# With R bridge (requires R + rpy2)
uv sync --extra r-bridge

# Full dev install
uv sync --extra estimators --extra r-bridge --extra dev

# pip fallback (from repo root)
pip install -e ".[estimators,r-bridge]"  # installs as dagr-py locally
```

### Notes
- `rpy2` installation may fail if R is not installed locally — this is expected. The `r-bridge` extra is optional.

### Note on naming
`pip install dagr-py` → `import dagr as dg`  (Pillow/PIL pattern)

### ❌ DO NOT run
```bash
pip install dagr          # unrelated package (DeviantArt Gallery Ripper)
pip install econguard     # internal package name, not on PyPI
```
