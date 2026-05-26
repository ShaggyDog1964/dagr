# HN Post: "Show HN: EconGuard — LLM agents don't validate causal assumptions. This does."

**Title:**
Show HN: EconGuard — LLM agents don't validate causal assumptions. This does.

**Body:**
When you ask an AI agent to run a DiD analysis, it produces a coefficient table
with significance stars. What it doesn't do: test for parallel trends, check for
anticipation effects, or verify that your instrument has a strong first stage.
The output looks like science. It isn't.

EconGuard introduces Identification Contracts — Pydantic v2 models that fully
specify a causal identification strategy before any data is touched. You cannot
call an estimator without first passing validation. The contract battery runs
econometrically correct tests: TWFE event-study pre-trend F-tests, Olea-Pflueger
effective F for weak instruments, Rambachan-Roth honest sensitivity bounds.

The killer demo: notebooks/01_the_llm_got_it_wrong.ipynb walks through an AI
producing a "significant" DiD result on data with a diverging pre-trend. EconGuard
catches it, quantifies the bias with RR bounds, then runs the corrected analysis.

Stack: Python 3.12+, Pydantic v2, polars, statsmodels. MCP server exposes
4 tools so LLM agents can call EconGuard natively. ~325 tests, mypy strict,
Oster delta verified to 3 decimal places against analytic reference.

GitHub: https://github.com/your-org/econguard
PyPI: pip install econguard

Happy to answer questions about the econometrics or the architecture.

**Tags:** python, econometrics, causal-inference, ai, llm
