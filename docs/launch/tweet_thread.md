# Tweet Thread (5 tweets)

## Tweet 1 (hook)
Shipping EconGuard today.

Your AI agent runs DiD, IV, and RDD with perfect syntax.
It never tests whether parallel trends hold.

That's not an LLM limitation. It's an architectural failure.

EconGuard fixes it with Identification Contracts.

thread

## Tweet 2 (the problem)
When you ask an AI to "run a DiD analysis," it:
- Writes syntactically correct code
- Returns a coefficient table with stars
- Clusters standard errors

But never:
- Tests for pre-trends
- Checks for anticipation effects
- Validates the instrument

The output LOOKS like science. It isn't.

## Tweet 3 (the solution)
EconGuard introduces Identification Contracts:

A typed, machine-executable pre-registration of your causal strategy.

You cannot call an estimator without first running the validation battery.

```python
contract = DiffInDiffContract(...)
preflight = contract.validate(data)
preflight.assert_valid()  # raises IdentificationError if INVALID
```

It's pytest for causal inference.

## Tweet 4 (the demo)
The killer demo:

1. AI produces a "significant" employment effect of minimum wages
2. EconGuard runs the preflight: pre-trend F-test FAILS
3. Rambachan-Roth bounds show the CI crosses zero at M-bar = 0.38
4. Corrected analysis on clean data: VALID verdict

notebooks/01_the_llm_got_it_wrong.ipynb

## Tweet 5 (CTA)
EconGuard ships with:
- Olea-Pflueger effective F (not the naive Staiger-Stock)
- Rambachan-Roth honest sensitivity (Python-native)
- Oster delta tested to 3dp against analytic reference
- MCP server: 4 tools for LLM agent pipelines
- SHA-256 signed audit ledger

pip install econguard
github.com/your-org/econguard

PRs welcome. Especially new validators with cited source papers.
