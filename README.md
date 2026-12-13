# promptforge

A library that takes a prompt template, a golden eval set, and a scoring
function, then runs an iterative local-search optimizer (mutation + crossover
of instructions and few-shot examples) to produce a measurably better prompt,
with a full lineage log of every candidate and its score. Built for
engineers who need to prove a prompt improved, not just claim it did.

This milestone builds the **eval harness**: the golden-set format, the
scoring-function interface, and a deterministic fake model provider that
later milestones (mutation, crossover, lineage logging) will run against.

## Install

```bash
git clone <this-repo>
cd promptforge
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

No third-party dependencies are required — everything is built on the
Python standard library, which keeps the dependency surface at zero and
means there is nothing to typosquat or go stale.

## Usage

```python
from promptforge import (
    EvalHarness,
    FakeLLMProvider,
    GoldenSet,
    PromptTemplate,
    exact_match,
)

template = PromptTemplate("Greet {name} politely.")

golden = GoldenSet.from_list(
    [
        {"id": "ada", "inputs": {"name": "Ada"}, "expected": "Hello, Ada!"},
        {"id": "lin", "inputs": {"name": "Lin"}, "expected": "Hello, Lin!"},
    ]
)

# A deterministic stand-in for a real model: scripted responses only,
# so eval runs are fully reproducible and need no network access.
provider = FakeLLMProvider(
    {
        "Greet Ada politely.": "Hello, Ada!",
        "Greet Lin politely.": "Hello, Lin!",
    }
)

harness = EvalHarness(template, provider, exact_match)
report = harness.run(golden)

print(report.mean_score)  # 1.0
for result in report.results:
    print(result.example_id, result.score, result.actual)
```

Golden sets can also be loaded from a JSON file with `GoldenSet.load(path)`.
See `promptforge/golden.py` for the exact file format.

Any callable with the signature `(expected: str, actual: str) -> float` is a
valid scoring function; `promptforge.scoring` ships `exact_match`,
`normalized_exact_match`, `contains`, and `token_overlap` as reference
implementations.

## What this demonstrates

- **LLM evaluation: eval harnesses, metrics.** `promptforge/golden.py`
  defines the golden-set format (`GoldenSet`, `GoldenExample`), and
  `promptforge/harness.py`'s `EvalHarness.run` renders each example, calls
  the model, scores the output, and aggregates results into an
  `EvalReport` with a `mean_score` metric.
- **LLM evaluation: pluggable scoring / judge functions.**
  `promptforge/scoring.py` defines the `ScoringFunction` interface and
  several concrete scorers (`exact_match`, `normalized_exact_match`,
  `contains`, `token_overlap`) that later milestones can swap for an
  LLM-as-judge implementation without changing the harness.
- **Prompt engineering: provider abstraction for testable prompts.**
  `promptforge/provider.py`'s `LLMProvider` keeps every real model call
  behind one interface; `FakeLLMProvider` is a deterministic, dependency-free
  double used by every test in `tests/`, so prompt behavior can be verified
  without a live API call.
- **Prompt engineering: template rendering.** `promptforge/template.py`'s
  `PromptTemplate` renders named variables into prompt text and fails loudly
  on a missing variable, the primitive that mutation/crossover (a later
  milestone) will operate on.

## Status

Built autonomously, milestone by milestone. Each milestone is only kept if
its automated tests pass — this is milestone 1 of 5 (eval harness); prompt
mutation, crossover, and the lineage log are not implemented yet.
