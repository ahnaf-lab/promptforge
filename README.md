# promptforge

A library that takes a prompt template, a golden eval set, and a scoring
function, then runs an iterative local-search optimizer (mutation + crossover
of instructions and few-shot examples) to produce a measurably better prompt,
with a full lineage log of every candidate and its score. Built for
engineers who need to prove a prompt improved, not just claim it did.

This milestone adds **report output**: `promptforge.report` turns a
finished optimizer run into an optimization-curve SVG (best score by
generation) and a unified diff between the seed prompt and the best
candidate the run found, so a reviewer can see *that* a run improved and
*what specifically changed* without re-reading the raw lineage log.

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

### Mutating a prompt

A plain `PromptTemplate` is just a string, which gives a mutator nothing to
grab onto. `PromptSpec` breaks a prompt into the parts that are actually
worth mutating: a list of instruction clauses, a list of few-shot examples,
and the task line with its placeholders.

```python
import random

from promptforge import (
    FewShotExample,
    PromptSpec,
    crossover,
    reorder_clauses,
    reword_instruction,
    swap_few_shot_example,
)

spec = PromptSpec(
    instructions=("Please answer the question.", "You must be brief."),
    task_template="Input: {text}\nOutput:",
    examples=(
        FewShotExample(input="2+2?", output="4"),
        FewShotExample(input="3+3?", output="6"),
    ),
)

rng = random.Random(0)  # mutators take an explicit Random for reproducible runs
reordered = reorder_clauses(spec, rng)
reworded = reword_instruction(spec, rng)  # "Please" -> "Kindly", etc.
swapped = swap_few_shot_example(spec, rng, pool=[FewShotExample("5+5?", "10")])
child = crossover(reordered, swapped, rng)  # one parent's instructions + the other's examples

print(child.render(text="4+4?"))
```

Every mutator returns a new, independent `PromptSpec` and raises
`MutationError` instead of silently returning an unchanged prompt when it
cannot produce a real change (for example, reordering a single clause, or
rewording a clause with no word in the synonym table). That failure mode
matters for an optimizer: it needs to tell a real mutation apart from a
no-op, not log a false "improvement" of 0.0.

### Running the search loop

`optimize` starts from a seed `PromptSpec`, repeatedly mutates/crosses the
current best candidates, scores each child against the golden set with
`EvalHarness`, and keeps only the top `population_size` candidates for the
next generation. Because a child only survives if it scores at least as
well as something already kept, the best score the run has seen never goes
down from one generation to the next.

```python
import random

from promptforge import (
    FakeLLMProvider,
    GoldenSet,
    PromptSpec,
    normalized_exact_match,
    optimize,
)

seed = PromptSpec(
    instructions=("You must be brief.", "Please answer the question."),
    task_template="Input: {text}\nOutput:",
)

golden = GoldenSet.from_list(
    [{"id": "x", "inputs": {"text": "2+2"}, "expected": "the right answer"}]
)

provider = FakeLLMProvider({"...": "..."})  # a real provider implementation

result = optimize(
    seed,
    golden,
    provider,
    normalized_exact_match,
    population_size=4,
    generations=10,
    rng=random.Random(0),  # explicit Random for a reproducible run
)

print(result.best.score, result.best.spec.render_text())

# Every candidate tried, kept or not, with its score and lineage:
for candidate in result.log:
    print(candidate.id, candidate.generation, candidate.operator, candidate.parent_ids, candidate.score)

# The exact chain of candidates (seed -> ... -> best) that produced the winner:
for candidate in result.log.lineage_of(result.best.id):
    print(candidate.id, candidate.operator, candidate.score)

result.log.save("lineage.json")  # the full log as JSON, for an external report
```

`LineageLog` is append-only: `log.best()` returns the highest-scoring
candidate ever produced, `log.lineage_of(candidate_id)` walks a candidate's
ancestry back to the seed, and `log.to_dicts()` / `log.save(path)` export
every candidate's id, generation, operator, parent ids, score, and rendered
prompt text -- enough to answer "did this prompt actually get better, and
through what series of edits" without re-running anything.

### Connecting a real model

`promptforge.adapters` implements `LLMProvider` for three kinds of real
HTTP endpoint: an OpenAI-compatible chat-completions API, the Anthropic
Messages API, and a local Ollama server. All three are built with
`urllib` from the standard library -- no HTTP client dependency was added
for this -- and every adapter accepts an injectable `transport` callable,
which is how the test suite scripts responses without ever making a
network call.

The easiest way to pick one is `provider_from_config`, which takes a
plain dict (for example, loaded from a JSON config file or assembled from
CLI flags) and builds the matching adapter:

```python
from promptforge import provider_from_config

provider = provider_from_config(
    {
        "type": "anthropic",       # or "openai" / "ollama"
        "model": "<provider-specific model id>",
        "api_key_env": "ANTHROPIC_API_KEY",  # name of an env var, never the key itself
    }
)

text = provider.generate("Say hello in one word.")
```

`api_key_env` names an environment variable to read the key from at
construction time; the key itself is never written into config, logs, or
this repository. Each adapter can also be constructed directly --
`OpenAICompatibleProvider(base_url=..., model=..., api_key=...)`,
`AnthropicProvider(model=..., api_key=...)`,
`OllamaProvider(model=..., base_url=...)` -- when a config dict is
unnecessary overhead. A failed request (a non-2xx status, or a response
body that doesn't match the shape the adapter expects) raises
`ProviderRequestError` instead of returning a blank completion, so a bad
call surfaces as a loud error in an eval run rather than a silent zero
score.

### Generating a report

`promptforge.report.build_report` turns a finished run's `LineageLog` into
two artifacts: an SVG line chart of the best score seen after each
generation, and a unified diff from the seed prompt (generation 0) to the
best candidate the run found.

```python
from promptforge import build_report

report = build_report(result.log)  # result is an OptimizationResult from optimize()

print(report.diff_text)  # unified diff, seed -> best, or "" if nothing changed
svg_path, diff_path = report.save("report")  # writes report/optimization_curve.svg
                                               # and report/best_vs_seed.diff
```

Both artifacts are built from nothing but the standard library: the SVG is
plain XML assembled with string formatting (`render_optimization_curve_svg`),
and the diff is `difflib.unified_diff` over each prompt's rendered text
(`render_prompt_diff`). Neither makes a network call or shells out, so a
report can always be regenerated offline from a saved lineage log.

## What this demonstrates

- **Prompt engineering: iterative local-search optimization.**
  `promptforge/optimizer.py`'s `optimize` runs a hill-climbing search loop
  that mutates/crosses a seed prompt generation by generation, keeping
  only candidates that score at least as well as the ones already kept,
  so the best score a run has seen never regresses.
- **Prompt engineering: automatic optimisation via mutation and
  crossover.** `promptforge/mutation.py` implements the template-aware
  mutators -- `reorder_clauses`, `swap_few_shot_example`,
  `reword_instruction`, and `crossover` -- that `optimizer.py`'s search
  loop uses to produce measurably better prompts from a starting one.
- **Prompt engineering: structured prompt representation.**
  `promptforge/prompt_spec.py`'s `PromptSpec` splits a prompt into
  instruction clauses, few-shot examples, and a task template, so a
  mutator can edit one part (say, instruction order) without disturbing
  the others, then render back down to a plain `PromptTemplate`.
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
- **LLM evaluation: version-history / regression log.**
  `promptforge/optimizer.py`'s `LineageLog` records every candidate an
  optimizer run ever scored -- its generation, the operator and parent
  id(s) that produced it, and its score -- so `log.best()` and
  `log.lineage_of(id)` can prove a prompt improved, and by what path,
  instead of just asserting a final number.
- **Prompt engineering: provider abstraction for testable prompts.**
  `promptforge/provider.py`'s `LLMProvider` keeps every real model call
  behind one interface; `FakeLLMProvider` is a deterministic, dependency-free
  double used by every test in `tests/`, so prompt behavior can be verified
  without a live API call.
- **Prompt engineering: template rendering.** `promptforge/template.py`'s
  `PromptTemplate` renders named variables into prompt text and fails loudly
  on a missing variable, the primitive that mutation/crossover and the
  search loop operate on.
- **Prompt engineering: config-driven real model adapters.**
  `promptforge/adapters.py` implements `LLMProvider` for an
  OpenAI-compatible chat-completions API, the Anthropic Messages API, and
  a local Ollama server, all over `urllib`; `provider_from_config` picks
  and builds one from a plain config dict, so swapping models or vendors
  is a configuration change rather than a code change, and every adapter
  still honors the same `LLMProvider.generate` interface the eval harness
  and optimizer already depend on.
- **LLM evaluation: testable network boundaries.** Every adapter in
  `promptforge/adapters.py` takes an injectable `transport` callable
  instead of calling `urllib` directly, so `tests/test_adapters.py` can
  script exact HTTP responses and assert on the exact request each
  adapter builds -- model, headers, body -- without any live network
  call, keeping the "test against a deterministic double, never a live
  API" rule intact even for real-provider code.
- **LLM evaluation: proving improvement, not asserting it.**
  `promptforge/report.py`'s `build_report` renders a `LineageLog` into an
  optimization-curve SVG (`render_optimization_curve_svg`, best score by
  generation) and a unified diff from the seed prompt to the best
  candidate (`render_prompt_diff`), so a run's claimed improvement is
  something a reviewer can see and check line by line, not just a number
  in a log.

## Status

Built autonomously, milestone by milestone. Each milestone is only kept if
its automated tests pass — this is milestone 5 of 5 (report output). An
LLM-as-judge scorer and a CLI entry point are not implemented.
