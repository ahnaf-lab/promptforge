# promptforge

A library that takes a prompt template, a golden eval set, and a scoring
function, then runs an iterative local-search optimizer (mutation + crossover
of instructions and few-shot examples) to produce a measurably better prompt,
with a full lineage log of every candidate and its score. Built for
engineers who need to prove a prompt improved, not just claim it did.

This milestone adds the **search loop**: a hill-climbing optimizer that
drives the mutation engine from milestone 2 over a seed prompt, scoring
every candidate with the eval harness from milestone 1, and keeping a full
version-history log of every candidate it tried, its score, and the
operator and parent(s) that produced it.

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

## Status

Built autonomously, milestone by milestone. Each milestone is only kept if
its automated tests pass — this is milestone 3 of 5 (search loop); an
LLM-as-judge scorer and a CLI entry point are not implemented yet.
