"""The eval harness: render prompts, call the provider, score the results.

This ties together :mod:`promptforge.template`, :mod:`promptforge.golden`,
:mod:`promptforge.provider`, and :mod:`promptforge.scoring` into the single
operation a prompt optimizer needs: "run this prompt over the golden set and
tell me how good it is." Later milestones add mutation/crossover on top of
this; they always go through the same :class:`EvalHarness.run`.
"""

from __future__ import annotations

from dataclasses import dataclass

from promptforge.golden import GoldenSet
from promptforge.provider import LLMProvider
from promptforge.scoring import ScoringFunction
from promptforge.template import PromptTemplate


@dataclass(frozen=True)
class ExampleResult:
    example_id: str
    prompt: str
    expected: str
    actual: str
    score: float


@dataclass(frozen=True)
class EvalReport:
    results: tuple[ExampleResult, ...]

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    def __len__(self) -> int:
        return len(self.results)


class EvalHarness:
    """Runs a prompt template over a golden set and scores every example."""

    def __init__(
        self,
        template: PromptTemplate,
        provider: LLMProvider,
        scoring_fn: ScoringFunction,
    ) -> None:
        self.template = template
        self.provider = provider
        self.scoring_fn = scoring_fn

    def run(self, golden_set: GoldenSet) -> EvalReport:
        results = []
        for example in golden_set:
            prompt = self.template.render(**example.inputs)
            actual = self.provider.generate(prompt)
            score = self.scoring_fn(example.expected, actual)
            results.append(
                ExampleResult(
                    example_id=example.id,
                    prompt=prompt,
                    expected=example.expected,
                    actual=actual,
                    score=score,
                )
            )
        return EvalReport(results=tuple(results))
