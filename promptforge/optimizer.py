"""Local-search optimizer: hill-climbing with mutation and crossover.

This is the piece the earlier milestones were built for: :mod:`promptforge.mutation`
supplies the moves, :mod:`promptforge.harness` supplies the score for a move, and
:func:`optimize` ties them into a search loop that starts from a seed
:class:`~promptforge.prompt_spec.PromptSpec` and tries to find a better-scoring
one. The search is elitist (parents only lose their spot in the population to a
child that scores at least as well), so the best score the log has ever seen
never goes down from one generation to the next. Every candidate the loop ever
produces -- kept or discarded -- is appended to a :class:`LineageLog`, so a run
can always answer "where did the best prompt come from, and by how much did it
beat what came before."
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from promptforge.golden import GoldenSet
from promptforge.harness import EvalHarness
from promptforge.mutation import (
    MutationError,
    crossover,
    reorder_clauses,
    reword_instruction,
    swap_few_shot_example,
)
from promptforge.prompt_spec import FewShotExample, PromptSpec
from promptforge.provider import LLMProvider
from promptforge.scoring import ScoringFunction

_MUTATORS = {
    "reorder_clauses": lambda spec, rng, pool: reorder_clauses(spec, rng),
    "reword_instruction": lambda spec, rng, pool: reword_instruction(spec, rng),
    "swap_few_shot_example": lambda spec, rng, pool: swap_few_shot_example(
        spec, rng, pool
    ),
}


@dataclass(frozen=True)
class Candidate:
    """One prompt variant the search loop produced and scored.

    ``parent_ids`` is empty for the seed, a single id for a mutation, and a
    pair of ids for a crossover child -- enough to reconstruct exactly how
    any candidate came to exist.
    """

    id: int
    generation: int
    spec: PromptSpec
    score: float
    operator: str
    parent_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "generation": self.generation,
            "operator": self.operator,
            "parent_ids": list(self.parent_ids),
            "score": self.score,
            "prompt_text": self.spec.render_text(),
        }


class LineageLog:
    """Append-only record of every candidate an optimizer run has produced."""

    def __init__(self) -> None:
        self._candidates: list[Candidate] = []

    def record(self, candidate: Candidate) -> None:
        self._candidates.append(candidate)

    def __len__(self) -> int:
        return len(self._candidates)

    def __iter__(self):
        return iter(self._candidates)

    def get(self, candidate_id: int) -> Candidate:
        for candidate in self._candidates:
            if candidate.id == candidate_id:
                return candidate
        raise KeyError(f"no candidate with id {candidate_id}")

    def best(self) -> Candidate:
        if not self._candidates:
            raise ValueError("lineage log is empty")
        return max(self._candidates, key=lambda c: c.score)

    def lineage_of(self, candidate_id: int) -> list[Candidate]:
        """Ancestry of ``candidate_id``, oldest ancestor first, ending with it.

        Follows the first parent only, so a crossover child's chain shows
        one side of its ancestry; the full parent set for any step is still
        available via that candidate's ``parent_ids``.
        """
        chain = []
        current = self.get(candidate_id)
        while True:
            chain.append(current)
            if not current.parent_ids:
                break
            current = self.get(current.parent_ids[0])
        chain.reverse()
        return chain

    def to_dicts(self) -> list[dict[str, object]]:
        return [candidate.to_dict() for candidate in self._candidates]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dicts(), indent=2), encoding="utf-8")


@dataclass(frozen=True)
class OptimizationResult:
    best: Candidate
    log: LineageLog


def optimize(
    seed: PromptSpec,
    golden_set: GoldenSet,
    provider: LLMProvider,
    scoring_fn: ScoringFunction,
    *,
    few_shot_pool: Sequence[FewShotExample] = (),
    population_size: int = 4,
    generations: int = 5,
    rng: random.Random | None = None,
) -> OptimizationResult:
    """Hill-climb ``seed`` via mutation and crossover, scored on ``golden_set``.

    Each generation draws a random parent from the current population,
    applies a randomly chosen operator (reorder, reword, few-shot swap, or
    crossover with another population member) to produce a child, and
    scores the child with an :class:`~promptforge.harness.EvalHarness`. The
    next generation's population is the top ``population_size`` candidates
    among the current population plus its children, so a child only
    survives if it scores at least as well as something already kept --
    the search never moves to a worse population.

    Every candidate scored along the way, kept or not, is appended to the
    returned :class:`LineageLog` in the order it was produced. Candidate
    id ``0`` is always ``seed`` itself, scored once before generation 1
    begins.

    Raises :class:`ValueError` if ``population_size`` < 1 or ``generations``
    < 0.
    """
    if population_size < 1:
        raise ValueError("population_size must be at least 1")
    if generations < 0:
        raise ValueError("generations must be non-negative")

    rng = rng if rng is not None else random.Random()
    log = LineageLog()
    next_id = 0

    def evaluate(spec: PromptSpec) -> float:
        harness = EvalHarness(spec.to_template(), provider, scoring_fn)
        return harness.run(golden_set).mean_score

    seed_candidate = Candidate(
        id=next_id, generation=0, spec=seed, score=evaluate(seed), operator="seed"
    )
    next_id += 1
    log.record(seed_candidate)
    population = [seed_candidate]

    for generation in range(1, generations + 1):
        children: list[Candidate] = []
        max_attempts = population_size * 4
        attempts = 0
        while len(children) < population_size and attempts < max_attempts:
            attempts += 1
            parent = rng.choice(population)
            try:
                child_spec, operator, parent_ids = _apply_random_operator(
                    parent, population, rng, few_shot_pool
                )
            except MutationError:
                continue
            candidate = Candidate(
                id=next_id,
                generation=generation,
                spec=child_spec,
                score=evaluate(child_spec),
                operator=operator,
                parent_ids=parent_ids,
            )
            next_id += 1
            log.record(candidate)
            children.append(candidate)

        survivors = population + children
        survivors.sort(key=lambda c: c.score, reverse=True)
        population = survivors[:population_size]

    return OptimizationResult(best=log.best(), log=log)


def _apply_random_operator(
    parent: Candidate,
    population: Sequence[Candidate],
    rng: random.Random,
    few_shot_pool: Sequence[FewShotExample],
) -> tuple[PromptSpec, str, tuple[int, ...]]:
    """Try mutation/crossover operators in random order until one succeeds.

    Raises :class:`MutationError` if every available operator rejects this
    parent (for example, a single-clause spec offered only to
    ``reorder_clauses``), so the caller can try a different parent instead
    of silently logging a no-op.
    """
    operator_names = ["reorder_clauses", "reword_instruction"]
    if few_shot_pool:
        operator_names.append("swap_few_shot_example")
    other_parents = [c for c in population if c.id != parent.id]
    if other_parents:
        operator_names.append("crossover")
    rng.shuffle(operator_names)

    for name in operator_names:
        try:
            if name == "crossover":
                other = rng.choice(other_parents)
                child_spec = crossover(parent.spec, other.spec, rng)
                return child_spec, name, (parent.id, other.id)
            child_spec = _MUTATORS[name](parent.spec, rng, few_shot_pool)
            return child_spec, name, (parent.id,)
        except MutationError:
            continue
    raise MutationError("no operator produced a valid child for this parent")
