"""Template-aware mutation and crossover operators for :class:`PromptSpec`.

Each mutator takes a :class:`~promptforge.prompt_spec.PromptSpec` and a
seeded :class:`random.Random` and returns a *new* spec; specs are
immutable, so a mutation never touches its parent, which keeps the lineage
log a later milestone builds trustworthy -- every candidate is a distinct
object with its own history. A mutator raises :class:`MutationError` when it
cannot produce a change (e.g. reordering a single clause), so an optimizer
can tell a real mutation apart from a silent no-op.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from promptforge.prompt_spec import FewShotExample, PromptSpec

# A small, fixed synonym table used by reword_instruction. Kept local and
# deterministic (no network or model call) so mutation stays reproducible
# under a seeded Random; a later milestone may add an LLM-as-judge rewriter
# behind the same signature.
_DEFAULT_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "please": ("kindly",),
    "must": ("has to", "is required to"),
    "should": ("ought to",),
    "answer": ("respond", "reply"),
    "explain": ("describe", "clarify"),
    "briefly": ("concisely", "succinctly"),
    "always": ("without exception",),
    "never": ("under no circumstances",),
    "summarize": ("condense", "recap"),
    "list": ("enumerate",),
}

_PUNCTUATION = ".,!?;:\"'"


class MutationError(ValueError):
    """Raised when a mutator cannot be applied to the given spec."""


def reorder_clauses(spec: PromptSpec, rng: random.Random) -> PromptSpec:
    """Shuffle the order of the instruction clauses.

    Raises :class:`MutationError` if the instructions contain fewer than
    two distinct clauses, since no permutation of such a list is actually
    different from the original.
    """
    if len(set(spec.instructions)) < 2:
        raise MutationError("need at least two distinct instructions to reorder")
    shuffled = list(spec.instructions)
    while tuple(shuffled) == spec.instructions:
        rng.shuffle(shuffled)
    return spec.with_instructions(tuple(shuffled))


def swap_few_shot_example(
    spec: PromptSpec, rng: random.Random, pool: Sequence[FewShotExample]
) -> PromptSpec:
    """Replace one existing few-shot example with one drawn from ``pool``.

    ``pool`` is the set of candidate examples available to swap in (for
    example, the rest of the golden set). Only examples not already present
    in the spec are eligible, so a successful swap always changes the
    few-shot block.
    """
    if not spec.examples:
        raise MutationError("spec has no few-shot examples to swap")
    candidates = [example for example in pool if example not in spec.examples]
    if not candidates:
        raise MutationError("pool has no replacement examples not already in spec")
    index = rng.randrange(len(spec.examples))
    replacement = rng.choice(candidates)
    examples = list(spec.examples)
    examples[index] = replacement
    return spec.with_examples(tuple(examples))


def reword_instruction(
    spec: PromptSpec,
    rng: random.Random,
    synonyms: Mapping[str, tuple[str, ...]] | None = None,
) -> PromptSpec:
    """Replace one word in one instruction clause with a synonym.

    Only clauses containing a word present in ``synonyms`` (case
    insensitive) are eligible. Raises :class:`MutationError` if none
    qualify, so callers can detect a no-op mutation attempt instead of
    silently getting back an unchanged spec.
    """
    table = synonyms if synonyms is not None else _DEFAULT_SYNONYMS
    eligible = [
        (index, candidates)
        for index, clause in enumerate(spec.instructions)
        if (candidates := _synonym_candidates(clause, table))
    ]
    if not eligible:
        raise MutationError("no instruction contains a word with a known synonym")

    index, candidates = rng.choice(eligible)
    position, original_word, options = rng.choice(candidates)
    replacement = _match_case(original_word, rng.choice(options)) + _trailing_punctuation(
        original_word
    )

    words = spec.instructions[index].split()
    words[position] = replacement
    instructions = list(spec.instructions)
    instructions[index] = " ".join(words)
    return spec.with_instructions(tuple(instructions))


def crossover(parent_a: PromptSpec, parent_b: PromptSpec, rng: random.Random) -> PromptSpec:
    """Combine one parent's instructions with the other's few-shot examples.

    Both parents must share the same task template: crossover recombines
    *how the model is instructed*, not *what task it performs*. The child
    takes instructions from one randomly chosen parent and examples from
    the other, so it always differs from both parents whenever the two
    parents' instructions and examples differ.
    """
    if parent_a.task_template != parent_b.task_template:
        raise MutationError("crossover requires parents with the same task template")

    instruction_source, example_source = (
        (parent_a, parent_b) if rng.random() < 0.5 else (parent_b, parent_a)
    )
    return PromptSpec(
        instructions=instruction_source.instructions,
        task_template=instruction_source.task_template,
        examples=example_source.examples,
    )


def _synonym_candidates(
    clause: str, table: Mapping[str, tuple[str, ...]]
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Positions in ``clause`` whose word has an entry in ``table``."""
    candidates = []
    for position, word in enumerate(clause.split()):
        bare = word.strip(_PUNCTUATION).lower()
        if bare in table:
            candidates.append((position, word, table[bare]))
    return candidates


def _trailing_punctuation(word: str) -> str:
    bare = word.rstrip(_PUNCTUATION)
    return word[len(bare) :]


def _match_case(original: str, replacement: str) -> str:
    bare_original = original.strip(_PUNCTUATION)
    if bare_original.isupper():
        return replacement.upper()
    if bare_original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement
