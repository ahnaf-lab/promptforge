import random

import pytest

from promptforge.mutation import (
    MutationError,
    crossover,
    reorder_clauses,
    reword_instruction,
    swap_few_shot_example,
)
from promptforge.prompt_spec import FewShotExample, PromptSpec


def _spec(**overrides) -> PromptSpec:
    defaults = dict(
        instructions=("Please answer the question.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
        examples=(
            FewShotExample(input="2+2?", output="4"),
            FewShotExample(input="3+3?", output="6"),
        ),
    )
    defaults.update(overrides)
    return PromptSpec(**defaults)


# --- reorder_clauses ---------------------------------------------------


def test_reorder_clauses_changes_order_but_keeps_same_set():
    spec = _spec()
    rng = random.Random(0)
    mutated = reorder_clauses(spec, rng)
    assert mutated.instructions != spec.instructions
    assert set(mutated.instructions) == set(spec.instructions)
    assert mutated.task_template == spec.task_template
    assert mutated.examples == spec.examples


def test_reorder_clauses_is_deterministic_for_a_given_seed():
    spec = _spec()
    a = reorder_clauses(spec, random.Random(42))
    b = reorder_clauses(spec, random.Random(42))
    assert a.instructions == b.instructions


def test_reorder_clauses_rejects_single_distinct_instruction():
    spec = _spec(instructions=("Only one clause.",))
    with pytest.raises(MutationError):
        reorder_clauses(spec, random.Random(0))


def test_reorder_clauses_rejects_all_identical_instructions():
    spec = _spec(instructions=("Same.", "Same.", "Same."))
    with pytest.raises(MutationError):
        reorder_clauses(spec, random.Random(0))


# --- swap_few_shot_example ----------------------------------------------


def test_swap_few_shot_example_replaces_one_example_from_pool():
    spec = _spec()
    pool = [FewShotExample(input="5+5?", output="10")]
    rng = random.Random(1)
    mutated = swap_few_shot_example(spec, rng, pool)
    assert len(mutated.examples) == len(spec.examples)
    assert mutated.examples != spec.examples
    assert pool[0] in mutated.examples
    assert mutated.instructions == spec.instructions


def test_swap_few_shot_example_requires_existing_examples():
    spec = _spec(examples=())
    pool = [FewShotExample(input="5+5?", output="10")]
    with pytest.raises(MutationError):
        swap_few_shot_example(spec, random.Random(0), pool)


def test_swap_few_shot_example_requires_novel_pool_candidates():
    spec = _spec()
    pool = list(spec.examples)
    with pytest.raises(MutationError):
        swap_few_shot_example(spec, random.Random(0), pool)


# --- reword_instruction ---------------------------------------------------


def test_reword_instruction_substitutes_a_known_synonym():
    spec = _spec()
    mutated = reword_instruction(spec, random.Random(2))
    assert mutated.instructions != spec.instructions
    changed = [
        (original, new)
        for original, new in zip(spec.instructions, mutated.instructions)
        if original != new
    ]
    assert len(changed) == 1
    original, new = changed[0]
    assert len(new.split()) == len(original.split())


def test_reword_instruction_preserves_capitalization():
    spec = _spec(instructions=("Please be kind.",))
    mutated = reword_instruction(spec, random.Random(0))
    assert mutated.instructions[0].startswith("Kindly")


def test_reword_instruction_raises_when_no_synonym_matches():
    spec = _spec(instructions=("Do the thing quickly.",))
    with pytest.raises(MutationError):
        reword_instruction(spec, random.Random(0))


def test_reword_instruction_accepts_custom_synonym_table():
    spec = _spec(instructions=("Translate the text.",))
    mutated = reword_instruction(
        spec, random.Random(0), synonyms={"translate": ("convert",)}
    )
    assert mutated.instructions[0] == "Convert the text."


# --- crossover -------------------------------------------------------------


def test_crossover_combines_instructions_and_examples_from_different_parents():
    parent_a = _spec(
        instructions=("A1.", "A2."),
        examples=(FewShotExample(input="a", output="A"),),
    )
    parent_b = _spec(
        instructions=("B1.", "B2."),
        examples=(FewShotExample(input="b", output="B"),),
    )
    child = crossover(parent_a, parent_b, random.Random(0))
    assert child.instructions in (parent_a.instructions, parent_b.instructions)
    assert child.examples in (parent_a.examples, parent_b.examples)
    took_a_instructions = child.instructions == parent_a.instructions
    took_a_examples = child.examples == parent_a.examples
    assert took_a_instructions != took_a_examples


def test_crossover_rejects_parents_with_different_task_templates():
    parent_a = _spec(task_template="Input: {text}\nOutput:")
    parent_b = _spec(task_template="Q: {text}\nA:")
    with pytest.raises(MutationError):
        crossover(parent_a, parent_b, random.Random(0))


def test_crossover_is_deterministic_for_a_given_seed():
    parent_a = _spec(instructions=("A1.", "A2."))
    parent_b = _spec(instructions=("B1.", "B2."))
    first = crossover(parent_a, parent_b, random.Random(7))
    second = crossover(parent_a, parent_b, random.Random(7))
    assert first.instructions == second.instructions
    assert first.examples == second.examples
