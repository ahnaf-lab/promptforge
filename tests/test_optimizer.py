import random

import pytest

from promptforge.golden import GoldenSet
from promptforge.optimizer import LineageLog, optimize
from promptforge.prompt_spec import FewShotExample, PromptSpec
from promptforge.provider import FakeLLMProvider, echo_fallback
from promptforge.scoring import normalized_exact_match


def _golden_set_for(text: str, expected: str) -> GoldenSet:
    return GoldenSet.from_list([{"id": "x", "inputs": {"text": text}, "expected": expected}])


def test_optimize_rejects_invalid_population_size():
    spec = PromptSpec(instructions=("Only one.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)
    with pytest.raises(ValueError):
        optimize(spec, golden, provider, normalized_exact_match, population_size=0)


def test_optimize_rejects_negative_generations():
    spec = PromptSpec(instructions=("Only one.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)
    with pytest.raises(ValueError):
        optimize(spec, golden, provider, normalized_exact_match, generations=-1)


def test_optimize_zero_generations_returns_seed_as_best():
    spec = PromptSpec(instructions=("Be nice.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "whatever")
    provider = FakeLLMProvider(fallback=echo_fallback)
    result = optimize(spec, golden, provider, normalized_exact_match, generations=0)

    assert len(result.log) == 1
    assert result.best.id == 0
    assert result.best.operator == "seed"
    assert result.best.parent_ids == ()


def test_optimize_finds_the_correct_clause_order():
    # The fake provider echoes whatever prompt it is given, and scoring
    # compares that echo against a target string that is the *correctly
    # ordered* prompt. A seed with the clauses swapped scores 0.0; the
    # single possible 2-clause reorder scores 1.0, so a successful search
    # must discover that exact candidate.
    target = PromptSpec(
        instructions=("Please answer the question.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
    )
    seed = target.with_instructions(tuple(reversed(target.instructions)))
    assert seed.instructions != target.instructions

    expected_text = target.render(text="2+2")
    golden = _golden_set_for("2+2", expected_text)
    provider = FakeLLMProvider(fallback=echo_fallback)

    result = optimize(
        seed,
        golden,
        provider,
        normalized_exact_match,
        population_size=3,
        generations=6,
        rng=random.Random(7),
    )

    assert result.best.score == 1.0
    assert result.best.spec.instructions == target.instructions


def test_optimize_best_score_is_never_worse_than_seed():
    spec = PromptSpec(
        instructions=("Please answer.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
        examples=(FewShotExample(input="1+1?", output="2"),),
    )
    golden = _golden_set_for("2+2", "irrelevant target text")
    provider = FakeLLMProvider(fallback=echo_fallback)

    result = optimize(
        spec,
        golden,
        provider,
        normalized_exact_match,
        few_shot_pool=[FewShotExample(input="9+9?", output="18")],
        population_size=3,
        generations=4,
        rng=random.Random(3),
    )

    seed_candidate = result.log.get(0)
    assert result.best.score >= seed_candidate.score


def test_optimize_is_deterministic_for_a_given_seed():
    spec = PromptSpec(
        instructions=("Please answer.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
    )
    golden = _golden_set_for("2+2", "irrelevant target text")

    def run():
        provider = FakeLLMProvider(fallback=echo_fallback)
        return optimize(
            spec,
            golden,
            provider,
            normalized_exact_match,
            population_size=3,
            generations=4,
            rng=random.Random(11),
        )

    first = run()
    second = run()

    assert len(first.log) == len(second.log)
    assert first.best.score == second.best.score
    assert first.best.spec == second.best.spec


def test_lineage_log_lineage_of_starts_at_seed_and_ends_at_target():
    spec = PromptSpec(
        instructions=("Please answer.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
    )
    golden = _golden_set_for("2+2", "irrelevant target text")
    provider = FakeLLMProvider(fallback=echo_fallback)

    result = optimize(
        spec,
        golden,
        provider,
        normalized_exact_match,
        population_size=3,
        generations=4,
        rng=random.Random(5),
    )

    chain = result.log.lineage_of(result.best.id)
    assert chain[0].id == 0
    assert chain[0].operator == "seed"
    assert chain[-1].id == result.best.id


def test_lineage_log_get_raises_for_unknown_id():
    log = LineageLog()
    with pytest.raises(KeyError):
        log.get(999)


def test_lineage_log_to_dicts_contains_expected_fields():
    spec = PromptSpec(instructions=("Be nice.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)

    result = optimize(spec, golden, provider, normalized_exact_match, generations=0)
    dicts = result.log.to_dicts()

    assert len(dicts) == 1
    entry = dicts[0]
    assert entry["id"] == 0
    assert entry["operator"] == "seed"
    assert entry["parent_ids"] == []
    assert "score" in entry and "prompt_text" in entry


def test_lineage_log_save_writes_json(tmp_path):
    spec = PromptSpec(instructions=("Be nice.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)

    result = optimize(spec, golden, provider, normalized_exact_match, generations=0)
    out = tmp_path / "lineage.json"
    result.log.save(out)

    import json

    data = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert data[0]["id"] == 0
