import random

import pytest

from promptforge.golden import GoldenSet
from promptforge.optimizer import optimize
from promptforge.prompt_spec import PromptSpec
from promptforge.provider import FakeLLMProvider, echo_fallback
from promptforge.report import (
    OptimizationReport,
    best_score_by_generation,
    build_report,
    render_optimization_curve_svg,
    render_prompt_diff,
)
from promptforge.scoring import normalized_exact_match


def _golden_set_for(text: str, expected: str) -> GoldenSet:
    return GoldenSet.from_list([{"id": "x", "inputs": {"text": text}, "expected": expected}])


def _run_optimize(**overrides):
    spec = PromptSpec(
        instructions=("Please answer the question.", "You must be brief."),
        task_template="Input: {text}\nOutput:",
    )
    target = spec.with_instructions(tuple(reversed(spec.instructions)))
    golden = _golden_set_for("2+2", target.render(text="2+2"))
    provider = FakeLLMProvider(fallback=echo_fallback)
    kwargs = dict(population_size=3, generations=5, rng=random.Random(2))
    kwargs.update(overrides)
    return optimize(spec, golden, provider, normalized_exact_match, **kwargs)


def test_best_score_by_generation_is_non_decreasing():
    result = _run_optimize()
    points = best_score_by_generation(result.log)

    assert points[0][0] == 0
    assert points[-1][0] == max(c.generation for c in result.log)
    scores = [score for _, score in points]
    assert scores == sorted(scores)
    assert points[-1][1] == result.best.score


def test_best_score_by_generation_rejects_empty_log():
    from promptforge.optimizer import LineageLog

    with pytest.raises(ValueError):
        best_score_by_generation(LineageLog())


def test_render_optimization_curve_svg_is_well_formed_and_scaled():
    result = _run_optimize()
    svg = render_optimization_curve_svg(result.log, width=500, height=300)

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert svg.count("<svg") == 1
    assert svg.count("</svg>") == 1
    assert 'width="500"' in svg
    assert 'height="300"' in svg
    # one circle marker per generation present in the log
    expected_points = len(best_score_by_generation(result.log))
    assert svg.count("<circle") == expected_points


def test_render_optimization_curve_svg_handles_a_single_point():
    spec = PromptSpec(instructions=("Be nice.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)
    result = optimize(spec, golden, provider, normalized_exact_match, generations=0)

    svg = render_optimization_curve_svg(result.log)

    assert svg.count("<circle") == 1
    assert "<svg" in svg


def test_render_prompt_diff_is_empty_when_best_equals_seed():
    spec = PromptSpec(instructions=("Be nice.",), task_template="Input: {text}\nOutput:")
    golden = _golden_set_for("hi", "hi")
    provider = FakeLLMProvider(fallback=echo_fallback)
    result = optimize(spec, golden, provider, normalized_exact_match, generations=0)

    diff = render_prompt_diff(result.log.get(0), result.best)

    assert diff == ""


def test_render_prompt_diff_shows_the_instruction_reorder():
    result = _run_optimize()
    seed = result.log.get(0)

    diff = render_prompt_diff(seed, result.best)

    assert seed.spec.render_text() != result.best.spec.render_text()
    assert diff != ""
    assert diff.startswith("---")
    assert "+++" in diff
    assert any(line.startswith("-") and not line.startswith("---") for line in diff.splitlines())
    assert any(line.startswith("+") and not line.startswith("+++") for line in diff.splitlines())


def test_build_report_bundles_curve_and_diff():
    result = _run_optimize()

    report = build_report(result.log)

    assert isinstance(report, OptimizationReport)
    assert report.curve_svg.startswith("<svg")
    assert report.diff_text == render_prompt_diff(result.log.get(0), result.best)


def test_build_report_rejects_empty_log():
    from promptforge.optimizer import LineageLog

    with pytest.raises(ValueError):
        build_report(LineageLog())


def test_optimization_report_save_writes_both_files(tmp_path):
    result = _run_optimize()
    report = build_report(result.log)

    svg_path, diff_path = report.save(tmp_path / "report")

    assert svg_path.read_text(encoding="utf-8") == report.curve_svg
    assert diff_path.read_text(encoding="utf-8") == report.diff_text
    assert svg_path.name == "optimization_curve.svg"
    assert diff_path.name == "best_vs_seed.diff"
