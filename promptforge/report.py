"""Human-readable report output: an optimization curve and a seed/best diff.

:class:`~promptforge.optimizer.LineageLog` proves a prompt improved, but a
raw list of scored candidates is not something to hand a reviewer. This
module turns a finished run into two artifacts people actually read: an SVG
line chart of the best score seen generation by generation, and a unified
diff between the seed prompt (generation 0) and the best candidate the run
found. Both are built with nothing but the standard library -- the SVG is
plain XML text assembled with string formatting, and the diff is
:mod:`difflib` -- so this module adds no new dependency and no network call.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

from promptforge.optimizer import Candidate, LineageLog


def best_score_by_generation(log: LineageLog) -> list[tuple[int, float]]:
    """Running best score after each generation, oldest generation first.

    For each generation present in ``log``, this takes the highest score
    any candidate in that generation achieved, then folds it into the
    running maximum across all generations so far. The result is
    monotonically non-decreasing by construction -- it mirrors the
    elitist guarantee :func:`~promptforge.optimizer.optimize` already
    makes, just expressed per generation instead of per candidate.
    """
    candidates = list(log)
    if not candidates:
        raise ValueError("lineage log is empty")

    generations = sorted({c.generation for c in candidates})
    points: list[tuple[int, float]] = []
    running_best = float("-inf")
    for generation in generations:
        gen_best = max(c.score for c in candidates if c.generation == generation)
        running_best = max(running_best, gen_best)
        points.append((generation, running_best))
    return points


def render_optimization_curve_svg(
    log: LineageLog, *, width: int = 640, height: int = 360
) -> str:
    """Render the best-score-by-generation curve as a standalone SVG document."""
    points = best_score_by_generation(log)
    generations = [g for g, _ in points]
    scores = [s for _, s in points]

    margin_left, margin_right = 56, 20
    margin_top, margin_bottom = 28, 40
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    min_gen, max_gen = min(generations), max(generations)
    min_score, max_score = min(scores), max(scores)
    gen_span = (max_gen - min_gen) or 1
    score_span = (max_score - min_score) or 1.0

    def x_of(gen: int) -> float:
        return margin_left + (gen - min_gen) / gen_span * plot_w

    def y_of(score: float) -> float:
        return margin_top + (1 - (score - min_score) / score_span) * plot_h

    plotted = [(x_of(g), y_of(s)) for g, s in points]
    polyline_points = " ".join(f"{x:.2f},{y:.2f}" for x, y in plotted)
    circles = "\n".join(
        f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="#1f6feb" />'
        for x, y in plotted
    )

    tick_count = 4
    grid_lines = []
    y_labels = []
    for i in range(tick_count + 1):
        frac = i / tick_count
        score = min_score + frac * score_span
        y = margin_top + (1 - frac) * plot_h
        grid_lines.append(
            f'  <line x1="{margin_left:.2f}" y1="{y:.2f}" '
            f'x2="{width - margin_right:.2f}" y2="{y:.2f}" '
            'stroke="#e1e4e8" stroke-width="1" />'
        )
        y_labels.append(
            f'  <text x="{margin_left - 8:.2f}" y="{y + 4:.2f}" font-size="11" '
            f'text-anchor="end" fill="#444">{score:.3f}</text>'
        )

    x_labels = "\n".join(
        f'  <text x="{x_of(g):.2f}" y="{height - margin_bottom + 16:.2f}" '
        f'font-size="11" text-anchor="middle" fill="#444">{g}</text>'
        for g in generations
    )

    axes = (
        f'  <line x1="{margin_left:.2f}" y1="{margin_top:.2f}" '
        f'x2="{margin_left:.2f}" y2="{height - margin_bottom:.2f}" '
        'stroke="#333" stroke-width="1" />\n'
        f'  <line x1="{margin_left:.2f}" y1="{height - margin_bottom:.2f}" '
        f'x2="{width - margin_right:.2f}" y2="{height - margin_bottom:.2f}" '
        'stroke="#333" stroke-width="1" />'
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Best score by generation" font-family="sans-serif">\n'
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" />\n'
        f'  <text x="{width / 2:.2f}" y="18" font-size="13" text-anchor="middle" '
        'fill="#111">Best score by generation</text>\n'
        + "\n".join(grid_lines)
        + "\n"
        + "\n".join(y_labels)
        + "\n"
        + axes
        + "\n"
        + x_labels
        + "\n"
        f'  <polyline points="{polyline_points}" fill="none" '
        'stroke="#1f6feb" stroke-width="2" />\n'
        + circles
        + "\n"
        f'  <text x="{width / 2:.2f}" y="{height - 6:.2f}" font-size="11" '
        'text-anchor="middle" fill="#444">generation</text>\n'
        "</svg>\n"
    )


def render_prompt_diff(seed: Candidate, best: Candidate) -> str:
    """Unified diff from the seed candidate's rendered prompt to the best one's.

    An empty string means the best candidate the run found is textually
    identical to the seed -- the search never produced a change worth
    keeping, which is itself a useful (if unflattering) thing for a report
    to say plainly.
    """
    seed_lines = seed.spec.render_text().splitlines(keepends=True)
    best_lines = best.spec.render_text().splitlines(keepends=True)
    diff = difflib.unified_diff(
        seed_lines,
        best_lines,
        fromfile=f"generation_{seed.generation}_{seed.operator}_score_{seed.score:.4f}",
        tofile=f"generation_{best.generation}_{best.operator}_score_{best.score:.4f}",
    )
    return "".join(diff)


@dataclass(frozen=True)
class OptimizationReport:
    """The two report artifacts for one optimizer run: a chart and a diff."""

    curve_svg: str
    diff_text: str

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Write both artifacts into ``directory``, creating it if needed.

        Returns the paths written, in the order (svg, diff).
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        svg_path = directory / "optimization_curve.svg"
        diff_path = directory / "best_vs_seed.diff"
        svg_path.write_text(self.curve_svg, encoding="utf-8")
        diff_path.write_text(self.diff_text, encoding="utf-8")
        return svg_path, diff_path


def build_report(log: LineageLog) -> OptimizationReport:
    """Build the optimization-curve SVG and the generation-0-to-best diff.

    ``log`` must contain candidate id ``0`` -- the seed, scored before
    generation 1 began -- which is exactly what
    :func:`~promptforge.optimizer.optimize` always produces.
    """
    if len(log) == 0:
        raise ValueError("lineage log is empty")
    seed = log.get(0)
    best = log.best()
    return OptimizationReport(
        curve_svg=render_optimization_curve_svg(log),
        diff_text=render_prompt_diff(seed, best),
    )
