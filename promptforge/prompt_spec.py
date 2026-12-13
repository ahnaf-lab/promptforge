"""Structured prompt representation that mutators can edit piece by piece.

A :class:`~promptforge.template.PromptTemplate` is just a string, which is
fine for rendering but useless for mutation -- there is no notion of "the
second instruction" or "the few-shot block" to swap or reorder. :class:`PromptSpec`
breaks a prompt into the three parts an instruction-tuned prompt actually
has: a list of instruction clauses, a list of few-shot example pairs, and
the task line carrying the template's ``{variable}`` placeholders. Every
mutator in :mod:`promptforge.mutation` targets exactly one of these parts
without touching the others.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from promptforge.template import PromptTemplate


@dataclass(frozen=True)
class FewShotExample:
    """One demonstration pair shown to the model before the real task."""

    input: str
    output: str

    def render(self) -> str:
        return f"Input: {self.input}\nOutput: {self.output}"


@dataclass(frozen=True)
class PromptSpec:
    """A prompt broken into instructions, few-shot examples, and a task line.

    Rendering concatenates, in order: each instruction clause (one per
    line), the rendered few-shot block (if any examples are present), and
    the task line. The task line uses the same ``{variable}`` placeholder
    syntax as :class:`~promptforge.template.PromptTemplate`, so a spec can
    always be converted to a plain template for the eval harness to run.
    """

    instructions: tuple[str, ...]
    task_template: str
    examples: tuple[FewShotExample, ...] = field(default_factory=tuple)

    def render_text(self) -> str:
        parts = list(self.instructions)
        if self.examples:
            parts.append("\n\n".join(example.render() for example in self.examples))
        parts.append(self.task_template)
        return "\n\n".join(parts)

    def to_template(self) -> PromptTemplate:
        return PromptTemplate(self.render_text())

    def render(self, **variables: object) -> str:
        return self.to_template().render(**variables)

    def with_instructions(self, instructions: tuple[str, ...]) -> "PromptSpec":
        return PromptSpec(
            instructions=instructions,
            task_template=self.task_template,
            examples=self.examples,
        )

    def with_examples(self, examples: tuple[FewShotExample, ...]) -> "PromptSpec":
        return PromptSpec(
            instructions=self.instructions,
            task_template=self.task_template,
            examples=examples,
        )
