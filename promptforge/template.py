"""Prompt template rendering.

A template is plain text with ``{name}``-style placeholders. Rendering is
just ``str.format_map`` with a stricter error message, so templates stay
ordinary strings that are easy to log, diff, and mutate later.
"""

from __future__ import annotations

from dataclasses import dataclass


class MissingVariableError(KeyError):
    """Raised when a template references a variable not supplied at render time."""


class _StrictDict(dict):
    def __missing__(self, key):
        raise MissingVariableError(key)


@dataclass(frozen=True)
class PromptTemplate:
    """An immutable prompt string with named placeholders.

    Example:
        >>> t = PromptTemplate("Translate '{text}' to {language}.")
        >>> t.render(text="hello", language="French")
        "Translate 'hello' to French."
    """

    text: str

    def variables(self) -> set[str]:
        import string

        formatter = string.Formatter()
        return {
            field_name
            for _, field_name, _, _ in formatter.parse(self.text)
            if field_name
        }

    def render(self, **variables: object) -> str:
        try:
            return self.text.format_map(_StrictDict(variables))
        except MissingVariableError as exc:
            missing = exc.args[0]
            raise MissingVariableError(
                f"template is missing a value for variable '{missing}'"
            ) from None
