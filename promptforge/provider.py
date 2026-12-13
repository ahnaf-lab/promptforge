"""Model provider interface.

Every optimizer step and every eval run talks to a model only through the
:class:`LLMProvider` interface. Real model calls (whatever those look like)
live behind a provider implementation added in a later milestone; tests in
this repository only ever use :class:`FakeLLMProvider`, which is fully
deterministic and makes no network calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping


class LLMProvider(ABC):
    """Abstract interface for anything that turns a prompt string into text."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the model's completion for ``prompt``."""
        raise NotImplementedError


class UnscriptedPromptError(LookupError):
    """Raised by :class:`FakeLLMProvider` when a prompt has no scripted response
    and no fallback was configured, so the test stays deterministic by
    failing loudly instead of guessing."""


class FakeLLMProvider(LLMProvider):
    """Deterministic stand-in for a real model.

    Responses are supplied up front as an exact prompt -> response mapping.
    Calling :meth:`generate` with an unscripted prompt raises
    :class:`UnscriptedPromptError` unless a ``fallback`` callable was given,
    in which case that callable computes the response instead (it must be a
    pure function of the prompt to keep runs reproducible).

    Every call is recorded in :attr:`call_log` so tests can assert on what
    was actually sent to the "model".
    """

    def __init__(
        self,
        responses: Mapping[str, str] | None = None,
        *,
        fallback: Callable[[str], str] | None = None,
    ) -> None:
        self._responses = dict(responses or {})
        self._fallback = fallback
        self.call_log: list[str] = []

    def generate(self, prompt: str) -> str:
        self.call_log.append(prompt)
        if prompt in self._responses:
            return self._responses[prompt]
        if self._fallback is not None:
            return self._fallback(prompt)
        raise UnscriptedPromptError(
            f"FakeLLMProvider has no scripted response for prompt: {prompt!r}"
        )

    @property
    def call_count(self) -> int:
        return len(self.call_log)


def echo_fallback(prompt: str) -> str:
    """A trivial deterministic fallback: return the prompt unchanged."""
    return prompt
