"""Scoring-function interface and a few reference implementations.

A scoring function has the signature::

    (expected: str, actual: str) -> float

and must return a value in ``[0.0, 1.0]`` where higher is better. Any
callable with this signature satisfies :class:`ScoringFunction` -- it is a
structural protocol, not a base class to subclass.
"""

from __future__ import annotations

from typing import Protocol


class ScoringFunction(Protocol):
    def __call__(self, expected: str, actual: str) -> float:
        ...


def exact_match(expected: str, actual: str) -> float:
    """1.0 if the strings are identical, else 0.0."""
    return 1.0 if expected == actual else 0.0


def normalized_exact_match(expected: str, actual: str) -> float:
    """Like :func:`exact_match`, but ignores case, leading/trailing
    whitespace, and repeated internal whitespace."""
    return 1.0 if _normalize(expected) == _normalize(actual) else 0.0


def contains(expected: str, actual: str) -> float:
    """1.0 if ``expected`` appears anywhere inside ``actual`` (case-insensitive)."""
    return 1.0 if expected.strip().lower() in actual.lower() else 0.0


def token_overlap(expected: str, actual: str) -> float:
    """Jaccard similarity between the whitespace-token sets of both strings.

    A crude stand-in for semantic similarity that needs no external model,
    useful when outputs may be phrased differently but should share content.
    """
    expected_tokens = set(_normalize(expected).split())
    actual_tokens = set(_normalize(actual).split())
    if not expected_tokens and not actual_tokens:
        return 1.0
    if not expected_tokens or not actual_tokens:
        return 0.0
    intersection = expected_tokens & actual_tokens
    union = expected_tokens | actual_tokens
    return len(intersection) / len(union)


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())
