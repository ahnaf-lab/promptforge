"""Golden-set format: the fixed examples a prompt is scored against.

A golden set is a JSON file holding a list of examples. Each example has:

- ``id``       -- stable string identifier, used in the lineage log later.
- ``inputs``   -- dict of template variables rendered into the prompt.
- ``expected`` -- the reference output a scoring function compares against.
- ``metadata`` -- optional free-form dict (tags, difficulty, notes, ...).

Example file::

    [
      {"id": "greet-1", "inputs": {"name": "Ada"}, "expected": "Hello, Ada!"},
      {"id": "greet-2", "inputs": {"name": "Lin"}, "expected": "Hello, Lin!"}
    ]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GoldenExample:
    id: str
    inputs: dict[str, Any]
    expected: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "GoldenExample":
        try:
            raw_id = data["id"]
            inputs = data["inputs"]
            expected = data["expected"]
        except KeyError as exc:
            raise ValueError(f"golden example is missing required field {exc}") from None

        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError("golden example 'id' must be a non-empty string")
        if not isinstance(inputs, dict):
            raise ValueError(f"golden example '{raw_id}' field 'inputs' must be an object")
        if not isinstance(expected, str):
            raise ValueError(f"golden example '{raw_id}' field 'expected' must be a string")

        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"golden example '{raw_id}' field 'metadata' must be an object")

        return GoldenExample(id=raw_id, inputs=inputs, expected=expected, metadata=metadata)


@dataclass(frozen=True)
class GoldenSet:
    examples: tuple[GoldenExample, ...]

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self):
        return iter(self.examples)

    @staticmethod
    def from_list(items: list[dict[str, Any]]) -> "GoldenSet":
        examples = [GoldenExample.from_dict(item) for item in items]
        seen_ids: set[str] = set()
        for example in examples:
            if example.id in seen_ids:
                raise ValueError(f"duplicate golden example id: '{example.id}'")
            seen_ids.add(example.id)
        return GoldenSet(examples=tuple(examples))

    @staticmethod
    def load(path: str | Path) -> "GoldenSet":
        resolved = Path(path)
        with resolved.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        if not isinstance(data, list):
            raise ValueError(f"golden set file '{resolved}' must contain a JSON array")

        return GoldenSet.from_list(data)
