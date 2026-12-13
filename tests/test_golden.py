import json
import tempfile
import unittest
from pathlib import Path

from promptforge.golden import GoldenSet


class GoldenSetTests(unittest.TestCase):
    def test_from_list_parses_examples(self):
        golden = GoldenSet.from_list(
            [
                {"id": "a", "inputs": {"name": "Ada"}, "expected": "Hello, Ada!"},
                {"id": "b", "inputs": {"name": "Lin"}, "expected": "Hello, Lin!"},
            ]
        )
        self.assertEqual(len(golden), 2)
        self.assertEqual(golden.examples[0].id, "a")
        self.assertEqual(golden.examples[0].inputs, {"name": "Ada"})

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            GoldenSet.from_list(
                [
                    {"id": "dup", "inputs": {}, "expected": "x"},
                    {"id": "dup", "inputs": {}, "expected": "y"},
                ]
            )

    def test_missing_required_field_rejected(self):
        with self.assertRaises(ValueError):
            GoldenSet.from_list([{"id": "a", "inputs": {}}])

    def test_load_reads_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(
                json.dumps([{"id": "a", "inputs": {}, "expected": "ok"}]),
                encoding="utf-8",
            )
            golden = GoldenSet.load(path)
            self.assertEqual(len(golden), 1)
            self.assertEqual(golden.examples[0].expected, "ok")

    def test_load_rejects_non_array_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps({"id": "a"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                GoldenSet.load(path)


if __name__ == "__main__":
    unittest.main()
