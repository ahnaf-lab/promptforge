import unittest

from promptforge.golden import GoldenSet
from promptforge.harness import EvalHarness
from promptforge.provider import FakeLLMProvider
from promptforge.scoring import exact_match
from promptforge.template import PromptTemplate


class EvalHarnessTests(unittest.TestCase):
    def setUp(self):
        self.template = PromptTemplate("Greet {name}.")
        self.golden = GoldenSet.from_list(
            [
                {"id": "a", "inputs": {"name": "Ada"}, "expected": "Hello, Ada!"},
                {"id": "b", "inputs": {"name": "Lin"}, "expected": "Hello, Lin!"},
            ]
        )

    def test_run_scores_every_example(self):
        provider = FakeLLMProvider(
            {
                "Greet Ada.": "Hello, Ada!",
                "Greet Lin.": "Hello, Lin!",
            }
        )
        harness = EvalHarness(self.template, provider, exact_match)
        report = harness.run(self.golden)

        self.assertEqual(len(report), 2)
        self.assertEqual(report.mean_score, 1.0)
        self.assertEqual(report.results[0].example_id, "a")
        self.assertEqual(report.results[0].prompt, "Greet Ada.")

    def test_mean_score_reflects_partial_correctness(self):
        provider = FakeLLMProvider(
            {
                "Greet Ada.": "Hello, Ada!",
                "Greet Lin.": "wrong",
            }
        )
        harness = EvalHarness(self.template, provider, exact_match)
        report = harness.run(self.golden)

        self.assertEqual(report.mean_score, 0.5)

    def test_mean_score_zero_on_empty_golden_set(self):
        harness = EvalHarness(self.template, FakeLLMProvider({}), exact_match)
        report = harness.run(GoldenSet.from_list([]))
        self.assertEqual(report.mean_score, 0.0)
        self.assertEqual(len(report), 0)

    def test_run_calls_provider_once_per_example(self):
        provider = FakeLLMProvider(
            {"Greet Ada.": "Hello, Ada!", "Greet Lin.": "Hello, Lin!"}
        )
        harness = EvalHarness(self.template, provider, exact_match)
        harness.run(self.golden)
        self.assertEqual(provider.call_count, 2)


if __name__ == "__main__":
    unittest.main()
