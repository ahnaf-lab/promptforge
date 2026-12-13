import unittest

from promptforge.scoring import (
    contains,
    exact_match,
    normalized_exact_match,
    token_overlap,
)


class ScoringTests(unittest.TestCase):
    def test_exact_match_true(self):
        self.assertEqual(exact_match("hello", "hello"), 1.0)

    def test_exact_match_false(self):
        self.assertEqual(exact_match("hello", "Hello"), 0.0)

    def test_normalized_exact_match_ignores_case_and_whitespace(self):
        self.assertEqual(normalized_exact_match("  Hello  World ", "hello world"), 1.0)

    def test_normalized_exact_match_false_on_different_content(self):
        self.assertEqual(normalized_exact_match("hello", "goodbye"), 0.0)

    def test_contains_true(self):
        self.assertEqual(contains("Paris", "The capital of France is Paris."), 1.0)

    def test_contains_false(self):
        self.assertEqual(contains("Paris", "The capital of France is Lyon."), 0.0)

    def test_token_overlap_identical(self):
        self.assertEqual(token_overlap("the cat sat", "the cat sat"), 1.0)

    def test_token_overlap_partial(self):
        score = token_overlap("the cat sat on the mat", "the cat sat on the rug")
        self.assertTrue(0.0 < score < 1.0)

    def test_token_overlap_disjoint(self):
        self.assertEqual(token_overlap("apple", "orange"), 0.0)


if __name__ == "__main__":
    unittest.main()
