import unittest

from promptforge.provider import FakeLLMProvider, UnscriptedPromptError, echo_fallback


class FakeLLMProviderTests(unittest.TestCase):
    def test_returns_scripted_response(self):
        provider = FakeLLMProvider({"ping": "pong"})
        self.assertEqual(provider.generate("ping"), "pong")

    def test_same_prompt_is_deterministic_across_calls(self):
        provider = FakeLLMProvider({"ping": "pong"})
        first = provider.generate("ping")
        second = provider.generate("ping")
        self.assertEqual(first, second)

    def test_unscripted_prompt_raises_without_fallback(self):
        provider = FakeLLMProvider({"ping": "pong"})
        with self.assertRaises(UnscriptedPromptError):
            provider.generate("unknown prompt")

    def test_fallback_is_used_for_unscripted_prompts(self):
        provider = FakeLLMProvider({}, fallback=echo_fallback)
        self.assertEqual(provider.generate("hello"), "hello")

    def test_call_log_records_every_prompt_in_order(self):
        provider = FakeLLMProvider({"a": "1", "b": "2"})
        provider.generate("a")
        provider.generate("b")
        self.assertEqual(provider.call_log, ["a", "b"])
        self.assertEqual(provider.call_count, 2)


if __name__ == "__main__":
    unittest.main()
