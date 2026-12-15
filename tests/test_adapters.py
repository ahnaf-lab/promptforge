import json
import unittest

from promptforge.adapters import (
    AnthropicProvider,
    HTTPRequest,
    HTTPResponse,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderRequestError,
    UnknownProviderError,
    provider_from_config,
)


class FakeTransport:
    """Records every request it was given and returns scripted responses in
    order, so adapter tests never touch the network."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests: list[HTTPRequest] = []

    def __call__(self, request: HTTPRequest) -> HTTPResponse:
        self.requests.append(request)
        return self._responses.pop(0)


def json_response(status: int, payload) -> HTTPResponse:
    return HTTPResponse(status=status, body=json.dumps(payload).encode("utf-8"))


class OpenAICompatibleProviderTests(unittest.TestCase):
    def test_sends_chat_completions_request_and_extracts_text(self):
        transport = FakeTransport(
            [json_response(200, {"choices": [{"message": {"content": "hi there"}}]})]
        )
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="secret-key",
            transport=transport,
        )

        result = provider.generate("say hi")

        self.assertEqual(result, "hi there")
        self.assertEqual(len(transport.requests), 1)
        sent = transport.requests[0]
        self.assertEqual(sent.url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(sent.headers["Authorization"], "Bearer secret-key")
        body = json.loads(sent.body)
        self.assertEqual(body["model"], "gpt-test")
        self.assertEqual(body["messages"], [{"role": "user", "content": "say hi"}])

    def test_error_status_raises_provider_request_error(self):
        transport = FakeTransport([HTTPResponse(status=401, body=b"unauthorized")])
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com", model="gpt-test", transport=transport
        )
        with self.assertRaises(ProviderRequestError):
            provider.generate("hello")

    def test_unexpected_response_shape_raises_provider_request_error(self):
        transport = FakeTransport([json_response(200, {"unexpected": "shape"})])
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com", model="gpt-test", transport=transport
        )
        with self.assertRaises(ProviderRequestError):
            provider.generate("hello")


class AnthropicProviderTests(unittest.TestCase):
    def test_sends_messages_request_and_extracts_text(self):
        transport = FakeTransport(
            [json_response(200, {"content": [{"type": "text", "text": "hi there"}]})]
        )
        provider = AnthropicProvider(
            model="anthropic-test-model", api_key="secret-key", transport=transport
        )

        result = provider.generate("say hi")

        self.assertEqual(result, "hi there")
        sent = transport.requests[0]
        self.assertEqual(sent.url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(sent.headers["x-api-key"], "secret-key")
        self.assertIn("anthropic-version", sent.headers)
        body = json.loads(sent.body)
        self.assertEqual(body["model"], "anthropic-test-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "say hi"}])

    def test_concatenates_multiple_text_blocks(self):
        transport = FakeTransport(
            [
                json_response(
                    200,
                    {
                        "content": [
                            {"type": "text", "text": "part one "},
                            {"type": "text", "text": "part two"},
                        ]
                    },
                )
            ]
        )
        provider = AnthropicProvider(model="anthropic-test-model", transport=transport)

        self.assertEqual(provider.generate("x"), "part one part two")


class OllamaProviderTests(unittest.TestCase):
    def test_sends_generate_request_and_extracts_text(self):
        transport = FakeTransport([json_response(200, {"response": "local reply"})])
        provider = OllamaProvider(model="llama-test", transport=transport)

        result = provider.generate("say hi")

        self.assertEqual(result, "local reply")
        sent = transport.requests[0]
        self.assertEqual(sent.url, "http://localhost:11434/api/generate")
        body = json.loads(sent.body)
        self.assertEqual(body["model"], "llama-test")
        self.assertEqual(body["prompt"], "say hi")
        self.assertFalse(body["stream"])

    def test_custom_base_url_is_respected(self):
        transport = FakeTransport([json_response(200, {"response": "ok"})])
        provider = OllamaProvider(
            model="llama-test", base_url="http://gpu-box:11434/", transport=transport
        )

        provider.generate("x")

        self.assertEqual(transport.requests[0].url, "http://gpu-box:11434/api/generate")


class ProviderFromConfigTests(unittest.TestCase):
    def test_builds_openai_compatible_provider(self):
        transport = FakeTransport(
            [json_response(200, {"choices": [{"message": {"content": "ok"}}]})]
        )
        provider = provider_from_config(
            {"type": "openai", "base_url": "https://api.example.com", "model": "gpt-test"},
            transport=transport,
        )

        self.assertIsInstance(provider, OpenAICompatibleProvider)
        self.assertEqual(provider.generate("hi"), "ok")

    def test_reads_api_key_from_named_env_var_not_from_config(self):
        import os

        os.environ["PROMPTFORGE_TEST_KEY"] = "env-secret"
        try:
            transport = FakeTransport(
                [json_response(200, {"choices": [{"message": {"content": "ok"}}]})]
            )
            config = {
                "type": "openai",
                "base_url": "https://api.example.com",
                "model": "gpt-test",
                "api_key_env": "PROMPTFORGE_TEST_KEY",
            }
            provider = provider_from_config(config, transport=transport)
            provider.generate("hi")

            sent = transport.requests[0]
            self.assertEqual(sent.headers["Authorization"], "Bearer env-secret")
            self.assertNotIn("api_key", config)
            self.assertNotIn("env-secret", json.dumps(config))
        finally:
            del os.environ["PROMPTFORGE_TEST_KEY"]

    def test_unknown_provider_type_raises(self):
        with self.assertRaises(UnknownProviderError):
            provider_from_config({"type": "not-a-real-provider", "model": "x"})

    def test_config_dict_is_not_mutated(self):
        config = {"type": "ollama", "model": "llama-test"}
        transport = FakeTransport([json_response(200, {"response": "ok"})])
        provider_from_config(config, transport=transport)
        self.assertEqual(config, {"type": "ollama", "model": "llama-test"})


if __name__ == "__main__":
    unittest.main()
