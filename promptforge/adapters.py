"""Real model adapters behind the :class:`~promptforge.provider.LLMProvider`
interface.

Each adapter turns provider-specific configuration (a base URL, a model
name, and an API key read from an *environment variable*, never written to
a file) into an HTTP POST against that provider's completion endpoint, and
turns that provider's particular JSON response shape back into plain text.
All HTTP traffic goes through an injectable ``transport`` callable so tests
can script a response without ever touching the network; the default
transport (:func:`urllib_transport`) is the only thing in this module that
performs a real request, and it does so with the standard library only.

:func:`provider_from_config` builds any of these adapters from a plain
config dict (for example, loaded from a JSON file or built from CLI flags),
so switching providers is a data change, not a code change.
"""

from __future__ import annotations

import functools
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .provider import LLMProvider

__all__ = [
    "HTTPRequest",
    "HTTPResponse",
    "Transport",
    "urllib_transport",
    "ProviderRequestError",
    "UnknownProviderError",
    "HTTPJSONProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "OllamaProvider",
    "provider_from_config",
]


@dataclass(frozen=True)
class HTTPRequest:
    """A fully-built HTTP POST request, ready for a transport to send."""

    url: str
    headers: dict[str, str]
    body: bytes


@dataclass(frozen=True)
class HTTPResponse:
    """The result of sending an :class:`HTTPRequest`."""

    status: int
    body: bytes


Transport = Callable[[HTTPRequest], HTTPResponse]


def urllib_transport(request: HTTPRequest, *, timeout: float = 30.0) -> HTTPResponse:
    """Send ``request`` for real over HTTP(S) using only the standard library."""
    raw = urllib.request.Request(
        request.url, data=request.body, headers=request.headers, method="POST"
    )
    try:
        with urllib.request.urlopen(raw, timeout=timeout) as resp:
            return HTTPResponse(status=resp.status, body=resp.read())
    except urllib.error.HTTPError as exc:
        return HTTPResponse(status=exc.code, body=exc.read())


class ProviderRequestError(RuntimeError):
    """Raised when a provider adapter gets back an error status or a
    response shape it does not recognize."""


class UnknownProviderError(ValueError):
    """Raised by :func:`provider_from_config` for an unregistered provider type."""


class HTTPJSONProvider(LLMProvider):
    """Base class for adapters that POST a JSON body and parse a JSON reply.

    A concrete adapter only has to describe its own wire format: how to
    turn a prompt into that provider's request body
    (:meth:`_build_request_body`) and how to pull the completion text back
    out of that provider's response (:meth:`_extract_text`). Everything
    else -- building the request, dispatching it through the transport,
    and turning a bad status or an unexpected shape into
    :class:`ProviderRequestError` -- lives here once.
    """

    def __init__(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        model: str,
        transport: Transport = urllib_transport,
        timeout: float = 30.0,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        self._url = url
        self._headers = dict(headers)
        self._model = model
        self._timeout = timeout
        self._extra_params = dict(extra_params or {})
        if transport is urllib_transport:
            transport = functools.partial(urllib_transport, timeout=timeout)
        self._transport = transport

    def generate(self, prompt: str) -> str:
        body = json.dumps(self._build_request_body(prompt)).encode("utf-8")
        request = HTTPRequest(url=self._url, headers=self._headers, body=body)
        response = self._transport(request)
        if response.status >= 400:
            raise ProviderRequestError(
                f"{type(self).__name__} request to {self._url} failed with "
                f"status {response.status}: {response.body!r}"
            )
        try:
            payload = json.loads(response.body)
        except json.JSONDecodeError as exc:
            raise ProviderRequestError(
                f"{type(self).__name__} returned a non-JSON response: {response.body!r}"
            ) from exc
        return self._extract_text(payload)

    def _build_request_body(self, prompt: str) -> dict[str, Any]:
        raise NotImplementedError

    def _extract_text(self, payload: Any) -> str:
        raise NotImplementedError


class OpenAICompatibleProvider(HTTPJSONProvider):
    """Adapter for the OpenAI chat-completions wire format, which is also
    served unmodified by most "OpenAI-compatible" providers (self-hosted
    gateways, other vendors' compatibility endpoints) -- only ``base_url``
    and ``model`` need to change to point at one of those instead."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        transport: Transport = urllib_transport,
        timeout: float = 30.0,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        super().__init__(
            url=base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            model=model,
            transport=transport,
            timeout=timeout,
            extra_params=extra_params,
        )

    def _build_request_body(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            **self._extra_params,
        }

    def _extract_text(self, payload: Any) -> str:
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderRequestError(
                f"Unexpected OpenAI-compatible response shape: {payload!r}"
            ) from exc


class AnthropicProvider(HTTPJSONProvider):
    """Adapter for the Anthropic Messages API wire format."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        api_version: str = "2023-06-01",
        max_tokens: int = 1024,
        transport: Transport = urllib_transport,
        timeout: float = 30.0,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        headers = {"Content-Type": "application/json", "anthropic-version": api_version}
        if api_key:
            headers["x-api-key"] = api_key
        self._max_tokens = max_tokens
        super().__init__(
            url=base_url.rstrip("/") + "/v1/messages",
            headers=headers,
            model=model,
            transport=transport,
            timeout=timeout,
            extra_params=extra_params,
        )

    def _build_request_body(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            **self._extra_params,
        }

    def _extract_text(self, payload: Any) -> str:
        try:
            blocks = payload["content"]
            return "".join(
                block["text"] for block in blocks if block.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderRequestError(
                f"Unexpected Anthropic response shape: {payload!r}"
            ) from exc


class OllamaProvider(HTTPJSONProvider):
    """Adapter for a local or remote Ollama server's generate endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:11434",
        transport: Transport = urllib_transport,
        timeout: float = 30.0,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            url=base_url.rstrip("/") + "/api/generate",
            headers={"Content-Type": "application/json"},
            model=model,
            transport=transport,
            timeout=timeout,
            extra_params=extra_params,
        )

    def _build_request_body(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            **self._extra_params,
        }

    def _extract_text(self, payload: Any) -> str:
        try:
            return payload["response"]
        except (KeyError, TypeError) as exc:
            raise ProviderRequestError(
                f"Unexpected Ollama response shape: {payload!r}"
            ) from exc


_REGISTRY: dict[str, type[HTTPJSONProvider]] = {
    "openai": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


def provider_from_config(
    config: Mapping[str, Any], *, transport: Transport = urllib_transport
) -> LLMProvider:
    """Build a provider adapter from a plain config dict.

    Expected shape::

        {
            "type": "openai" | "anthropic" | "ollama",
            "model": "...",
            "base_url": "...",       # optional, provider-specific default
            "api_key_env": "...",    # optional: NAME of an env var holding
                                      # the key -- the key itself never lives
                                      # in config or on disk
            ...                      # any other field the adapter accepts
        }

    ``config`` is never mutated; a copy is used to build the adapter.
    """
    settings = dict(config)
    provider_type = settings.pop("type", None)
    try:
        provider_cls = _REGISTRY[provider_type]
    except KeyError as exc:
        raise UnknownProviderError(
            f"Unknown provider type {provider_type!r}; expected one of "
            f"{sorted(_REGISTRY)}"
        ) from exc

    api_key_env = settings.pop("api_key_env", None)
    if api_key_env is not None:
        settings["api_key"] = os.environ.get(api_key_env)

    settings.setdefault("transport", transport)
    return provider_cls(**settings)
