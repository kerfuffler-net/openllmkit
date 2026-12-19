"""Option-type validation at the adapter seam.

A downstream finding: INI/config readers pass options as
strings by construction (``max_tokens: "8192"``); Ollama silently
tolerated it and Anthropic's strict API 400'd from the server.
Ruled: adapter-side type validation, fail loud with a
fix-it message, no coercion -- and Ollama raises uniformly too
(silent tolerance is the same seam bug wearing a friendlier
mask). These tests pin the contract per provider, sync and
async, and the no-coercion doctrine.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio

import pytest

from llmkit.errors import LLMKitRequestError
from llmkit.messages import Message
from llmkit.option_types import NUMERIC_OPTION_KEYS, validate_option_types

_MESSAGES = [Message(role="user", content="hi")]


def _providers():
    from llmkit.providers.anthropic.provider import AnthropicProvider
    from llmkit.providers.gemini import GeminiProvider
    from llmkit.providers.ollama.provider import OllamaProvider
    from llmkit.providers.openai.provider import OpenAIProvider
    return [
        ("anthropic", AnthropicProvider(api_key="test-key")),
        ("openai", OpenAIProvider(api_key="test-key")),
        ("ollama", OllamaProvider(base_url="http://x:11434")),
        ("gemini", GeminiProvider(api_key="test-key")),
    ]


@pytest.mark.parametrize(("key", "declared"), sorted(NUMERIC_OPTION_KEYS.items()))
def test_string_value_fails_loud(key, declared):
    """The original bug: a config-file string where a number is
    declared. Every known numeric knob, fail loud with the fix-it
    message naming key, declared type, and actual type."""
    with pytest.raises(LLMKitRequestError, match=key) as exc:
        validate_option_types("anthropic", {key: "1"})
    msg = str(exc.value)
    assert declared in msg
    assert "str" in msg
    assert "numeric values" in msg


def test_bool_rejected_despite_int_subclass():
    """``temperature=true`` is a config-file dialect, not a number.
    bool is an int subclass in Python -- reject it explicitly."""
    with pytest.raises(LLMKitRequestError, match="bool"):
        validate_option_types("ollama", {"temperature": True})


def test_int_accepted_for_float_declared():
    """``temperature=1`` is as valid as ``temperature=1.0`` -- the
    bug class is non-numbers, not numeric-subtype pedantry."""
    validate_option_types("openai", {"temperature": 1})
    validate_option_types("openai", {"top_p": 0})


def test_unknown_keys_are_not_this_seams_business():
    """Each adapter fail-louds unknown options in its own
    vocabulary; the shared check is only the numeric set. An
    unknown key passes through here untouched."""
    validate_option_types("gemini", {"some_future_knob": "whatever"})


def test_none_options_passes():
    validate_option_types("anthropic", None)


@pytest.mark.parametrize(("key", "provider"), [
    ("max_tokens", "anthropic"),
    ("max_tokens", "openai"),
    ("num_predict", "ollama"),
    ("max_tokens", "gemini"),
])
def test_per_provider_payload_path_fails_loud(key, provider):
    """End-to-end per provider: the string-typed option raises
    LLMKitRequestError at the adapter (payload build),
    before any HTTP I/O -- for all four providers, including
    Ollama (the silent tolerator before this fix)."""
    _, prov = next((k, p) for k, p in _providers() if k == provider)
    with pytest.raises(LLMKitRequestError, match=key):
        prov.complete(CompletionRequest("some/model", _MESSAGES, options={key: "8192"}))


@pytest.mark.parametrize("key", ["max_tokens", "temperature"])
def test_per_provider_streaming_path_fails_loud(key):
    """The streaming pair goes through the same payload builder
    (the single choke point); the gate raises on the preflight
    (under the generator, before first __anext__ for async)."""
    _, prov = next((k, p) for k, p in _providers() if k == "anthropic")
    with pytest.raises(LLMKitRequestError, match=key):
        list(prov.complete_stream(
            CompletionRequest("claude-sonnet-4-5-20250929", _MESSAGES, options={key: "8192"}),
        ))
    with pytest.raises(LLMKitRequestError, match=key):
        gen = prov.acomplete_stream(
            CompletionRequest("claude-sonnet-4-5-20250929", _MESSAGES, options={key: "8192"}),
        )
        asyncio.run(gen.__anext__())


def test_no_coercion_doctrine():
    """The error is the fix; the value is never repaired. A
    coerced value hides the caller's bug until a stricter
    provider rejects something subtler."""
    with pytest.raises(LLMKitRequestError):
        validate_option_types("ollama", {"num_ctx": "4096"})
    # And a second call still raises -- nothing was repaired,
    # coerced, or cached along the way.
    with pytest.raises(LLMKitRequestError):
        validate_option_types("ollama", {"num_ctx": "4096"})