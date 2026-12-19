"""A per-call ``timeout`` in options is refused loudly, never silently dropped.

Timeouts are set on the client/provider; a per-call timeout is not supported (it can be added later
without breaking anyone).
"""
from __future__ import annotations

import pytest

from llmkit import LLMKitRequestError, Message, Role

MSGS = [Message(Role.USER, "hi")]
OPTS = {"timeout": 5}


def test_validator_refuses_timeout():
    from llmkit.option_types import validate_option_types

    for provider in ("openai", "anthropic", "gemini", "ollama"):
        with pytest.raises(LLMKitRequestError, match="timeout"):
            validate_option_types(provider, OPTS)


def test_openai_builder():
    from llmkit.providers.openai.convert import _build_payload

    with pytest.raises(LLMKitRequestError, match="timeout"):
        _build_payload("gpt-5-mini", MSGS, stream=False, options=OPTS)


def test_anthropic_builder():
    from llmkit.providers.anthropic.convert import _build_chat_payload

    with pytest.raises(LLMKitRequestError, match="timeout"):
        _build_chat_payload("claude-sonnet-4-5", MSGS, options=OPTS)


def test_gemini_builder():
    from llmkit.providers.gemini.convert import _build_chat_payload

    with pytest.raises(LLMKitRequestError, match="timeout"):
        _build_chat_payload("gemini-3.5-flash", MSGS, options=OPTS)


def test_ollama_builder():
    from llmkit.providers.ollama.payload import _build_chat_payload

    with pytest.raises(LLMKitRequestError, match="timeout"):
        _build_chat_payload("qwen3.8", MSGS, stream=False, options=OPTS)


def test_the_message_names_the_cure():
    from llmkit.option_types import validate_option_types

    with pytest.raises(LLMKitRequestError, match="client|provider"):
        validate_option_types("openai", OPTS)
