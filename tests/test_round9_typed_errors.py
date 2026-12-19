"""Raw Python exceptions must not escape the
LLMKitError hierarchy callers are documented to catch; each raises a typed llmkit error."""
from __future__ import annotations

import json
import sys

import pytest

from llmkit import LLMKitConfigurationError, LLMKitError, LLMKitNotSupportedError


def test_default_fetch_model_info_raises_not_supported():
    from llmkit.provider import LLMProvider
    from llmkit.providers.mock import MockLLMProvider

    with pytest.raises(LLMKitNotSupportedError) as e:
        LLMProvider.fetch_model_info(MockLLMProvider(), "x")
    assert isinstance(e.value, LLMKitError) and e.value.capability


def test_ollama_show_concurrency_below_one_is_a_configuration_error():
    from llmkit.providers.ollama.provider import OllamaProvider

    with pytest.raises(LLMKitConfigurationError, match="show_concurrency"):
        OllamaProvider(show_concurrency=0)


def test_openai_exact_tokens_without_tiktoken_is_typed(monkeypatch):
    from llmkit.providers.openai.provider import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", "x" * 20)
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with pytest.raises(LLMKitNotSupportedError, match="tiktoken"):
        OpenAIProvider().exact_tokens("hello", model="gpt-4o-mini")


def test_consumer_model_data_failures_are_configuration_errors(tmp_path):
    from llmkit.model_resolve import ConsumerModelData

    with pytest.raises(LLMKitConfigurationError):
        ConsumerModelData("openai")
    bad_schema = tmp_path / "schema.json"
    bad_schema.write_text(json.dumps({"not": "a model file"}))
    with pytest.raises(LLMKitConfigurationError, match="schema.json"):
        ConsumerModelData("openai", bad_schema)
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{ nope")
    with pytest.raises(LLMKitConfigurationError, match="broken.json"):
        ConsumerModelData("openai", bad_json)
    with pytest.raises(LLMKitConfigurationError, match="missing.json"):
        ConsumerModelData("openai", tmp_path / "missing.json")
