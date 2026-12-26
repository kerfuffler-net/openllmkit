"""A missing API key at provider construction is a configuration mistake, not
a credential rejection (LLMKitAuthError means an HTTP 401/403 round trip happened). It raises
LLMKitConfigurationError (the CLI maps it to the usage exit code), naming the env var."""
from __future__ import annotations

import pytest

from llmkit import LLMKitAuthError, LLMKitConfigurationError

CASES = [
    ("anthropic", "ANTHROPIC_API_KEY", "llmkit.providers.anthropic.provider", "AnthropicProvider"),
    ("openai", "OPENAI_API_KEY", "llmkit.providers.openai.provider", "OpenAIProvider"),
    ("gemini", "GEMINI_API_KEY", "llmkit.providers.gemini", "GeminiProvider"),
]


@pytest.mark.parametrize("key,env,module,cls", CASES)
def test_missing_key_is_a_configuration_error(monkeypatch, key, env, module, cls):
    import importlib

    monkeypatch.delenv(env, raising=False)
    provider_cls = getattr(importlib.import_module(module), cls)
    with pytest.raises(LLMKitConfigurationError, match=env) as e:
        provider_cls()
    assert not isinstance(e.value, LLMKitAuthError)


@pytest.mark.parametrize("key,env,module,cls", CASES)
def test_an_explicit_key_still_constructs(monkeypatch, key, env, module, cls):
    import importlib

    monkeypatch.delenv(env, raising=False)
    p = getattr(importlib.import_module(module), cls)(api_key="x" * 20)
    p.close()
