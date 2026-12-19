"""The Ollama cloud structured-output gate's capability lookup must not sit under a bare `except Exception`:
a programming error inside capabilities_for must surface, not become a quiet LLMKitNotSupportedError refusal. Typed
library failures still fail closed (the gate refuses); anything else surfaces as the bug it is."""
from __future__ import annotations

import pytest

from llmkit import LLMKitConfigurationError, LLMKitNotSupportedError
from llmkit.providers.ollama.provider import _check_cloud_structured_output

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def test_a_programming_error_in_the_lookup_surfaces(monkeypatch):
    import llmkit.model_resolve as _mr

    def boom(provider, model, **kw):
        raise TypeError("bug in resolve")
    monkeypatch.setattr(_mr, "resolve", boom)
    with pytest.raises(TypeError):
        _check_cloud_structured_output("glm-5.2:cloud", SCHEMA)


def test_a_typed_lookup_failure_still_fails_closed(monkeypatch):
    import llmkit.model_resolve as _mr

    def bad(provider, model, **kw):
        raise LLMKitConfigurationError("bundle unreadable")
    monkeypatch.setattr(_mr, "resolve", bad)
    with pytest.raises(LLMKitNotSupportedError):
        _check_cloud_structured_output("glm-5.2:cloud", SCHEMA)


def test_the_override_and_non_cloud_models_skip_the_lookup(monkeypatch):
    import llmkit.model_resolve as _mr

    def boom(provider, model, **kw):
        raise AssertionError("lookup must not run")
    monkeypatch.setattr(_mr, "resolve", boom)
    _check_cloud_structured_output("glm-5.2:cloud", SCHEMA, structured_output_override=True)
    _check_cloud_structured_output("qwen3.8", SCHEMA)
