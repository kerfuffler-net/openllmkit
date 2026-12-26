"""ClientMixin._resolve held the capability -> env-var
hint as an inline dict, and an unknown capability string raised a bare KeyError (or, with a default model set,
was silently treated as a completion call). An unknown capability is a caller mistake: typed refusal."""
from __future__ import annotations

import pytest

from llmkit import COMPLETE_CAPABILITY, EMBED_CAPABILITY, ClientConfig, LLMClient, LLMKitConfigurationError


def _client(**kw):
    return LLMClient(config=ClientConfig(**kw))


def test_an_unknown_capability_with_a_default_model_is_refused():
    c = _client(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitConfigurationError, match="zz"):
        c._resolve(None, capability="zz")


def test_an_unknown_capability_with_no_default_is_a_typed_error_not_a_keyerror(monkeypatch):
    for v in ("LLMKIT_PROVIDER", "LLMKIT_MODEL", "LLMKIT_EMBED_MODEL", "LLMKIT_TRANSCRIBE_MODEL"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(LLMKitConfigurationError, match="zz"):
        _client()._resolve(None, capability="zz")


def test_the_known_capabilities_still_resolve():
    c = _client(default_provider="mock", default_model="mock/helmsman", default_embed_model="mock/compass")
    assert c._resolve(None, capability=COMPLETE_CAPABILITY)[1] == "helmsman"
    assert c._resolve(None, capability=EMBED_CAPABILITY)[1] == "compass"
