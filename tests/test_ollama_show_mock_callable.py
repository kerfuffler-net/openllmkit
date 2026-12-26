"""two refusal faces: the malformed Ollama /api/show body, and the
mock callable returning an unknown type.

The Ollama face: a 200 from /api/show with a malformed JSON body escaped
_fetch_show_uncached as a raw JSONDecodeError (resolve() catches only
LLMKitError, so it wedged the ladder). It is now a typed
LLMKitProviderError.
The mock face: a mock callable returning an unknown type (an int) must
not be returned as the complete() result; it is refused loudly with a
typed error naming the type.
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import json
from unittest import mock

import pytest

from llmkit import LLMKitConfigurationError, LLMKitError, Message, LLMKitProviderError, Role
from llmkit.providers.mock import MockLLMProvider
from llmkit.providers.ollama.provider import OllamaProvider


def test_malformed_show_json_is_a_typed_provider_error():
    p = OllamaProvider(base_url="http://x:11434")

    class R:
        status_code = 200

        def json(self):
            raise json.JSONDecodeError("bad", "x", 0)

    class T:
        def post(self, *a, **k):
            return R()

    with mock.patch.object(p._transport, "client", lambda: T()):
        with pytest.raises(LLMKitProviderError) as e:
            p._fetch_show_uncached("qwen3.8")
    assert isinstance(e.value, LLMKitError)


def test_a_non_object_show_body_is_a_typed_provider_error():
    p = OllamaProvider(base_url="http://x:11434")

    class R:
        status_code = 200

        def json(self):
            return [1, 2]

    class T:
        def post(self, *a, **k):
            return R()

    with mock.patch.object(p._transport, "client", lambda: T()):
        with pytest.raises(LLMKitProviderError):
            p._fetch_show_uncached("qwen3.8")


def test_mock_callable_returning_an_unknown_type_is_refused():
    m = MockLLMProvider()
    m.responses["complete"] = lambda **kw: 42
    with pytest.raises(LLMKitConfigurationError, match="int"):
        m.complete(CompletionRequest("mock/helmsman", [Message(Role.USER, "hi")]))
