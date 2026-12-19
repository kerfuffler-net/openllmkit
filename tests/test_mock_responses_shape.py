"""A scripted mock response of an unsupported type must fail loudly, never fall through to the default text.

responses={"complete": ["one", "two"]} silently returned the default response on every call."""
from __future__ import annotations

import pytest

from llmkit import LLMClient, Message, Role
from llmkit.errors import LLMKitConfigurationError
from llmkit.providers.mock import MockLLMProvider

MSGS = [Message(Role.USER, "hi")]


def _client(**kw):
    m = MockLLMProvider(**kw)
    c = LLMClient(default_provider="mock")
    c.swap_provider("mock", m)
    return m, c


@pytest.mark.parametrize("bad", [["one", "two"], "just text", 42, ("a",)])
def test_an_unsupported_complete_value_is_refused_loudly(bad):
    _, c = _client(responses={"complete": bad})
    with pytest.raises(LLMKitConfigurationError, match="responses\\['complete'\\]"):
        c.complete(MSGS, model="mock/helmsman")


def test_an_unsupported_value_set_after_construction_is_refused_too():
    m, c = _client()
    m.responses["complete"] = ["one"]
    with pytest.raises(LLMKitConfigurationError):
        c.complete(MSGS, model="mock/helmsman")


def test_the_supported_shapes_still_work():
    from llmkit.types import ChatResponse
    _, c = _client(responses={"complete": {"text": "from dict"}})
    assert c.complete(MSGS, model="mock/helmsman").text == "from dict"
    _, c = _client(responses={"complete": lambda **kw: "from callable"})
    assert c.complete(MSGS, model="mock/helmsman").text == "from callable"
    _, c = _client(responses={"complete": ChatResponse(text="from resp", raw={}, model="m", provider="mock", usage={}, finish_reason="stop", tool_calls=[])})
    assert c.complete(MSGS, model="mock/helmsman").text == "from resp"
    _, c = _client()
    assert "helmsman" in c.complete(MSGS, model="mock/helmsman").text
