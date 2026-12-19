"""The client guard speaks the v2 string surface (spec 110).

The engine guard no longer exempts any level: every non-None level is a
real request, and 'off' on a provider that
cannot reason is refused loud, same as 'on' and 'max'.
"""
from __future__ import annotations

import pytest

import llmkit
from llmkit import Message, Role
from llmkit.errors import LLMKitNotSupportedError

MSGS = [Message(Role.USER, "hi")]


def _client():
    return llmkit.LLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))


def _aclient():
    return llmkit.AsyncLLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))


@pytest.mark.parametrize("level", ["off", "on", "max", {"effort": "low"}, False])
def test_sync_unsupported_provider_refuses_every_non_none_level(level):
    with pytest.raises(LLMKitNotSupportedError):
        _client().complete(MSGS, reasoning=level)


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["off", "on", "max", False])
async def test_async_unsupported_provider_refuses_every_non_none_level(level):
    with pytest.raises(LLMKitNotSupportedError):
        await _aclient().acomplete(MSGS, reasoning=level)


def test_unset_still_passes_on_unsupported_provider():
    assert _client().complete(MSGS).text is not None


def test_engine_has_no_bool_exemption_left():
    import inspect
    from llmkit import client_engine
    src = inspect.getsource(client_engine)
    assert "is not False" not in src.split("reasoning", 1)[1][:4000] or \
        "op.reasoning is not False" not in src
