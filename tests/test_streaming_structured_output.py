"""Structured output rides the streaming client calls too.

The receipt (ollama glm-5.2:cloud): a streaming call with a format_schema was refused with a
hint to pass structured_output=True, but complete_stream had no such parameter (a dead-end hint).
"""
from __future__ import annotations

import asyncio
import inspect

import pytest

from llmkit import AsyncLLMClient, ClientConfig, LLMClient, Message, LLMKitNotSupportedError, Role, StreamChunk
from llmkit.capabilities import ProviderCapabilities

MSGS = [Message(Role.USER, "hi")]


def test_client_stream_signatures_accept_structured_output():
    for cls, name in ((LLMClient, "complete_stream"), (AsyncLLMClient, "acomplete_stream")):
        p = inspect.signature(getattr(cls, name)).parameters
        assert "structured_output" in p, f"{cls.__name__}.{name}"
        assert p["structured_output"].default is None


class _Declared:
    provider_key = "ollama"
    capabilities = ProviderCapabilities(structured_output_override=True)

    def __init__(self):
        self.kw = {}

    def complete_stream(self, request):
        kw = {k: getattr(request, k) for k in ['options', 'format_schema', 'tools', 'tool_choice', 'seed', 'stop', 'reasoning', 'include_reasoning', 'output_cap', 'model_info', 'structured_output'] if getattr(request, k) is not None}
        self.kw = kw
        yield StreamChunk(text="ok", raw={}, final=True)

    async def acomplete_stream(self, request):
        kw = {k: getattr(request, k) for k in ['options', 'format_schema', 'tools', 'tool_choice', 'seed', 'stop', 'reasoning', 'include_reasoning', 'output_cap', 'model_info', 'structured_output'] if getattr(request, k) is not None}
        self.kw = kw
        yield StreamChunk(text="ok", raw={}, final=True)

    def close(self):
        pass


class _Bare:
    provider_key = "ollama"

    def complete_stream(self, request):
        raise AssertionError("must be refused before the call")
        yield  # pragma: no cover

    async def acomplete_stream(self, request):
        raise AssertionError("must be refused before the call")
        yield  # pragma: no cover

    def close(self):
        pass


def _cfg():
    return ClientConfig(default_provider="ollama", default_model="ollama/zz")


def test_sync_stream_passes_the_flag_to_a_declared_provider():
    c = LLMClient(config=_cfg())
    p = _Declared()
    c.swap_provider("ollama", p)
    list(c.complete_stream(MSGS, structured_output=True))
    assert p.kw["structured_output"] is True


def test_sync_stream_without_the_flag_sends_no_kwarg():
    c = LLMClient(config=_cfg())
    p = _Declared()
    c.swap_provider("ollama", p)
    list(c.complete_stream(MSGS))
    assert "structured_output" not in p.kw


def test_sync_stream_refuses_the_flag_on_an_undeclared_provider():
    c = LLMClient(config=_cfg())
    c.swap_provider("ollama", _Bare())
    with pytest.raises(LLMKitNotSupportedError):
        c.complete_stream(MSGS, structured_output=True)


def test_async_stream_passes_the_flag_to_a_declared_provider():
    async def go():
        c = AsyncLLMClient(config=_cfg())
        p = _Declared()
        c.swap_provider("ollama", p)
        async for _ in c.acomplete_stream(MSGS, structured_output=True):
            pass
        return p.kw
    assert asyncio.run(go())["structured_output"] is True


def test_async_stream_refuses_the_flag_on_an_undeclared_provider():
    async def go():
        c = AsyncLLMClient(config=_cfg())
        c.swap_provider("ollama", _Bare())
        with pytest.raises(LLMKitNotSupportedError):
            async for _ in c.acomplete_stream(MSGS, structured_output=True):
                pass
    asyncio.run(go())
