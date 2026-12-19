"""DP-A3: the reasoning axes ride the client STREAMING surface (spec 110 v2).

Found by live end-to-end run: LLMClient.complete_stream and
AsyncLLMClient.acomplete_stream had no reasoning / include_reasoning
parameters at all (TypeError), so a caller could not stream with a level.
"""
from __future__ import annotations

from llmkit.capabilities import ProviderCapabilities

import asyncio
import inspect

import pytest

import llmkit
from llmkit import Message, Role
from llmkit.errors import LLMKitNotSupportedError
from llmkit.types import StreamChunk

MSGS = [Message(Role.USER, "hi")]


def _cfg():
    return llmkit.ClientConfig(default_provider="mock", default_model="mock/gpt-5")


@pytest.mark.parametrize("cls,name", [
    (llmkit.LLMClient, "complete_stream"),
    (llmkit.AsyncLLMClient, "acomplete_stream"),
])
def test_client_stream_signature_has_the_axes(cls, name):
    params = inspect.signature(getattr(cls, name)).parameters
    assert "reasoning" in params and "include_reasoning" in params


def test_sync_stream_refuses_unsupported_provider():
    c = llmkit.LLMClient(config=_cfg())
    with pytest.raises(LLMKitNotSupportedError):
        list(c.complete_stream(MSGS, reasoning="on"))


def test_async_stream_refuses_unsupported_provider():
    c = llmkit.AsyncLLMClient(config=_cfg())

    async def go():
        async for _ in c.acomplete_stream(MSGS, reasoning="on"):
            pass

    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(go())


def test_sync_stream_passes_the_axes_to_the_provider():
    c = llmkit.LLMClient(config=_cfg())
    p = c.get_provider("mock")
    seen: dict = {}

    def spy(request):
        kw = {k: getattr(request, k) for k in ['options','format_schema','tools','tool_choice','seed','stop','reasoning','include_reasoning','output_cap','model_info','structured_output'] if getattr(request, k) is not None}
        seen.update(kw)
        yield StreamChunk(text="x", final=True, finish_reason="stop")

    p.capabilities = ProviderCapabilities(reasoning=True)
    p.provider_key = "openai"      # a provider with reasoning rows (D4 stamps the final chunk)
    p.complete_stream = spy
    list(c.complete_stream(MSGS, reasoning="max", include_reasoning=True))
    assert seen.get("reasoning") == "max"
    assert seen.get("include_reasoning") is True


def test_sync_stream_unset_sends_no_new_kwargs():
    c = llmkit.LLMClient(config=_cfg())
    p = c.get_provider("mock")
    seen: dict = {}

    def spy(request):
        kw = {k: getattr(request, k) for k in ['options','format_schema','tools','tool_choice','seed','stop','reasoning','include_reasoning','output_cap','model_info','structured_output'] if getattr(request, k) is not None}
        seen.update(kw)
        yield StreamChunk(text="x", final=True, finish_reason="stop")

    p.complete_stream = spy
    list(c.complete_stream(MSGS))
    assert "reasoning" not in seen and "include_reasoning" not in seen


def test_async_stream_passes_the_axes_to_the_provider():
    c = llmkit.AsyncLLMClient(config=_cfg())
    p = c.get_provider("mock")
    seen: dict = {}

    async def spy(request):
        kw = {k: getattr(request, k) for k in ['options','format_schema','tools','tool_choice','seed','stop','reasoning','include_reasoning','output_cap','model_info','structured_output'] if getattr(request, k) is not None}
        seen.update(kw)
        yield StreamChunk(text="x", final=True, finish_reason="stop")

    p.capabilities = ProviderCapabilities(reasoning=True)
    p.provider_key = "openai"      # a provider with reasoning rows (D4 stamps the final chunk)
    p.acomplete_stream = spy

    async def go():
        async for _ in c.acomplete_stream(MSGS, reasoning="off"):
            pass

    asyncio.run(go())
    assert seen.get("reasoning") == "off"
