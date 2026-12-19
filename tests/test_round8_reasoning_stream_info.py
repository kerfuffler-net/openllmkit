"""Streams carry reasoning_info on the FINAL chunk.

Non-streaming responses already carry ChatResponse.reasoning_info. A stream
that was opened with a reasoning level stamps the same record
(requested / native / exact / rung / tokens) on its final, non-truncated
chunk. tokens comes from the final usage's reasoning_tokens (D1: always the
thinking subset of output_tokens). Unset -> never stamped.
"""
from __future__ import annotations

from llmkit.capabilities import ProviderCapabilities

import asyncio

import llmkit
from llmkit import Message, Role
from llmkit.types import StreamChunk
from llmkit.types import ReasoningInfo

MSGS = [Message(Role.USER, "hi")]


def _cfg():
    return llmkit.ClientConfig(default_provider="mock", default_model="mock/gpt-5")


def _chunks(reasoning_tokens=7):
    return [
        StreamChunk(text="x"),
        StreamChunk(text="", final=True, finish_reason="stop",
                    usage={"input_tokens": 1, "output_tokens": 9,
                           "reasoning_tokens": reasoning_tokens}),
    ]


def _sync_client(reasoning_tokens=7):
    c = llmkit.LLMClient(config=_cfg())
    p = c.get_provider("mock")
    p.capabilities = ProviderCapabilities(reasoning=True)
    p.provider_key = "openai"      # a provider with rows; model gpt-5 -> bundled-exact rung

    def spy(request):
        yield from _chunks(reasoning_tokens)

    p.complete_stream = spy
    return c


def test_streamchunk_has_reasoning_info_defaulting_none():
    assert StreamChunk().reasoning_info is None


def test_sync_final_chunk_carries_info():
    out = list(_sync_client().complete_stream(MSGS, reasoning="max"))
    assert out[0].reasoning_info is None
    info = out[-1].reasoning_info
    assert isinstance(info, ReasoningInfo)
    assert info.requested == "max"
    assert info.native == {"reasoning_effort": "high"}
    assert info.rung == "bundled-exact" and info.tokens == 7


def test_sync_missing_reasoning_tokens_is_none_not_zero():
    out = list(_sync_client(reasoning_tokens=None).complete_stream(
        MSGS, reasoning="on"))
    assert out[-1].reasoning_info.tokens is None


def test_sync_unset_is_never_stamped():
    out = list(_sync_client().complete_stream(MSGS))
    assert all(c.reasoning_info is None for c in out)


def test_async_final_chunk_carries_info():
    c = llmkit.AsyncLLMClient(config=_cfg())
    p = c.get_provider("mock")
    p.capabilities = ProviderCapabilities(reasoning=True)
    p.provider_key = "openai"

    async def spy(request):
        for ch in _chunks():
            yield ch

    p.acomplete_stream = spy

    async def go():
        return [x async for x in c.acomplete_stream(MSGS, reasoning="on")]

    out = asyncio.run(go())
    assert out[0].reasoning_info is None
    info = out[-1].reasoning_info
    assert info.requested == "on" and info.native == {"reasoning_effort": "medium"}
    assert info.tokens == 7


def test_truncated_marker_is_not_stamped():
    c = llmkit.LLMClient(config=_cfg())
    p = c.get_provider("mock")
    p.capabilities = ProviderCapabilities(reasoning=True)
    p.provider_key = "openai"

    def spy(request):
        yield StreamChunk(text="x")
        yield StreamChunk(text="", truncated=True, final=True)

    p.complete_stream = spy
    out = list(c.complete_stream(MSGS, reasoning="on"))
    assert out[-1].truncated and out[-1].reasoning_info is None
