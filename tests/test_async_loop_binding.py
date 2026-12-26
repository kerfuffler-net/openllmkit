"""An async client is bound to the event loop that first used it.

Live finding: reusing one AsyncLLMClient across two asyncio.run() calls raised a
raw httpx/anyio "Event loop is closed" deep inside a stream. The transport now
records the loop at first use and refuses a different loop with a clear
LLMKitConfigurationError that names the cause and the cure. No silent rebuild.
"""
from __future__ import annotations

import asyncio

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.providers.openai.provider import OpenAIProvider


def test_same_loop_returns_the_same_client():
    p = OpenAIProvider(api_key="k")

    async def go():
        return p._transport.async_client(), p._transport.async_client()

    a, b = asyncio.run(go())
    assert a is b


def test_different_loop_is_refused_with_a_named_cause():
    p = OpenAIProvider(api_key="k")

    async def first():
        p._transport.async_client()

    async def second():
        p._transport.async_client()

    asyncio.run(first())
    with pytest.raises(LLMKitConfigurationError) as ei:
        asyncio.run(second())
    msg = str(ei.value)
    assert "event loop" in msg.lower()
    assert "new" in msg.lower()          # the cure: one client per loop


def test_no_running_loop_is_not_checked():
    p = OpenAIProvider(api_key="k")
    c = p._transport.async_client()      # constructed outside any loop
    assert c is p._transport.async_client()
