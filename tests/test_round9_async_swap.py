"""AsyncLLMClient.swap_provider closed a displaced provider with the
sync close() only, so its live async client was never awaited and leaked. A displaced provider that holds a live
async client is now kept and released by aclose() (sync close, then await aclose); one without is closed at once."""
from __future__ import annotations

import asyncio

from llmkit import AsyncLLMClient, ClientConfig


class _OpenClient:
    """The shape of an open httpx.AsyncClient: the live-async predicate needs is_closed False."""

    is_closed = False


class _P:
    provider_key = "mock"

    def __init__(self, live_async: bool):
        self.closed = False
        self.aclosed = False
        if live_async:
            self._async_client = _OpenClient()

    def held_async_resources(self):
        # The contract the predicate consumes.
        held = getattr(self, "_async_client", None)
        return [] if held is None else [held]

    def close(self):
        self.closed = True

    async def aclose(self):
        self.aclosed = True


def _client():
    return AsyncLLMClient(config=ClientConfig(default_provider="mock", default_model="mock/helmsman"))


def test_a_displaced_provider_with_a_live_async_client_is_aclosed_at_aclose():
    async def go():
        c = _client()
        old, new = _P(True), _P(False)
        c.swap_provider("mock", old)
        c.swap_provider("mock", new)
        assert old.aclosed is False  # still pending until the client is awaited closed
        await c.aclose()
        return old, new
    old, new = asyncio.run(go())
    assert old.closed and old.aclosed
    assert new.closed


def test_a_displaced_sync_only_provider_is_closed_immediately():
    async def go():
        c = _client()
        old = _P(False)
        c.swap_provider("mock", old)
        c.swap_provider("mock", _P(False))
        closed_at_swap = old.closed
        await c.aclose()
        return closed_at_swap, old
    closed_at_swap, old = asyncio.run(go())
    assert closed_at_swap is True and old.aclosed is False
