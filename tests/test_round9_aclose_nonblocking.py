"""AsyncLLMClient.aclose() called each provider's blocking sync
close() directly on the event loop (a 0.4s close stalled the loop 0.42s). The sync closes now run in a worker
thread, so other tasks keep running during teardown; every provider is still closed."""
from __future__ import annotations

import asyncio
import time

from llmkit import AsyncLLMClient, ClientConfig


class _Slow:
    provider_key = "mock"

    def __init__(self):
        self.closed = False

    def close(self):
        time.sleep(0.4)
        self.closed = True

    async def aclose(self):
        pass


class _Boom(_Slow):
    def close(self):
        raise RuntimeError("close failed")


def _client():
    return AsyncLLMClient(config=ClientConfig(default_provider="mock", default_model="mock/helmsman"))


def test_a_slow_sync_close_does_not_block_the_event_loop():
    async def go():
        c = _client()
        p = _Slow()
        c.swap_provider("mock", p)
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.perf_counter())
                await asyncio.sleep(0.02)

        t = asyncio.create_task(ticker())
        await asyncio.sleep(0.1)
        await c.aclose()
        await asyncio.sleep(0.1)
        t.cancel()
        return p, max(b - a for a, b in zip(ticks, ticks[1:]))

    p, gap = asyncio.run(go())
    assert p.closed is True
    assert gap < 0.25, f"event loop stalled {gap:.2f}s during aclose"


def test_a_failing_close_is_logged_and_the_rest_still_close():
    async def go():
        c = _client()
        c._providers["a"] = _Boom()
        good = _Slow()
        c._providers["b"] = good
        await c.aclose()
        return good

    assert asyncio.run(go()).closed is True
