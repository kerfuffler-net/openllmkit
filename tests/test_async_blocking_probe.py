"""Probe: does AsyncLLMClient block the event loop on list_models / list_models_full / ping?

These methods are inherited from the sync mixin and call the provider's sync network methods
directly. The heartbeat task below ticks every 10 ms; a blocking call shows up as one long gap.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from llmkit import AsyncLLMClient

BLOCK_S = 0.3


class _SlowProvider:
    provider_key = "slow"

    def list_models(self):
        time.sleep(BLOCK_S)
        return ["m"]

    def list_models_full(self):
        time.sleep(BLOCK_S)
        return []

    def close(self):
        pass


async def _max_heartbeat_gap(call) -> float:
    gaps: list[float] = []
    stop = False

    async def beat() -> None:
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(beat())
    await asyncio.sleep(0.05)
    call()
    await asyncio.sleep(0.05)
    stop = True
    await task
    return max(gaps)


def _client(mock_config) -> AsyncLLMClient:
    client = AsyncLLMClient(config=mock_config)
    client.swap_provider("slow", _SlowProvider())
    return client


@pytest.mark.parametrize("method", ["alist_models", "alist_models_full", "aping"])
def test_async_twins_do_not_block_the_loop(mock_config, method):
    client = _client(mock_config)

    async def scenario() -> float:
        gaps: list[float] = []
        stop = False

        async def beat() -> None:
            last = time.perf_counter()
            while not stop:
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        task = asyncio.create_task(beat())
        await asyncio.sleep(0.05)
        await getattr(client, method)("slow")
        await asyncio.sleep(0.05)
        stop = True
        await task
        return max(gaps)

    gap = asyncio.run(scenario())
    assert gap < BLOCK_S / 2, f"{method} blocked the event loop for {gap:.2f}s"


def test_async_twins_return_what_the_sync_methods_return(mock_config):
    client = _client(mock_config)

    async def scenario():
        names = await client.alist_models("slow")
        full = await client.alist_models_full("slow")
        ping = await client.aping("slow")
        return names, full, ping

    names, full, ping = asyncio.run(scenario())
    assert names == ["m"] and full == [] and ping.ok


def test_aresolve_model_info_does_not_block_and_matches_sync(mock_config, monkeypatch):
    import llmkit.model_resolve as _mr

    from llmkit.model_resolve import ResolveOutcome

    def slow_resolve(prov, model, **kw):
        time.sleep(BLOCK_S)
        return ResolveOutcome(info=None, degraded=False)

    monkeypatch.setattr(_mr, "resolve_outcome", slow_resolve)
    client = _client(mock_config)

    async def scenario() -> float:
        gaps: list[float] = []
        stop = False

        async def beat() -> None:
            last = time.perf_counter()
            while not stop:
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        task = asyncio.create_task(beat())
        await asyncio.sleep(0.05)
        assert await client.aresolve_model_info("m", provider="slow") is None
        await asyncio.sleep(0.05)
        stop = True
        await task
        return max(gaps)

    assert asyncio.run(scenario()) < BLOCK_S / 2
