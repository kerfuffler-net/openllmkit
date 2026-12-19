"""The provider-lifecycle faces, pinned: the provider cache serves
under the lock, displaced providers release instead of vanishing, a
metadata outage spaces its live refetches behind the last-known
row, a caller-supplied cost rides an empty usage, ONE policy
releases provider instances, and the drain sweeps a request-born
async client instead of leaking it."""
from __future__ import annotations

import logging
import threading

import httpx
import pytest

from llmkit import AsyncLLMClient, LLMClient
from llmkit.client.base import _DISPLACED_ASYNC_MAX
from llmkit.client_config import ClientConfig
from llmkit.errors import LLMKitLifecycleError, LLMKitRequestError
from llmkit.model_info_parse import ModelInfo
from types import SimpleNamespace


def _client() -> LLMClient:
    return LLMClient(config=ClientConfig(
        default_provider=None, default_model=None,
        default_embed_model=None,
    ))


def _aclient() -> AsyncLLMClient:
    return AsyncLLMClient(config=ClientConfig(
        default_provider=None, default_model=None,
        default_embed_model=None,
    ))


class _CountingProvider:
    """Sync provider with a real httpx client and a counted close."""

    def __init__(self, key: str = "cnt"):
        self.provider_key = key
        self._client = httpx.Client()
        self._async_client = None
        self.close_calls = 0
        self.fail_close = False

    def held_async_resources(self):
        return [] if self._async_client is None else [self._async_client]

    def make_async_client(self):
        if self._async_client is None:
            self._async_client = httpx.AsyncClient()
        return self._async_client

    def close(self):
        self.close_calls += 1
        if self.fail_close:
            raise RuntimeError("boom")
        self._client.close()

    async def aclose(self):
        if self._async_client is not None:
            await self._async_client.aclose()


# -- the cache serves under the lock --------------------------------------


def test_a_claimed_provider_is_never_served_closed():
    """close() claims the dict under the same lock the cache hit
    reads: a get_provider racing the close loop either raises the
    lifecycle error or receives a live instance -- never one whose
    teardown is already running."""
    client = _client()
    slow = _CountingProvider("slow")
    orig_close = slow.close
    release = threading.Event()
    entered = threading.Event()

    def slow_close():
        entered.set()
        release.wait(timeout=5)
        orig_close()

    slow.close = slow_close
    client.swap_provider("slow", slow)

    results: list = []
    closer = threading.Thread(target=client.close)
    closer.start()
    entered.wait(timeout=5)  # the close loop is inside its close()

    def reader():
        try:
            results.append(("prov", client.get_provider("slow")))
        except Exception as e:  # the build path refuses while closing
            results.append(("err", type(e).__name__))

    r = threading.Thread(target=reader)
    r.start()
    r.join(timeout=5)
    release.set()
    closer.join(timeout=5)

    assert not r.is_alive() and not closer.is_alive()
    assert results, "the racing reader never answered"
    kind, val = results[0]
    if kind == "prov":
        # A served instance is the pre-close provider itself (a hit
        # that raced the claim lock), never a closed or discarded
        # twin: the close loop claims the dict BEFORE any teardown.
        assert val is slow
    else:
        # The miss-build refuses typed while closing (lifecycle for a
        # known type, configuration for an unbuildable one) -- either
        # way, no closed instance leaks.
        assert val in ("LLMKitLifecycleError", "LLMKitConfigurationError")


def test_cache_hit_while_closing_still_serves():
    client = _client()
    prov = _CountingProvider("h1b")
    client.swap_provider("h1b", prov)
    client._closing = True
    assert client.get_provider("h1b") is prov


# -- displaced-cap eviction releases, never vanishes ---------------------


def test_evicted_displaced_providers_release(caplog):
    aclient = _aclient()
    displaced = []
    with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
        for i in range(_DISPLACED_ASYNC_MAX + 2):
            p = _CountingProvider(f"d{i}")
            p.make_async_client()
            displaced.append(p)
            aclient.swap_provider("dk", p)  # each swap displaces the prior

    assert len(aclient._displaced_async) <= _DISPLACED_ASYNC_MAX
    # The registry reaches the cap and one entry is RELEASED at the
    # cap boundary (swap 1 displaces nothing -- no cached instance
    # yet). Released means the sync side closed and the outcome was
    # logged, never a silent drop.
    released = [p for p in displaced if p.close_calls == 1]
    assert len(released) == 1
    assert any("evicted displaced provider" in r.message
               for r in caplog.records)
    # The survivors stay open for the aclose() drain.
    assert all(p.close_calls == 0 for p in aclient._displaced_async)


# -- the outage spaces its live refetches ---------------------------------


def test_outage_serves_last_known_between_spaced_fetches(monkeypatch):
    import llmkit.model_resolve as modres

    def good_row(prov, model, live=None, consumer=None):
        return ModelInfo(
            id=model, provider=prov, family=prov, display_name=model,
            context_window=1000, max_output_tokens=100,
        )

    calls = {"n": 0, "degrade": False}

    def fake_resolve(prov_key, model_key, fetch_hook=None, consumer=None,
                     degraded=None):
        calls["n"] += 1
        if calls["degrade"]:
            degraded.append(True)
        return good_row(prov_key, model_key)

    monkeypatch.setattr(modres, "resolve", fake_resolve)
    client = _client()
    # A pre-seeded provider instance (the build path is bypassed):
    # capabilities_of reads the conservative defaults; the ladder
    # itself is the fake above.
    client._providers["pk"] = SimpleNamespace()
    first = client._resolve_model_info("pk/mdl", "pk")
    assert calls["n"] == 1
    # A success is cached AND memoized as last-known.
    assert client._resolved_model_info[("pk", "mdl")] is first
    assert client._last_known_row[("pk", "mdl")] is first

    # Drop the cache entry (the outage face: nothing successful left
    # to serve), keep the memo. The next calls stand down.
    with client._lock:
        client._resolved_model_info.pop(("pk", "mdl"), None)

    calls["degrade"] = True
    got = [
        client._resolve_model_info("pk/mdl", "pk"),  # serve 1
        client._resolve_model_info("pk/mdl", "pk"),  # serve 2
        client._resolve_model_info("pk/mdl", "pk"),  # live attempt
        client._resolve_model_info("pk/mdl", "pk"),  # serve 3
    ]
    # The live fetch fired once across four calls (spaced, not
    # per-call), and the attempts after it stand down again.
    assert calls["n"] == 2
    # The stand-in faces are the SAME last-known row object.
    assert got[0] is first and got[1] is first and got[3] is first
    # The attempt face is the fresh composed row (the honest degrade).
    assert got[2] is not first


# -- the caller's cost rides an empty usage -------------------------------


def test_record_usage_keeps_caller_cost_on_empty_usage():
    client = _client()
    client.record_usage("m", {}, cost=0.5, provider_key="p")
    assert client.usage.cost_usd == pytest.approx(0.5)
    assert client.usage.input_tokens == 0


def test_cost_tracking_off_forces_none_on_empty_usage():
    client = _client()
    client.cost_tracking = False
    client.record_usage("m", {}, cost=2.0, provider_key="p")
    assert client.usage.cost_usd is None


def test_usage_none_with_cost_stays_silence():
    client = _client()
    client.record_usage("m", None, cost=2.0, provider_key="p")
    assert client.usage.cost_usd is None


def test_non_finite_cost_refuses_typed():
    # The accumulator's boundary refuses what it cannot sum honestly:
    # a bool, a non-numeric value, or a non-finite cost never rides
    # the totals.
    client = _client()
    for bad_cost in (float("nan"), float("inf"), True):
        with pytest.raises(LLMKitRequestError):
            client.record_usage("m", {"input_tokens": 1}, cost=bad_cost,
                                provider_key="p")


# -- ONE release policy for both faces ------------------------------------


def test_shared_instance_skips_the_close_until_its_own_key():
    client = _client()
    shared = _CountingProvider("shared")
    client.swap_provider("k1", shared)
    client._providers["k2"] = shared  # a second key serving SAME instance
    client.invalidate_provider("k1")
    assert shared.close_calls == 0  # the surviving key owns the lifecycle
    client.invalidate_provider("k2")
    assert shared.close_calls == 1


def test_swap_shared_instance_skips_close():
    client = _client()
    shared = _CountingProvider("sw")
    client.swap_provider("a", shared)
    client._providers["b"] = shared
    client.swap_provider("a", _CountingProvider("fresh"))
    assert shared.close_calls == 0


def test_release_policy_warns_on_live_async_after_sync_close(caplog):
    client = _client()
    p = _CountingProvider("la")
    p.make_async_client()
    with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
        client._release_provider(p, "la", "test", skip_shared=False)
    assert any("holds live async resources" in r.message
               for r in caplog.records)


# -- the drain sweeps a request-born async client -------------------------


@pytest.mark.asyncio
async def test_born_during_the_drain_is_swept():
    aclient = _aclient()

    class _LateBirther:
        provider_key = "latebirther"

        def __init__(self):
            self._client = httpx.Client()
            self._async_client = None
            self.aclose_calls = 0

        def held_async_resources(self):
            return [] if self._async_client is None else [self._async_client]

        def close(self):
            self._client.close()

        async def aclose(self):
            self.aclose_calls += 1
            if self.aclose_calls == 1:
                # The in-flight request births its async client after
                # the async-close pass already ran.
                self._async_client = httpx.AsyncClient()
                return
            if self._async_client is not None:
                # The straggler sweep's second entry is what releases
                # a born-while-draining client.
                await self._async_client.aclose()

    late = _LateBirther()
    aclient.swap_provider("latebirther", late)
    await aclient.aclose()
    assert late.aclose_calls == 2
    assert late._async_client.is_closed


@pytest.mark.asyncio
async def test_sync_close_refuses_live_then_drains_quiet_displaced():
    aclient = _aclient()
    first = _CountingProvider("gone")
    first.make_async_client()
    aclient.swap_provider("dk", first)
    second = _CountingProvider("here")
    aclient.swap_provider("dk", second)  # first is displaced
    assert first in aclient._displaced_async
    # A LIVE displaced entry still trips the sync close's refusal
    # before any state moves (aclose() owns the async side).
    with pytest.raises(LLMKitLifecycleError, match="aclose"):
        aclient.close()
    assert first in aclient._displaced_async
    # The async side releases out-of-band; the sync close's claim now
    # includes the quiet displaced entry and closes its sync side.
    await first.aclose()
    aclient.close()
    assert first not in aclient._displaced_async
    assert first._client.is_closed


@pytest.mark.asyncio
async def test_swap_in_of_displaced_instance_rescues_it():
    aclient = _aclient()
    p = _CountingProvider("rk")
    p.make_async_client()
    aclient.swap_provider("rk", p)
    aclient.swap_provider("rk", _CountingProvider("fresh"))  # p parked
    assert p in aclient._displaced_async
    # Swapping it back in while parked de-registers the park: the
    # cache owns the instance again.
    aclient.swap_provider("rk", p)
    assert p not in aclient._displaced_async
    assert p.close_calls == 0
    # The eviction face refuses a CACHE-SERVED victim: a park entry
    # whose instance was re-adopted while parked is de-registered,
    # never closed behind the cache's back.
    aclient._providers["rk-alt"] = p  # p served by a second key
    aclient._displaced_async.append(p)  # the stale re-adoption park
    dummies = []
    # The park pre-stuffed PAST the cap so the eviction face pops the
    # served instance first (pop(0) order), skips it, and then
    # releases a non-served dummy in the same pass.
    for _i in range(_DISPLACED_ASYNC_MAX):
        _d = _CountingProvider(f"sk{_i}")
        _d.make_async_client()
        dummies.append(_d)
        aclient._displaced_async.append(_d)  # the park at the cap
    third = _CountingProvider("third")
    third.make_async_client()
    aclient._providers["third"] = third
    mover = _CountingProvider("mover")
    mover.make_async_client()
    aclient.swap_provider("third", mover)  # eviction pops p first
    assert dummies[0].close_calls == 1  # the non-served victim released
    assert p.close_calls == 0  # the served victim was skipped
    assert not any(x is p for x in aclient._displaced_async)
    assert any(x is third for x in aclient._displaced_async)
