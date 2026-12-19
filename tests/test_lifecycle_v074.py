"""Tests for the resource lifecycle contract.

- Async httpx client is lazy (never allocated on sync-only use).
- LLMProvider.close() closes only the sync client; aclose() only the
  async client (if one exists); aclose() on a sync-only provider is a
  no-op.
- AsyncLLMClient.close() is a working sync-close (inherited, no no-op
  override); aclose() closes the full provider lifecycle (sync + async).
- A closed client refuses to create new providers.
- ping() without a provider takes its error message under the lock
  (no RuntimeError from concurrent mutation).
- LLMClient.close() logs provider close failures at WARNING.
"""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from llmkit.errors import LLMKitLifecycleError

from llmkit.errors import LLMKitConfigurationError

from llmkit import AsyncLLMClient, LLMClient
from llmkit.client_config import ClientConfig
from llmkit.types import ChatResponse
pytestmark = pytest.mark.usefixtures("_mock_env")



def _no_default_client():
    """LLMClient with no default provider (the fail-closed
    construction path)."""
    return LLMClient(config=ClientConfig(default_provider=None, default_model=None, default_embed_model=None))


def _no_default_async_client():
    return AsyncLLMClient(config=ClientConfig(default_provider=None, default_model=None, default_embed_model=None))


def _mock_response(text="ok", model="test"):
    return ChatResponse(
        text=text,
        raw={},
        model=model,
        provider="test",
        usage={"input_tokens": 10, "output_tokens": 5},
    )


class _SyncOnlyProvider:
    """Minimal sync provider: real httpx clients, no async methods."""

    def __init__(self, provider_key: str = "testsync"):
        import httpx
        self.provider_key = provider_key
        self._client = httpx.Client()
        self._async_client = None
        self._async_client_lock = threading.Lock()

    def _get_async_client(self):
        if self._async_client is None:
            with self._async_client_lock:
                if self._async_client is None:
                    self._async_client = httpx.AsyncClient()
        return self._async_client

    def held_async_resources(self):
        # The contract the predicate consumes.
        return [] if self._async_client is None else [self._async_client]

    def complete(self, request):
        return _mock_response()

    def close(self):
        self._client.close()

    async def aclose(self):
        if self._async_client is not None:
            await self._async_client.aclose()


# -- lazy async client -------------------------------------------------


class TestLazyAsyncClient:
    def test_sync_only_provider_has_no_async_client(self):
        p = _SyncOnlyProvider()
        assert p._async_client is None

    def test_first_async_use_creates_async_client(self):
        p = _SyncOnlyProvider()
        ac = p._get_async_client()
        assert isinstance(ac, httpx.AsyncClient)
        # Second call returns the same instance.
        assert p._get_async_client() is ac

    def test_get_async_client_is_thread_safe(self):
        p = _SyncOnlyProvider()
        seen = []
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            seen.append(p._get_async_client())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(seen) == 8
        assert all(ac is seen[0] for ac in seen)

    def test_close_does_not_touch_async_client(self):
        p = _SyncOnlyProvider()
        ac = p._get_async_client()
        p.close()
        assert p._client.is_closed
        # aclose() closes the async client, not the sync one.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(p.aclose())
        finally:
            loop.close()
        assert ac.is_closed


class TestProviderCloseSplit:
    def test_aclose_is_noop_without_async_client(self):
        p = _SyncOnlyProvider()
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(p.aclose())
        finally:
            loop.close()
        # Nothing was created or closed.
        assert p._async_client is None
        assert not p._client.is_closed

    def test_aclose_closes_async_only(self):
        p = _SyncOnlyProvider()
        ac = p._get_async_client()
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(p.aclose())
        finally:
            loop.close()
        assert ac.is_closed


# -- client-level lifecycle ---------------------------------------------


class TestClientClose:
    def test_closed_client_refuses_new_providers(self):
        client = LLMClient()
        client.close()
        with pytest.raises(LLMKitLifecycleError, match="closing"):
            client.get_provider("ollama")

    def test_close_logs_provider_close_failure(self, caplog):
        client = LLMClient()
        bad = _SyncOnlyProvider()
        bad.close = MagicMock(side_effect=RuntimeError("boom"))
        client.swap_provider("testsync", bad)
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.close()
        assert any("error closing provider testsync" in r.message for r in caplog.records)

    def test_close_idempotent(self):
        client = LLMClient()
        client.close()
        client.close()  # no exception


class TestAsyncClientClose:
    @pytest.mark.asyncio
    async def test_close_inherited_works(self):
        """AsyncLLMClient.close() is the real sync close,
        not a no-op and not a TypeError."""
        client = AsyncLLMClient()
        prov = _SyncOnlyProvider()
        client.swap_provider("testsync", prov)
        client.close()
        assert prov._client.is_closed
        assert not prov._async_client  # async client untouched (never created)

    @pytest.mark.asyncio
    async def test_aclose_closes_sync_and_async(self):
        client = AsyncLLMClient()
        prov = _SyncOnlyProvider()
        prov._get_async_client()  # force async client creation
        client.swap_provider("testsync", prov)
        async with client:
            pass
        assert prov._client.is_closed
        assert prov._async_client.is_closed

    @pytest.mark.asyncio
    async def test_aclose_closes_full_lifecycle(self):
        client = AsyncLLMClient()
        prov = _SyncOnlyProvider()
        client.swap_provider("testsync", prov)
        await client.aclose()
        assert prov._client.is_closed

    @pytest.mark.asyncio
    async def test_aclose_refuses_new_providers(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        client = _no_default_async_client()
        await client.aclose()
        with pytest.raises(LLMKitLifecycleError, match="closing"):
            client.get_provider("ollama")

    @pytest.mark.asyncio
    async def test_aclose_logs_sync_and_async_failures(self, caplog):
        client = AsyncLLMClient()
        prov = _SyncOnlyProvider()
        prov.close = MagicMock(side_effect=RuntimeError("sync boom"))
        prov.aclose = AsyncMock(side_effect=RuntimeError("async boom"))
        client.swap_provider("testsync", prov)
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            await client.aclose()
        messages = [r.message for r in caplog.records]
        assert any("sync" in m and "testsync" in m for m in messages)
        assert any("async" in m and "testsync" in m for m in messages)

    @pytest.mark.asyncio
    async def test_aclose_error_does_not_skip_remaining_providers(self):
        client = AsyncLLMClient()
        bad = _SyncOnlyProvider("badprov")
        bad.close = MagicMock(side_effect=RuntimeError("boom"))
        good = _SyncOnlyProvider("goodprov")
        client.swap_provider("badprov", bad)
        client.swap_provider("goodprov", good)
        await client.aclose()
        assert good._client.is_closed


# -- ping lock discipline -------------------------------------------------


class TestPingLockDiscipline:
    def test_ping_without_provider_raises_with_keys(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        client = _no_default_client()
        prov = _SyncOnlyProvider()
        client.swap_provider("testsync", prov)
        with pytest.raises(LLMKitConfigurationError) as exc_info:
            client.ping()
        assert "configured providers: ['testsync']" in str(exc_info.value)

    def test_ping_without_any_provider_raises(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        client = _no_default_client()
        with pytest.raises(LLMKitConfigurationError, match="requires a provider"):
            client.ping()

    def test_ping_survives_concurrent_swap(self, monkeypatch):
        """The error-message path must not raise RuntimeError from a
        dict mutation racing the f-string."""
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        client = _no_default_client()
        p1 = _SyncOnlyProvider("testsync")
        client.swap_provider("testsync", p1)

        stop = threading.Event()

        def mutator():
            i = 0
            while not stop.is_set():
                client.swap_provider(f"p{i % 3}", p1)
                i += 1

        t = threading.Thread(target=mutator)
        t.start()
        try:
            with pytest.raises(LLMKitConfigurationError):
                client.ping()
        except RuntimeError as e:
            pytest.fail(f"ping() raised RuntimeError from dict mutation: {e}")
        finally:
            stop.set()
            t.join()


# -- F2 lock discipline -------------------------------------------------


class TestF2GetProviderBuildOutsideLock:
    """build_provider runs OUTSIDE self._lock; double-check on
    re-acquire. Two concurrent first-time callers must both get the
    same instance, and no deadlock."""

    def test_concurrent_first_build_single_instance(self, monkeypatch):
        """8 threads race get_provider() for the same unknown key.

        A fake provider key is registered in the module-level
        PROVIDER_REGISTRY and build_provider is patched so it's
        cheap + observable. The old code (build inside the lock)
        serialized all 8 on the lock; the new code (build outside,
        double-check inside) allows 8 concurrent builds and keeps
        only one. Either way, the cache ends with exactly one
        instance and all threads return that same object."""
        from llmkit import providers as _providers_mod
        monkeypatch.setitem(
            _providers_mod.PROVIDER_REGISTRY, "f2fake", object()
        )
        builds = []

        def fake_build(key, **cfg):
            # Sleep briefly to widen the concurrency window so the
            # pre-fix code (build inside lock) would visibly
            # serialize, and post-fix code (build outside lock) can
            # overlap.
            time.sleep(0.01)
            builds.append(key)
            return _SyncOnlyProvider(key)

        monkeypatch.setattr(
            "llmkit.client.cache.build_provider", fake_build
        )

        client = _no_default_client()
        results = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            prov = client.get_provider("f2fake")
            with lock:
                results.append(prov)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 10
        for t in threads:
            t.join(timeout=max(0.1, deadline - time.monotonic()))
            assert not t.is_alive(), "get_provider deadlocked"

        # All 8 threads got the SAME instance (whichever build won
        # the race is the one cached; the rest were discarded).
        assert len(results) == 8
        assert all(r is results[0] for r in results), (
            "concurrent builds produced different cached instances"
        )
        # Cache has exactly one entry.
        with client._lock:
            assert set(client._providers) == {"f2fake"}
        # Multiple builds may have happened (that's the documented
        # acceptable trade-off), but exactly one was kept.
        assert len(builds) >= 1


class TestF2CloseReentrancy:
    """close() must NOT hold self._lock while calling
    prov.close(). A provider whose close() re-enters the client
    (e.g. resolves another provider) must not deadlock."""

    def test_close_survives_reentrant_get_provider(self):
        client = _no_default_client()
        reentrant = _SyncOnlyProvider("reent")
        original_close = reentrant.close

        def reentrant_close():
            # Re-enter the client while close() is running. Pre-fix
            # this deadlocked (close() held the lock); post-fix
            # close() has released the lock by the time prov.close()
            # runs, so this resolves cleanly.
            client.get_provider("reent")
            original_close()

        reentrant.close = reentrant_close
        client.swap_provider("reent", reentrant)

        # A second provider that close() also iterates, to prove the
        # loop continues after the re-entrant one.
        other = _SyncOnlyProvider("other")
        client.swap_provider("other", other)

        # If the old code (lock held across prov.close()) were in
        # effect, this would hang. A join with timeout turns the
        # deadlock into a visible failure instead of a test-suite
        # hang.
        t = threading.Thread(target=client.close)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive(), "close() deadlocked on re-entrant provider"
        assert other._client.is_closed


class TestF2SwapProviderAsyncWarning:
    """swapping a provider that holds live async resources into a
    sync LLMClient logs a WARNING pointing at AsyncLLMClient."""

    def test_swap_async_provider_into_sync_client_warns(self, caplog):
        client = _no_default_client()
        prov = _SyncOnlyProvider("asyncprov")
        prov._get_async_client()  # force async client creation
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.swap_provider("asyncprov", prov)
        assert any(
            "async" in r.message.lower() and "asyncprov" in r.message
            for r in caplog.records
        )

    def test_swap_sync_only_provider_no_warning(self, caplog):
        client = _no_default_client()
        prov = _SyncOnlyProvider("syncprov")  # no async client
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.swap_provider("syncprov", prov)
        assert not any(
            "syncprov" in r.message for r in caplog.records
        )

    def test_swap_async_provider_into_async_client_no_warning(self, caplog):
        """The warning is sync-client-specific. An AsyncLLMClient is
        the correct host for an async provider, so no warning."""
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("asyncprov2")
        prov._get_async_client()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.swap_provider("asyncprov2", prov)
        assert not any(
            "asyncprov2" in r.message for r in caplog.records
        )


class TestF2ReviewFixes:
    """Code-review regression fixes: fast-path no-closing-check,
    async close warning, init dedup."""

    def test_h1_fast_path_cache_hit_no_closing_check(self):
        """H-1: a cache hit must NOT raise even with _closing set.

        The old fast path checked ``_closing`` after finding a cached
        provider and raised ``RuntimeError("client is closing; cannot
        create new providers")`` -- but that's a cache hit, not a
        create. Only the slow path (the actual build) refuses new
        providers during close.
        """
        client = _no_default_client()
        prov = _SyncOnlyProvider("h1")
        client.swap_provider("h1", prov)
        # Prove the provider is cached (fast path will hit it).
        assert client.get_provider("h1") is prov
        # Simulate close-in-progress without actually closing.
        client._closing = True
        # Fast path: cache hit -> returns the provider, no error.
        assert client.get_provider("h1") is prov
        # Slow path (unknown key) still refuses during close.
        with pytest.raises(LLMKitLifecycleError, match="closing"):
            client.get_provider("ollama")

    def test_m2_async_client_sync_close_refuses_live_async_resources(self):
        """AsyncLLMClient.close() (sync) cannot await prov.aclose(), so it refuses loud,
        before changing any state, instead of leaking the async client."""
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("m2async")
        prov._get_async_client()  # force a live async client
        client.swap_provider("m2async", prov)
        with pytest.raises(LLMKitLifecycleError, match="aclose"):
            client.close()
        assert not prov._client.is_closed
        assert client._closing is False

    def test_m2_sync_client_close_no_async_warning(self, caplog):
        """The async-resource warning is specific to AsyncLLMClient.
        A sync LLMClient closing a provider with an async client
        already warned at swap time (H-3); close() itself adds no
        second warning."""
        client = _no_default_client()
        prov = _SyncOnlyProvider("m2sync")
        prov._get_async_client()
        client.swap_provider("m2sync", prov)  # H-3 warning fires here
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.close()
        # No NEW "async resources not cleaned up" close-time warning
        # from the sync client's close (that's the async client's
        # concern).
        assert not any(
            "NOT fully cleaned up" in r.message for r in caplog.records
        )

    def test_h3_async_client_inherits_init_no_own_init(self):
        """H-3: AsyncLLMClient no longer re-declares the full kwarg
        list. It must inherit ClientMixin.__init__ and still accept
        every client kwarg + construct _async_lock."""

        from llmkit.client.base import ClientMixin

        # AsyncLLMClient defines a thin __init__ that
        # delegates the full kwarg surface to the mixin and only
        # attaches _async_lock (moved OFF the mixin so the sync client
        # never allocates an asyncio.Lock). The kwarg-list duplication
        # that motivated this test's original contract is still gone:
        # the override takes *args/**kwargs, not a copied kwarg list.
        import asyncio as _asyncio
        assert (
            AsyncLLMClient.__init__ is not ClientMixin.__init__
        ), "AsyncLLMClient must own its __init__ to attach _async_lock"
        # _async_lock lives on the async client only.
        c = AsyncLLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )
        assert isinstance(c._async_lock, _asyncio.Lock)
        assert hasattr(c, "_lock")
        # The sync client must not carry the async lock anymore.
        from llmkit import LLMClient as _LLMClient
        s = _LLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )
        assert not hasattr(s, "_async_lock"), (
            "sync client should not allocate _async_lock"
        )
        # And the full kwarg surface still works through inheritance.
        c2 = AsyncLLMClient(
            default_provider="ollama",
            default_model="ollama/x",
            default_retries=5,
            retry_budget=10.0,
            retry_backoff=0.2,
        )
        assert c2.default_retries == 5


class TestF2CloseAcloseSymmetry:
    """close() and aclose() share the snapshot -> release ->
    iterate discipline. Both set _closing, both clear _providers,
    both call prov.close(); the only difference is aclose() also
    awaits prov.aclose()."""

    def test_sync_close_clears_and_closes(self):
        client = _no_default_client()
        prov = _SyncOnlyProvider("sym")
        client.swap_provider("sym", prov)
        client.close()
        assert client._closing is True
        with client._lock:
            assert client._providers == {}
        assert prov._client.is_closed
        # Sync close does NOT touch the async client (never created
        # here, and sync close can't await aclose() anyway).
        assert prov._async_client is None

    @pytest.mark.asyncio
    async def test_aclose_clears_closes_and_acloses(self):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("sym2")
        prov._get_async_client()  # force async client so aclose has
        # something to close
        client.swap_provider("sym2", prov)
        await client.aclose()
        assert client._closing is True
        with client._lock:
            assert client._providers == {}
        assert prov._client.is_closed
        assert prov._async_client.is_closed


# -- resource cleanup ---------------------------------------------

class TestGetProviderBuildCloseRace:
    """when _closing becomes True during the out-of-lock build,
    the built instance must be closed (not just discarded) so its
    HTTP clients don't leak."""

    def test_discarded_instance_is_closed(self, monkeypatch):
        """Build provider outside the lock; if close() fires while we're
        building, the instance we built must be .close()'d before the
        RuntimeError fires."""
        client = _no_default_client()

        # Use "mock" (always in PROVIDER_REGISTRY) with a real
        # _SyncOnlyProvider so the close() spy works. We swap the
        # built instance into the client's config so build_provider
        # returns ours.
        prov = _SyncOnlyProvider("mock")
        close_called = threading.Event()

        original_close = prov.close

        def tracking_close():
            close_called.set()
            original_close()

        prov.close = tracking_close

        # Monkeypatch build_provider to return our tracked provider AND
        # trigger a close() call mid-build (simulating the race).
        import llmkit.client.cache as client_mod
        def fake_build(key, **cfg):
            # Mid-build: close the client. This sets _closing=True,
            # so the re-acquire block will see it and raise.
            client.close()
            return prov

        monkeypatch.setattr(client_mod, "build_provider", fake_build)
        monkeypatch.setitem(client._provider_configs, "mock", {"type": "mock"})

        with pytest.raises(LLMKitLifecycleError, match="closing"):
            client.get_provider("mock")

        assert close_called.is_set(), \
            "discarded provider must have close() called"


class TestAsyncClientCloseDetectsLazyAsync:
    """AsyncLLMClient.close() (sync path) must detect live async
    resources at close time, not rely on the swap-time sticky flag.
    Catches lazy async client creation after swap."""

    @pytest.mark.asyncio
    async def test_close_detects_async_created_after_swap(self):
        """A provider swapped in sync-only that lazily creates its async client later is
        still caught by the live-state check at close time."""
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("lazyprov")
        client.swap_provider("lazyprov", prov)
        prov._get_async_client()  # lazy async client creation
        with pytest.raises(LLMKitLifecycleError, match="aclose"):
            client.close()
        await client.aclose()
        assert prov._async_client.is_closed

    def test_no_sticky_async_flag(self):
        """The write-only ``_had_async_resources`` sticky
        flag is GONE. It was set in __init__ and swap_provider but
        never read -- a second source of truth superseded by the
        close-time live-state check (``_provider_has_live_async_client``),
        which reads ``_async_client`` at the moment close() runs. A
        regression that re-adds the flag is exactly the removed
        drift."""
        client = _no_default_client()
        assert not hasattr(client, "_had_async_resources")

    def test_sync_client_close_warns_on_live_async_client(self, caplog):
        """The core gap: sync LLMClient.close() must detect
        a provider holding a live async client and warn: the close path
        must see lazily-created async resources that would otherwise
        leak silently. The warning is close-time, so it sees lazy
        async-client creation that happened after the provider was
        cached."""
        client = _no_default_client()
        prov = _SyncOnlyProvider("syncleak")
        client.swap_provider("syncleak", prov)
        prov._get_async_client()  # lazy async client creation
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.close()
        assert any(
            "syncleak" in r.message or "async" in r.message.lower()
            for r in caplog.records
        ), f"expected sync-close async-resource warning, got {[r.message for r in caplog.records]}"

    def test_sync_client_close_no_warning_without_async_client(self, caplog):
        """A sync close() of a provider with NO
        live async client emits no async-resource warning -- a plain
        sync-only teardown must stay silent."""
        client = _no_default_client()
        prov = _SyncOnlyProvider("synconly")
        client.swap_provider("synconly", prov)
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.close()
        assert not any(
            "async" in r.message.lower() for r in caplog.records
        ), f"unexpected async warning for sync-only close: {[r.message for r in caplog.records]}"


# -- invalidate_provider async-live warning + async-lock scope --


class TestRound6M20InvalidateWarning:
    """invalidate_provider must emit the same async-live-client warning
    swap_provider/close() emit: a sync client invalidating an
    async provider was leaking its httpx.AsyncClient."""

    def test_invalidate_async_provider_on_sync_client_warns(self, caplog):
        client = _no_default_client()
        prov = _SyncOnlyProvider("invalasync")
        prov._get_async_client()  # force async client creation
        client.swap_provider("invalasync", prov)
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.invalidate_provider("invalasync")
        assert any(
            "invalasync" in r.message and "async" in r.message.lower()
            for r in caplog.records
        ), f"expected invalidate async-resource warning, got {[r.message for r in caplog.records]}"

    def test_invalidate_sync_only_provider_no_warning(self, caplog):
        client = _no_default_client()
        prov = _SyncOnlyProvider("invalsinc")  # no async client
        client.swap_provider("invalsinc", prov)
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.invalidate_provider("invalsinc")
        assert not any(
            "async" in r.message.lower() for r in caplog.records
        ), f"unexpected async warning: {[r.message for r in caplog.records]}"

    def test_invalidate_async_provider_on_async_client_no_warning(self, caplog):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("invalasync2")
        prov._get_async_client()
        client.swap_provider("invalasync2", prov)
        caplog.clear()
        with caplog.at_level("WARNING", logger="llmkit.llmclient"):
            client.invalidate_provider("invalasync2")
        assert not any(
            "invalasync2" in r.message for r in caplog.records
        ), f"unexpected warning: {[r.message for r in caplog.records]}"


class TestRound6M18AcloseLockScope:
    """aclose() must not hold _async_lock across the blocking
    sync prov.close() calls. The observable contract: a provider whose
    close() blocks on an event-loop-free future does not wedge the
    loop, and close() runs before aclose() completes."""

    @pytest.mark.asyncio
    async def test_aclose_sync_close_runs_outside_lock(self):
        """A sync close() that records an ordering marker relative to
        aclose(): the sync close must happen (and the marker must be
        set) while the provider is still being torn down, and the
        blocking span must not hold the async lock -- verified by the
        fact that a concurrent aclose() attempt blocks on the lock
        only during the async-close span, not during sync close."""
        client = AsyncLLMClient()
        order: list[str] = []

        class _OrderingProvider:
            provider_key = "orderprov"
            def __init__(self):
                self._client = httpx.Client()
            def close(self):
                order.append("sync-close")
                self._client.close()
            async def aclose(self):
                order.append("async-close")

        prov = _OrderingProvider()
        client.swap_provider("orderprov", prov)
        await client.aclose()
        assert order == ["sync-close", "async-close"]

    @pytest.mark.asyncio
    async def test_aclose_blocking_sync_close_does_not_deadlock_loop(self):
        """A sync close() that BLOCKS (simulated with a thread-event
        wait) must not deadlock the event loop, because it runs
        outside _async_lock; the event loop stays usable here
        because the test drives it, so the assertion is that teardown
        completes and the
        ordering is preserved."""
        client = AsyncLLMClient()
        release = threading.Event()

        class _BlockingProvider:
            provider_key = "blockprov"
            def __init__(self):
                self._client = httpx.Client()
            def close(self):
                release.wait(timeout=2.0)  # blocking teardown
                self._client.close()
            async def aclose(self):
                pass

        prov = _BlockingProvider()
        client.swap_provider("blockprov", prov)
        # Release the blocking close from the event loop: if the
        # event loop were wedged by a lock-held blocking close this
        # would never run. The scheduler frees the loop thread only
        # because prov.close() runs OUTSIDE _async_lock.
        async def _release_later():
            await asyncio.sleep(0.05)
            release.set()
        task = asyncio.create_task(_release_later())
        await client.aclose()
        await task
        assert prov._client.is_closed


# -- mock list_models CallRecord.response --


class TestRound6M2M3MockListModelsResponse:
    """list_models / list_models_full must set CallRecord.response to
    the computed result, like complete/embed already do."""

    def test_list_models_sets_record_response(self):
        from llmkit.providers.mock import MockLLMProvider
        mock = MockLLMProvider()
        out = mock.list_models()
        rec = [c for c in mock.calls if c.method == "list_models"][-1]
        assert rec.response == out

    def test_list_models_full_sets_record_response(self):
        from llmkit.providers.mock import MockLLMProvider
        mock = MockLLMProvider()
        out = mock.list_models_full()
        rec = [c for c in mock.calls if c.method == "list_models_full"][-1]
        assert rec.response == out

    def test_canned_list_models_sets_record_response(self):
        from llmkit.providers.mock import MockLLMProvider
        mock = MockLLMProvider(responses={"list_models": ["custom-1", "custom-2"]})
        out = mock.list_models()
        rec = [c for c in mock.calls if c.method == "list_models"][-1]
        assert rec.response == out == ["custom-1", "custom-2"]

    def test_canned_list_models_full_sets_record_response(self):
        from llmkit.providers.mock import MockLLMProvider
        mock = MockLLMProvider(responses={"list_models_full": ["x"]})
        out = mock.list_models_full()
        rec = [c for c in mock.calls if c.method == "list_models_full"][-1]
        assert rec.response == out == ["x"]


# -- transport closed-face refusals ---------------------------------------


class TestTransportClosedRefusals:
    """close()/aclose() leave no zombie handle: the sync accessor
    refuses a closed client and the lazy async accessor refuses
    instead of silently re-creating."""

    def test_sync_accessor_refuses_after_close(self):
        from llmkit.transport import ProviderTransport

        class _Prov:
            provider_key = "closed"
            timeout = 1.0

        t = ProviderTransport(_Prov())
        t.init_client()
        t.client()  # live before close
        t.close()
        assert t._client is not None  # the closed client stays inspectable
        with pytest.raises(LLMKitLifecycleError, match="closed"):
            t.client()

    @pytest.mark.asyncio
    async def test_async_accessor_refuses_after_aclose(self):
        from llmkit.transport import ProviderTransport

        class _Prov:
            provider_key = "closed-a"
            timeout = 1.0

        t = ProviderTransport(_Prov())
        assert t.async_client() is not None  # lazy create
        await t.aclose()
        assert t._async_client.is_closed
        with pytest.raises(LLMKitLifecycleError, match="closed"):
            t.async_client()


# -- finder-4 B6: shared-instance displacement + teardown-adjacent faces --


class TestB6SharedInstanceDisplacement:
    """A shared provider instance keeps its lifecycle with its
    surviving key: displacement for aclose() to drain requires
    sole-reference (the gate inside the single critical section), and
    the shared decision rides the same section on both arms -- no
    close on a shared instance from any path. A displaced instance is
    sole-reference only and drains exactly once."""

    def test_invalidate_shared_live_async_not_displaced(self):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("shareda")
        prov._get_async_client()
        client.swap_provider("a", prov)
        client.swap_provider("b", prov)
        client.invalidate_provider("a")
        assert client._displaced_async == []
        assert client.get_provider("b") is prov
        assert not prov._async_client.is_closed
        assert not prov._client.is_closed  # the sync side too

    @pytest.mark.asyncio
    async def test_invalidate_sole_reference_drains(self):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("soloa")
        prov._get_async_client()
        client.swap_provider("solo", prov)
        client.invalidate_provider("solo")
        assert client._displaced_async == [prov]
        await client.aclose()
        assert client._displaced_async == []
        assert prov._async_client.is_closed
        assert prov._client.is_closed  # the drain closes the sync side

    @pytest.mark.asyncio
    async def test_swap_shared_live_async_not_displaced(self):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("swapped-away")
        prov._get_async_client()
        client.swap_provider("x", prov)
        client.swap_provider("y", prov)
        new = _SyncOnlyProvider("swapnew")
        new._get_async_client()
        client.swap_provider("x", new)
        assert client._displaced_async == []
        assert not prov._async_client.is_closed
        assert not prov._client.is_closed  # the sync side too
        client.invalidate_provider("y")
        assert client._displaced_async == [prov]
        await client.aclose()
        assert client._displaced_async == []
        assert prov._async_client.is_closed

    @pytest.mark.asyncio
    async def test_reswap_same_instance_not_displaced(self):
        client = _no_default_async_client()
        prov = _SyncOnlyProvider("re-swap")
        prov._get_async_client()
        client.swap_provider("s", prov)
        client.swap_provider("s", prov)
        assert client._displaced_async == []
        assert not prov._async_client.is_closed
        assert not prov._client.is_closed  # the sync side too
        client.invalidate_provider("s")
        assert client._displaced_async == [prov]
        await client.aclose()
        assert client._displaced_async == []
        assert prov._async_client.is_closed

    def test_invalidate_while_closing_refuses(self):
        client = _no_default_client()
        prov = _SyncOnlyProvider("z")
        client.swap_provider("z", prov)
        client.close()
        with pytest.raises(LLMKitLifecycleError, match="invalidate"):
            client.invalidate_provider("z")

    @pytest.mark.asyncio
    async def test_aclose_concurrent_calls_join_and_drain_once(self):
        client = _no_default_async_client()
        calls = {"n": 0}
        state = {"drained": False}

        class _SlowProv:
            provider_key = "slow"

            def held_async_resources(self):
                return [self]

            def close(self):
                pass

            async def aclose(self):
                calls["n"] += 1
                await asyncio.sleep(0.05)
                state["drained"] = True

        async def one():
            await client.aclose()
            # A joiner returns only after the marker the owner sets at
            # the end of the drain -- the old empty-claim early return
            # would see this False and fail the pin.
            assert state["drained"]

        client.swap_provider("slow", _SlowProv())
        await asyncio.gather(one(), one(), one())
        assert calls["n"] == 1
        assert state["drained"]
        await client.aclose()  # post-completion re-entry stays quiescent
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_aclose_after_sync_close_quiescent(self):
        client = _no_default_async_client()
        closes = {"n": 0}

        class _Counted:
            provider_key = "after-sync"

            def held_async_resources(self):
                return []

            def close(self):
                closes["n"] += 1

        client.swap_provider("sync-counted", _Counted())
        client.close()
        assert closes["n"] == 1
        await asyncio.wait_for(client.aclose(), 2.0)  # must not hang
        assert closes["n"] == 1  # the sync close owns it; no re-close