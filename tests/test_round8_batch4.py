"""Client construction and lifecycle tests."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest

from llmkit.errors import LLMKitLifecycleError

from llmkit import AsyncLLMClient, ClientConfig, LLMClient, Message, Role
from llmkit.errors import LLMKitConfigurationError
from llmkit.providers.mock import MockLLMProvider


@pytest.fixture
def no_env(monkeypatch):
    for name in ("LLMKIT_PROVIDER", "LLMKIT_MODEL", "LLMKIT_EMBED_MODEL", "LLMKIT_TRANSCRIBE_MODEL"):
        monkeypatch.delenv(name, raising=False)


# -- H2 / D1: a client with no defaults is legal; the call is what fails loud ---------

def test_no_default_client_constructs(no_env):
    client = LLMClient()
    assert client._default_provider is None and client._default_model is None


def test_no_default_async_client_constructs(no_env):
    assert AsyncLLMClient()._default_model is None


def test_no_default_client_fails_loud_at_call_time(no_env):
    with pytest.raises(LLMKitConfigurationError, match="No model specified"):
        LLMClient().complete([Message(Role.USER, "hi")])


def test_per_call_routing_works_without_defaults(no_env):
    client = LLMClient()
    client.swap_provider("mock", MockLLMProvider())
    assert client.complete([Message(Role.USER, "hi")], model="mock/helmsman").text


def test_skip_validation_kwarg_is_gone(no_env):
    with pytest.raises(TypeError):
        LLMClient(_skip_validation=True)  # type: ignore[call-arg]


def test_retry_parameters_are_still_validated(no_env):
    with pytest.raises(LLMKitConfigurationError, match="default_retries"):
        LLMClient(config=ClientConfig(default_retries=-1))


# -- M6: an explicit provider matching the id prefix still strips the prefix -----------

def test_resolve_model_info_strips_a_matching_prefix(mock_config, monkeypatch):
    import llmkit.model_resolve as _mr

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(_mr, "resolve", lambda p, m, **kw: seen.append((p, m)) or None)
    client = LLMClient(config=mock_config)
    monkeypatch.setattr(client, "get_provider", lambda key: SimpleNamespace())
    client.resolve_model_info("ollama/qwen3.8:27b", provider="ollama")
    assert seen == [("ollama", "qwen3.8:27b")]


# -- M7: a failed resolve leaves no lock behind ------------------------------------------

def test_failed_resolve_releases_its_inflight_lock(mock_config, monkeypatch):
    client = LLMClient(config=mock_config)

    def boom(key):
        raise RuntimeError("provider build failed")

    monkeypatch.setattr(client, "get_provider", boom)
    with pytest.raises(RuntimeError):
        client.resolve_model_info("x", provider="mock")
    assert client._resolve_inflight == {}


# -- M8: a closing client takes no new provider ------------------------------------------

def test_swap_provider_refused_once_closing(mock_config):
    client = LLMClient(config=mock_config)
    client.close()
    with pytest.raises(LLMKitLifecycleError, match="closing"):
        client.swap_provider("mock", MockLLMProvider())
    assert client._providers == {}


# -- H1: the async client's sync close() never silently leaks async resources ------------

class _AsyncHolder:
    provider_key = "holder"

    def __init__(self) -> None:
        self._async_client = httpx.AsyncClient()
        self.sync_closed = False

    # The provider declares its async resources; the
    # client's leak-check predicate consumes the contract.
    def held_async_resources(self):
        return [self._async_client]

    def close(self) -> None:
        self.sync_closed = True

    async def aclose(self) -> None:
        await self._async_client.aclose()


def test_async_client_close_refuses_while_async_resources_are_live(mock_config):
    client = AsyncLLMClient(config=mock_config)
    holder = _AsyncHolder()
    client.swap_provider("holder", holder)  # type: ignore[arg-type]
    with pytest.raises(LLMKitLifecycleError, match="aclose"):
        client.close()
    # nothing was torn down: the client is still open and the provider still held
    assert client._closing is False and holder.sync_closed is False
    asyncio.run(client.aclose())
    assert holder._async_client.is_closed and holder.sync_closed


def test_async_client_close_still_works_without_async_resources(mock_config):
    client = AsyncLLMClient(config=mock_config)
    client.swap_provider("mock", MockLLMProvider())
    client.close()
    assert client._closing is True


# -- L3: the mock's error simulation is thread-safe -------------------------------------

def test_mock_fail_next_n_fires_exactly_n_times_across_threads():
    mock = MockLLMProvider()
    mock.fail_next_n(ValueError("x"), 200)
    raised: list[int] = []
    lock = threading.Lock()

    def work() -> None:
        n = 0
        for _ in range(100):
            try:
                mock._check_fail()
            except ValueError:
                n += 1
        with lock:
            raised.append(n)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(raised) == 200


# -- M15: the lazy provider registry is never visible half-populated ------------------

def test_registry_population_is_published_atomically(monkeypatch):
    import importlib.util

    import llmkit.providers as P

    seen: list[int] = []
    real = importlib.util.find_spec

    def spy(name, *a, **k):
        if name.startswith("llmkit.providers"):
            seen.append(len(P.PROVIDER_REGISTRY))
        return real(name, *a, **k)

    monkeypatch.setattr(P, "PROVIDER_REGISTRY", {})
    monkeypatch.setattr(importlib.util, "find_spec", spy)
    P._populate_registry()
    assert seen and set(seen) == {0}, seen      # nothing published until the whole set is built
    assert len(P.PROVIDER_REGISTRY) >= 6


# -- L3: stress the mock's error counter with a tiny switch interval ------------------

def test_mock_fail_counter_survives_aggressive_thread_switching():
    import sys

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(20):
            mock = MockLLMProvider()
            mock.fail_next_n(ValueError("x"), 300)
            hits: list[int] = []

            def work() -> None:
                n = 0
                for _ in range(200):
                    try:
                        mock._check_fail()
                    except ValueError:
                        n += 1
                hits.append(n)

            ts = [threading.Thread(target=work) for _ in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            assert sum(hits) == 300
    finally:
        sys.setswitchinterval(old)


# --- self-swap must not close the sitting instance ---

def test_self_swap_does_not_close_instance(mock_config):
    """Swapping a key
    to the SAME instance it already holds must not close that instance
    -- the old code closed the very provider it had just installed
    (the cache entry became the closed object; the next call died on
    the closed transport). Identity, not equality."""
    from llmkit import LLMClient
    from llmkit.messages import Message, Role

    client = LLMClient(default_provider="mock")
    p = client.get_provider("mock")
    client.swap_provider("mock", p)  # self-swap
    assert client.get_provider("mock") is p
    # The instance is alive: a real call still works.
    resp = client.complete([Message(Role.USER, "hi")], model="mock/helmsman")
    assert resp.text


def test_displaced_async_appended_atomically_with_swap():
    """The displaced-async append
    shares the swap's single critical section -- no two-phase window
    for a concurrent aclose() to drain the list between cache update
    and append (the old shape leaked the displaced provider's live
    async client). Verified structurally: the append lives inside the
    _lock block in the source."""
    import inspect
    from llmkit.client import base as client_base
    src = inspect.getsource(client_base.SyncIOMixin.swap_provider) if hasattr(client_base.SyncIOMixin, "swap_provider") else \
        inspect.getsource(client_base.ClientMixin.swap_provider)
    # The append must appear BEFORE the lock block closes (no second
    # `with self._lock` between cache update and append).
    lock_open = src.find("with self._lock:")
    append = src.find("_displaced_async.append")
    second_lock = src.find("with self._lock:", lock_open + 1)
    assert append != -1
    assert second_lock == -1 or append < second_lock, (
        "H1 regression: the displaced-async append moved outside the "
        "swap's single critical section"
    )


# --- multi-key shared instance survives invalidation ---

def test_invalidate_skips_close_when_instance_shared_by_another_key(mock_config):
    """Two cache keys
    referencing the SAME instance -- invalidating one must NOT close
    the instance the other key still serves."""
    from llmkit import LLMClient
    from llmkit.messages import Message, Role

    client = LLMClient(default_provider="mock")
    shared = client.get_provider("mock")
    client.swap_provider("mirror", shared)  # second key, same instance

    client.invalidate_provider("mock")
    # The other key still serves through the SHARED instance (not closed).
    p = client.get_provider("mirror")
    assert p is shared
    resp = client.complete([Message(Role.USER, "hi")], model="mirror/helmsman")
    assert resp.text
    # Invalidate the last key: nothing references the instance now, so
    # the close happens (the cache entry is gone; the instance is
    # closed -- a later get_provider("mirror") would rebuild).
    client.invalidate_provider("mirror")
    assert "mirror" not in client._providers
    assert "mock" not in client._providers or client.get_provider("mock") is not shared
