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


# -- a client with no defaults is legal; the call fails loud ---------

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


# -- an explicit provider matching the id prefix still strips the prefix -----------

def test_resolve_model_info_strips_a_matching_prefix(mock_config, monkeypatch):
    import llmkit.model_resolve as _mr

    from llmkit.model_resolve import ResolveOutcome

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        _mr, "resolve_outcome",
        lambda p, m, **kw: seen.append((p, m))
        or ResolveOutcome(info=None, degraded=False))
    client = LLMClient(config=mock_config)
    monkeypatch.setattr(client, "get_provider", lambda key: SimpleNamespace())
    client.resolve_model_info("ollama/qwen3.8:27b", provider="ollama")
    assert seen == [("ollama", "qwen3.8:27b")]


# -- a failed resolve KEEPS its long-lived single-flight lock ------------------

def test_failed_resolve_keeps_inflight_lock_and_hands_to_next(
    mock_config, monkeypatch,
):
    # The single-flight lock is LONG-LIVED per pair (never popped): a
    # failed attempt leaves the lock in the dict, and the NEXT resolve
    # retries through the same lock (the attempt hands to the next
    # waiter). No queued waiter ever holds an orphaned lock.
    client = LLMClient(config=mock_config)
    from llmkit.model_resolve import ResolveOutcome
    monkeypatch.setattr(
        "llmkit.model_resolve.resolve_outcome",
        lambda *a, **k: ResolveOutcome(info=None, degraded=False))

    attempts = []

    def flaky_then_ok(key):
        attempts.append(key)
        if len(attempts) == 1:
            raise RuntimeError("provider build failed once")
        return SimpleNamespace()

    monkeypatch.setattr(client, "get_provider", flaky_then_ok)

    with pytest.raises(RuntimeError):
        client.resolve_model_info("x", provider="mock")
    assert tuple(client._resolve_inflight) == (("mock", "x"),)

    client.resolve_model_info("x", provider="mock")
    assert len(attempts) == 2


def test_flight_map_sweeps_idle_entries_once_it_tops_its_page(
    mock_config, monkeypatch,
):
    # The flight map stays bounded: idle flight locks drop once the
    # page tops its bound; the fresh pair's lock survives (it is the
    # holder's flight right now).
    from llmkit.model_resolve import ResolveOutcome
    from llmkit.providers.concurrency import SINGLEFLIGHT_MAP_MAX

    client = LLMClient(config=mock_config)
    monkeypatch.setattr(
        "llmkit.model_resolve.resolve_outcome",
        lambda *a, **k: ResolveOutcome(info=None, degraded=False))
    for i in range(70):
        client._resolve_inflight[("mock", f"p{i}")] = threading.Lock()
    client.resolve_model_info("fresh", provider="mock")
    assert len(client._resolve_inflight) <= SINGLEFLIGHT_MAP_MAX
    assert ("mock", "fresh") in client._resolve_inflight


def test_sweep_never_pops_a_held_lock(mock_config, monkeypatch):
    # The never-pop law holds under the sweep: a HELD entry (a resolve
    # in flight) survives; the idle leftovers drop.
    from llmkit.model_resolve import ResolveOutcome
    from llmkit.providers.concurrency import SINGLEFLIGHT_MAP_MAX

    client = LLMClient(config=mock_config)
    monkeypatch.setattr(
        "llmkit.model_resolve.resolve_outcome",
        lambda *a, **k: ResolveOutcome(info=None, degraded=False))
    held_key = ("mock", "held")
    held_lock = threading.Lock()
    client._resolve_inflight[held_key] = held_lock
    for i in range(70):
        client._resolve_inflight[("mock", f"q{i}")] = threading.Lock()
    client._resolve_inflight[("mock", "staged")] = threading.Lock()
    held_lock.acquire()
    try:
        client.resolve_model_info("fresh2", provider="mock")
        assert held_key in client._resolve_inflight
    finally:
        held_lock.release()
    assert len(client._resolve_inflight) <= SINGLEFLIGHT_MAP_MAX + 2


def test_warned_set_stays_bounded(mock_config, monkeypatch, caplog):
    # The warned set rides the same page size: topping the cap resets
    # the one-per-pair throttle -- bounded, and the next failure of
    # any pair warns once again.
    import logging
    from llmkit.providers.concurrency import SINGLEFLIGHT_MAP_MAX

    client = LLMClient(config=mock_config)

    def outage(key):
        raise OSError("transport down")

    monkeypatch.setattr(client, "get_provider", outage)
    client._meta_warned = {
        ("o", f"w{i}") for i in range(SINGLEFLIGHT_MAP_MAX)}
    with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
        client._row_for_request("mock", "cap")
        client._row_for_request("mock", "cap")
    assert len(client._meta_warned) == 1
    warns = [r for r in caplog.records if "will retry" in r.getMessage()]
    assert len(warns) == 1


def test_single_flight_serves_waiting_callers_the_finished_row(
    mock_config, monkeypatch,
):
    # A caller arriving after a completed fetch is served by the
    # resolved-row cache at the top-level check: never a second fetch.
    import threading as _th

    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ResolveOutcome

    # A real row: the resolved-row cache serves private copies of the
    # finished row (the private-copy law), so the served face is
    # asserted by value.
    finished_row = ModelInfo(id="x", provider="mock",
                             context_window=131_072)

    client = LLMClient(config=mock_config)

    release = _th.Event()

    def slow_resolve(*a, **kw):
        release.wait(5)
        return ResolveOutcome(info=finished_row, degraded=False)

    monkeypatch.setattr("llmkit.model_resolve.resolve_outcome", slow_resolve)

    t1 = _th.Thread(target=client.resolve_model_info, args=("x",),
                    kwargs={"provider": "mock"})
    t1.start()
    release.set()
    t1.join(5)

    calls = []

    def counting_resolve(*a, **kw):
        calls.append(1)
        return ResolveOutcome(info=finished_row, degraded=False)

    monkeypatch.setattr("llmkit.model_resolve.resolve_outcome", counting_resolve)
    served = client.resolve_model_info("x", provider="mock")
    assert served.id == "x" and served.provider == "mock"
    assert not calls


def test_close_releases_duplicate_registration_once(mock_config):
    # One close per live instance: the same instance registered under
    # two keys releases exactly once (identity, not equality).
    client = LLMClient(config=mock_config)
    prov = MockLLMProvider()
    closes = []

    def counting_close():
        closes.append(1)

    monkey_close(prov, counting_close)
    client.swap_provider("a", prov)
    client.swap_provider("b", prov)
    assert client._providers == {"a": prov, "b": prov}
    client.close()
    assert len(closes) == 1


def test_close_sweep_survives_raising_close_and_unusable_key(mock_config):
    # A provider whose close() raises, or whose provider_key is
    # itself unusable, cannot abort the sweep: the later providers
    # still release (the ONE release policy owns its exceptions).
    client = LLMClient(config=mock_config)

    class _Broken:
        provider_key = "broken"

        def close(self):
            raise RuntimeError("close exploded")

    class _Unlabelable:
        provider_key = property(lambda self: 1 / 0)

        def close(self):
            pass

    good = MockLLMProvider()
    good_closes: list[int] = []
    good.close = lambda: good_closes.append(1)

    class _Both:
        # The combination the original escape named: close() raising
        # AND an unusable provider_key on one instance -- the label
        # read can never abort the sweep from an exception handler.
        provider_key = property(lambda self: 1 / 0)

        def close(self):
            raise RuntimeError("close exploded twice over")

    client.swap_provider("a", _Broken())
    client.swap_provider("b", _Unlabelable())
    client.swap_provider("d", _Both())
    client.swap_provider("c", good)
    client.close()
    assert client._providers == {}
    # The sweep RAN PAST the broken faces: the later provider released.
    assert good_closes == [1]


def test_broken_live_async_declaration_reads_as_absent(mock_config):
    # A provider whose held_async_resources() RAISES reads as "no
    # declared async resources": the conservative default wins and
    # the teardown/releasing path proceeds on the close result alone
    # (no crash can steer the lifecycle).
    from llmkit.client.lifecycle import provider_has_live_async_client

    class _BadDecl:
        provider_key = "bad"

        def held_async_resources(self):
            raise RuntimeError("declaration exploded")

    assert provider_has_live_async_client(_BadDecl()) is False


def monkey_close(prov, counting_close):
    prov.close = counting_close


# -- a closing client takes no new provider ------------------------------------------

def test_swap_provider_refused_once_closing(mock_config):
    client = LLMClient(config=mock_config)
    client.close()
    with pytest.raises(LLMKitLifecycleError, match="closing"):
        client.swap_provider("mock", MockLLMProvider())
    assert client._providers == {}


# -- the async client's sync close() never silently leaks async resources ------------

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


# -- the mock's error simulation is thread-safe -------------------------------------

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


# -- the lazy provider registry is never visible half-populated ------------------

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


# -- stress the mock's error counter with a tiny switch interval ------------------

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
    """Swapping a key to the SAME instance it already holds must not
    close that instance (identity, not equality: one instance, one
    lifecycle)."""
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
    """The displaced-async append shares the swap's single critical
    section: a two-phase window between cache update and append would
    let a concurrent aclose() drain the list and leak the displaced
    provider's live async client. Verified structurally via the AST:
    the append lives inside :meth:`_displace`, and each doorway's
    ``_displace`` call is an AST descendant of that doorway's own
    ``with self._lock:`` block -- containment, not textual
    precedence, so a dedent regression fails."""
    import ast
    import inspect
    import textwrap
    from llmkit.client import base as client_base
    mixin = (
        client_base.SyncIOMixin
        if hasattr(client_base.SyncIOMixin, "swap_provider")
        else client_base.ClientMixin
    )
    # The append's home: _displace (called under the lock).
    disp_src = inspect.getsource(mixin._displace)
    assert "_displaced_async.append" in disp_src

    def lock_with_nodes(tree):
        """The tree's `with self._lock:` blocks (AST nodes)."""
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    expr = item.context_expr
                    if (isinstance(expr, ast.Attribute)
                            and expr.attr == "_lock"):
                        out.append(node)
        return out

    def contains(ancestor, node):
        """True when ``node`` is anywhere inside ``ancestor``'s
        subtree -- identity within ONE parse (both nodes come from
        the same tree, so cross-graph identity never fails)."""
        return any(desc is node for desc in ast.walk(ancestor))

    # Both doorways: the _displace call must sit INSIDE one of the
    # doorway's own lock blocks (containment -- a dedent that moves
    # the call out of the critical section fails, and a call moved
    # into a LATER lock block cannot borrow an earlier one).
    for door in (mixin.swap_provider, mixin.invalidate_provider):
        tree = ast.parse(textwrap.dedent(inspect.getsource(door)))
        calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "_displace"
        ]
        assert calls, f"{door.__name__}: no _displace call found"
        withs = lock_with_nodes(tree)
        assert withs, f"{door.__name__}: no `with self._lock:` found"
        assert any(
            contains(w, call)
            for call in calls for w in withs
        ), (
            f"Regression: {door.__name__} moved the _displace call "
            "outside its lock block -- the displaced-async append "
            "must stay in the same critical section as the cache "
            "write"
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


def test_provider_build_single_flight_pays_one_build(
    mock_config, monkeypatch,
):
    # The provider build door carries single-flight (the metadata
    # seam's get-once law): concurrent cold-key callers queue behind
    # the holder and serve its row -- ONE build serves them all.
    # The shape is deterministic (the discriminator does not ride
    # the scheduler): the holder proves it owns the gate before the
    # workers start, and a dwell gives them time to reach the held
    # lock -- without the flight they would each pay a build.
    import threading as _th

    client = LLMClient(config=mock_config)
    client._enforce_transport_audit = False
    built = SimpleNamespace()
    holder_in = _th.Event()
    release = _th.Event()
    lk = _th.Lock()
    calls = {"n": 0}

    def slow_build(provider_type, **cfg):
        with lk:
            calls["n"] += 1
        holder_in.set()
        release.wait(5)
        return built

    monkeypatch.setattr(
        "llmkit.client.cache.build_provider", slow_build)

    results = []

    def worker():
        results.append(client.get_provider("mock"))

    first = _th.Thread(target=worker)
    first.start()
    assert holder_in.wait(5), "the holder must reach the build gate"
    workers = [_th.Thread(target=worker) for _ in range(3)]
    for t in workers:
        t.start()
    # The workers reach the flight gate together (the house's dwell
    # shape, the gemini one-round-trip pin's precedent).
    import time as _time
    _time.sleep(0.15)
    release.set()
    first.join(5)
    for t in workers:
        t.join(5)
    assert calls["n"] == 1, "one cold-key build serves every waiter"
    assert all(r is built for r in results)


def test_failed_provider_build_keeps_flight_lock(
    mock_config, monkeypatch,
):
    # The build door's flight lock is LONG-LIVED per key (the
    # metadata seam's law): a failed build leaves the lock
    # registered and the NEXT cold-key call retries through the
    # same lock -- never a second lock around a still-waiting peer.
    client = LLMClient(config=mock_config)
    client._enforce_transport_audit = False
    calls = {"n": 0}

    def flaky_build(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("provider build failed once")
        return SimpleNamespace()

    monkeypatch.setattr(
        "llmkit.client.cache.build_provider", flaky_build)

    with pytest.raises(RuntimeError):
        client.get_provider("mock")
    assert tuple(client._provider_singleflight) == ("mock",)

    assert client.get_provider("mock") is not None
    assert calls["n"] == 2


def test_async_close_releases_duplicate_registration_once(mock_config):
    # The async client's close() rides the ONE release policy: one
    # close per live instance no matter under how many keys it was
    # registered (the sync client's sweep, pinned for the async face).
    client = AsyncLLMClient(config=mock_config)
    prov = MockLLMProvider()
    closes = []
    prov.close = lambda: closes.append(1)
    client.swap_provider("a", prov)
    client.swap_provider("b", prov)
    assert client._providers == {"a": prov, "b": prov}
    client.close()
    assert len(closes) == 1


def test_async_close_sweep_survives_raising_close_and_unusable_key(
    mock_config,
):
    # A provider whose close() raises, or whose provider_key is
    # unusable, cannot abort the async sweep: the later providers
    # still release, and the label read never rides an exception
    # handler (the sync sweep's twin).
    client = AsyncLLMClient(config=mock_config)

    class _Broken:
        provider_key = "broken"

        def close(self):
            raise RuntimeError("close exploded")

    class _Unlabelable:
        provider_key = property(lambda self: 1 / 0)

        def close(self):
            pass

    good = MockLLMProvider()
    good_closes: list[int] = []
    good.close = lambda: good_closes.append(1)

    class _Both:
        # The combination the original escape named: close() raising
        # AND an unusable provider_key on one instance -- the label
        # read can never abort the sweep from an exception handler.
        provider_key = property(lambda self: 1 / 0)

        def close(self):
            raise RuntimeError("close exploded twice over")

    client.swap_provider("a", _Broken())
    client.swap_provider("b", _Unlabelable())
    client.swap_provider("d", _Both())
    client.swap_provider("c", good)
    client.close()
    assert client._providers == {}
    assert good_closes == [1]


@pytest.mark.asyncio
async def test_aclose_releases_duplicate_registration_once(mock_config):
    # The async teardown face rides the same identity dedupe: one
    # instance under two keys releases exactly once per pass -- the
    # sync close and the async close both count one (the labeled
    # release list is computed once; both passes dedupe on it).
    client = AsyncLLMClient(config=mock_config)
    prov = MockLLMProvider()
    closes = []
    acloses = []
    prov.close = lambda: closes.append(1)

    async def counting_aclose():
        acloses.append(1)

    prov.aclose = counting_aclose
    client.swap_provider("a", prov)
    client.swap_provider("b", prov)
    await client.aclose()
    assert len(closes) == 1
    assert len(acloses) == 1


def test_capability_default_field_map_names_real_attributes(mock_config):
    # The dispatch map's static-check face: every field name it
    # carries is a real attribute of the composed client (a typo
    # surfaces here at build time, never as a bare AttributeError
    # at resolve time).
    from llmkit.client.base import _CAPABILITY_DEFAULT_FIELD

    client = LLMClient(config=mock_config)
    assert _CAPABILITY_DEFAULT_FIELD
    for field_name in _CAPABILITY_DEFAULT_FIELD.values():
        assert hasattr(client, field_name)
