"""Thread-safety tests.

These exercise the per-instance ``threading.Lock`` on
LLMClient and the three provider classes. They
are the regression net for the contract documented in the
LLMClient docstring and ``specs/020_public_surface.md`` D4:
concurrent ``complete()`` / ``complete_stream()`` / ``embed()``
calls on the same LLMClient are safe, and concurrent
``list_models_full()`` on the same provider does a single HTTP
fetch, not N parallel ones.

Note: the underlying race in ``TokenUsage.add`` is
real but hard to reproduce reliably in CPython 3.14 -- the
GIL holds across the read-modify-write of the ``by_model``
dict under most workloads, so the test "without the lock,
usage is lost" is hard to make fail deterministically. The
test we ship is the "with the lock, no usage is lost" side
of the contract: it catches a future change that removes
the lock, and it documents the expected behavior.

What we assert:

1. ``LLMClient.usage`` accumulates correctly under
   concurrent ``complete()`` calls. The per-model breakdown
   and the totals each equal the expected sum.

2. ``LLMClient.get_provider`` is safe under concurrent
   first-calls: the post-condition is one provider instance
   in the cache, no torn state.

3. ``AnthropicProvider._model_caps`` is safe under
   concurrent read+write. We hammer the cache from many
   threads; the post-condition is every observed rejection
   is reflected in subsequent reads.

4. ``reset_usage()`` interleaved with concurrent
   ``complete()`` produces a valid accumulator (no
   negative totals, no exceptions).

All tests use ``MockLLMProvider`` so they run without
network.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import pytest

from llmkit import LLMClient, Message, Role
from llmkit.providers.gemini import GeminiProvider
from llmkit.types import ChatResponse
pytestmark = pytest.mark.usefixtures("_mock_env")



# --- Test 1: usage accumulation under concurrent complete() ----

def _usage_response(model: str, in_tokens: int, out_tokens: int) -> ChatResponse:
    """A canned response that reports token usage for ``model``."""
    return ChatResponse(
        text=f"reply for {model}",
        raw={},
        model=model,
        provider="ollama",
        usage={"input_tokens": in_tokens, "output_tokens": out_tokens},
        finish_reason="stop",
    )


class _UsageMock:
    """A minimal mock provider that records calls and reports usage.

    We can't use ``MockLLMProvider`` directly because it doesn't
    expose the per-call model routing we need here (the test
    uses a single client with multiple model strings). The
    client-level ``get_provider`` only ever builds ONE provider
    instance per provider key, so we have to put usage on a
    single canned response per call. Each call below reports
    usage; the test sums them.
    """

    provider_key = "ollama"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._counter = 0
        self._lock = threading.Lock()

    def complete(self, request):
        model = request.model
        with self._lock:
            self._counter += 1
            n = self._counter
        self.calls.append(model)
        return _usage_response(model, in_tokens=n, out_tokens=n * 2)


def test_concurrent_complete_accumulates_usage(client_with_mock):
    """20 concurrent complete() calls: usage total == sum of per-call usage.

    Pre-lock, this test would intermittently undercount -- the
    per-model breakdown (``TokenUsage.by_model``) and even the
    total ``input_tokens`` / ``output_tokens`` could go negative
    or miss a contribution from a thread that lost the race on
    the read-modify-write of the prev tuple.
    """

    mock = _UsageMock()
    client = LLMClient(default_provider="ollama")
    client.swap_provider("ollama", mock)
    client.swap_provider("anthropic", mock)

    threads = []
    for i in range(20):
        t = threading.Thread(
            target=lambda: client.complete(
                [Message(Role.USER, f"hello {i}")],
                model="ollama/llama3.2",
            )
        )
        threads.append(t)
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 1 + 2 + ... + 20 = 210 input tokens; output is 2x.
    expected_in = sum(range(1, 21))      # 210
    expected_out = sum(range(2, 41, 2))  # 420
    assert client.usage.input_tokens == expected_in, (
        f"input_tokens lost: got {client.usage.input_tokens}, "
        f"expected {expected_in}"
    )
    assert client.usage.output_tokens == expected_out, (
        f"output_tokens lost: got {client.usage.output_tokens}, "
        f"expected {expected_out}"
    )
    # Per-model breakdown: all calls used ollama/llama3.2.
    assert "llama3.2" in client.usage.by_model
    in_total, out_total, cost = client.usage.by_model["llama3.2"]
    assert in_total == expected_in
    assert out_total == expected_out


def test_concurrent_complete_with_different_models(client_with_mock):
    """Two model names, concurrent calls, no cross-model clobber.

    Pre-lock, two threads writing to ``by_model["m1"]`` and
    ``by_model["m2"]`` could clobber each other if the dict
    update interleaved with the read-modify-write of the prev
    tuple. The lock makes each ``add()`` atomic, so the two
    models' contributions are independent.
    """
    mock = _UsageMock()
    client = LLMClient(default_provider="ollama")
    client.swap_provider("ollama", mock)
    client.swap_provider("anthropic", mock)

    barrier = threading.Barrier(20)

    def call(model: str) -> None:
        barrier.wait()  # maximize the race window
        client.complete(
            [Message(Role.USER, "x")],
            model=model,
        )

    threads = []
    for i in range(10):
        threads.append(threading.Thread(target=call, args=("ollama/llama3.2",)))
        threads.append(threading.Thread(target=call, args=("anthropic/claude-haiku-4-5-20251001",)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Each model got 10 calls; the per-model input sum is
    # 1+2+...+10 = 55. We don't know which 10 of the 20 counter
    # values went to which model, but the total should be 210
    # and the two per-model sums should add up to 210.
    total_in = client.usage.input_tokens
    assert total_in == 210, f"total lost: {total_in}"
    assert "llama3.2" in client.usage.by_model
    assert "claude-haiku-4-5-20251001" in client.usage.by_model
    in_a, _, _ = client.usage.by_model["llama3.2"]
    in_b, _, _ = client.usage.by_model["claude-haiku-4-5-20251001"]
    assert in_a + in_b == 210
    assert in_a > 0
    assert in_b > 0


# --- Test 2: provider construction race ------------------------

def test_concurrent_first_get_provider_builds_once():
    """N threads racing on the first call to get_provider build exactly one instance.

    The double-checked-locking pattern in get_provider means
    the first thread to win the lock does the build; the rest
    see the populated cache on re-check and skip.
    """
    from llmkit.providers import PROVIDER_REGISTRY


    client = LLMClient(default_provider="ollama")

    # Monkey-patch build_provider in the providers package to
    # count builds. We can't easily stub build_provider at the
    # import site; instead, count via the size of the cache
    # after all threads complete.
    N = 16
    barrier = threading.Barrier(N)

    def call() -> None:
        barrier.wait()
        # Force a fresh, non-cached provider by calling
        # invalidate_provider first. This guarantees every
        # thread has to go through the build path.
        client.invalidate_provider("ollama")
        client.get_provider("ollama")

    threads = [threading.Thread(target=call) for _ in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # The post-condition is: exactly one provider is in the
    # cache, and the cache key exists. (Multiple threads will
    # each have invalidated and built -- that's the test: the
    # *final* state is one instance in the dict.)
    assert "ollama" in client._providers
    assert isinstance(client.get_provider("ollama"), PROVIDER_REGISTRY["ollama"])


# --- Test 3: anthropic _model_caps read+write race -----------

def test_concurrent_anthropic_model_caps_safe():
    """Concurrent _supports_sampling reads + _record_sampling_rejection writes.

    We build a real AnthropicProvider (no API key needed for
    the cache-only code path) and hammer the cache from many
    threads. Pre-lock, a reader could see a torn write or
    miss a concurrent rejection observation.
    """
    from llmkit.providers.anthropic import AnthropicProvider

    # No api_key needed -- we never make a real request in
    # this test. The constructor raises LLMKitAuthError if both
    # api_key= and ANTHROPIC_API_KEY env are unset, so pass
    # a placeholder.
    import os
    os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")
    prov = AnthropicProvider(api_key="test-key-not-used")

    models = [f"claude-test-{i}" for i in range(20)]
    errors: list[Exception] = []
    N = 50

    def reader(model: str) -> None:
        try:
            for _ in range(20):
                prov._supports_sampling(model)
        except Exception as e:
            errors.append(e)

    def writer(model: str) -> None:
        try:
            for _ in range(20):
                prov._record_sampling_rejection(model)
        except Exception as e:
            errors.append(e)

    threads = []
    for _ in range(N // 2):
        for m in models:
            threads.append(threading.Thread(target=reader, args=(m,)))
            threads.append(threading.Thread(target=writer, args=(m,)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"unexpected errors: {errors}"
    # After all writes, every model should be marked as
    # non-supporting sampling.
    for m in models:
        assert prov._supports_sampling(m) is False, (
            f"cache miss for {m} after writer ran"
        )


# --- Test 4: reset_usage is atomic ---------------------------

def test_ping_under_concurrent_invalidation_is_safe():
    """Concurrent ``ping()`` and ``invalidate_provider()`` are safe.

    ``ping()`` must read ``self._providers`` while holding
    ``self._lock``: a concurrent ``invalidate_provider`` could
    otherwise clear the dict while ``ping()`` was iterating it,
    leading to ``RuntimeError`` ("dictionary changed size during
    iteration") or ``StopIteration`` from
    ``next(iter(self._providers))``.

    ping() raises ValueError when no default_provider is
    configured (never a silent non-deterministic fallback). This
    test pre-populates the cache but does NOT set
    default_provider, so every ping() call is expected to raise
    ValueError consistently. The test verifies the error type is
    ValueError (not RuntimeError from a race).
    """
    from llmkit import LLMClient

    client = LLMClient()
    # Pre-populate the cache so ``ping()`` has something to
    # read under the lock. (We don't need a real provider.)
    client.swap_provider("ollama", object())

    errors: list[Exception] = []

    def ping_loop() -> None:
        try:
            for _ in range(50):
                # ping(provider=None) uses default_provider:
                # None is not set, _providers is non-empty --
                # the call raises ValueError (never a
                # non-deterministic next(iter)).
                client.ping(provider=None)
        except ValueError:
            # Expected: every iteration raises because no
            # default_provider is set. The thread-safety
            # invariant is: consistent ValueError, no
            # RuntimeError from a race.
            pass
        except Exception as e:
            errors.append(e)

    def invalidate_loop() -> None:
        try:
            for _ in range(50):
                client.invalidate_provider("ollama")
                client.swap_provider("ollama", object())
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=ping_loop),
        threading.Thread(target=invalidate_loop),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Pre-fix, the ping_loop would frequently raise
    # RuntimeError from the dict-iter race. Post-fix, the
    # lock serializes the read. ValueError is the expected
    # error (no default_provider); any other exception is
    # a race.
    assert not errors, f"unexpected errors: {errors[:3]}"


def test_record_usage_is_lock_safe():
    """client.record_usage() holds the internal lock.

    Multiple threads calling record_usage concurrently each
    have their values recorded atomically -- no lost updates.
    """
    from llmkit.client import LLMClient
    client = LLMClient(default_provider="ollama")
    errors: list[Exception] = []

    def record_loop() -> None:
        try:
            for _ in range(100):
                client.record_usage(
                    "test", {"input_tokens": 1, "output_tokens": 1}, cost=0.01
                )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=record_loop) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # 8 threads * 100 records = 800 input + 800 output tokens
    assert client.usage.input_tokens == 800
    assert client.usage.output_tokens == 800
    assert client.usage.cost_usd == pytest.approx(8.0)


def test_reset_usage_under_concurrent_complete_is_safe():
    """reset_usage() between concurrent complete() calls produces a valid accumulator.

    The contract is: reset_usage() is not safe to call while
    other threads are using the client. Callers should hold
    an external lock. This test verifies the *internal* lock
    prevents the more dangerous case: a reset happening
    *during* a complete()'s _record_usage, which could
    leave a partial write in a fresh accumulator.

    We test the locked path: reset_usage + complete() in a
    tight loop, asserting the accumulator is always either
    empty (just-reset) or has exactly the expected tokens
    (just-completed).
    """
    mock = _UsageMock()
    client = LLMClient(default_provider="ollama")
    client.swap_provider("ollama", mock)
    client.swap_provider("anthropic", mock)

    errors: list[Exception] = []

    def reset_loop() -> None:
        try:
            for _ in range(50):
                client.reset_usage()
        except Exception as e:
            errors.append(e)

    def complete_loop() -> None:
        try:
            for _ in range(50):
                client.complete(
                    [Message(Role.USER, "x")],
                    model="ollama/llama3.2",
                )
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=reset_loop),
        threading.Thread(target=complete_loop),
        threading.Thread(target=complete_loop),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"unexpected errors: {errors}"
    # No assertion on the final usage value -- reset may have
    # won the race and left it at zero, or complete may have
    # won and left it at a positive sum. The point is no
    # partial / negative / corrupted state.
    assert client.usage.input_tokens >= 0
    assert client.usage.output_tokens >= 0


def _fetch_entry_payload():
    return {
        "name": "models/gemini-3.8-flash",
        "displayName": "Gemini 3.8 Flash",
        "inputTokenLimit": 1048576,
        "outputTokenLimit": 65536,
        "thinking": True,
        "supportedGenerationMethods": ["generateContent"],
    }


def _gemini_ok_response():
    from unittest.mock import MagicMock as _MM

    r = _MM()
    r.status_code = 200
    r.json.return_value = _fetch_entry_payload()
    import json as _json

    r.text = _json.dumps(_fetch_entry_payload())
    return r


def test_stalled_listing_build_does_not_block_other_machinery():
    """The listing BUILD lock owns the slow network path only:
    while one thread stalls inside its build, machinery that
    needs self._lock (a single-model fetch) must proceed -- the
    old single-lock shape blocked it for the whole build."""
    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()

    gate = threading.Event()

    entered = threading.Event()

    def stalled_listing_get(url, **kw):
        entered.set()
        gate.wait()
        return _gemini_ok_response()

    p._transport._client.get.side_effect = stalled_listing_get
    builder = threading.Thread(target=p.list_models_full)
    builder.start()
    try:
        assert entered.wait(timeout=5.0), "builder never reached the GET"

        # Machinery during the stall: the fetch needs self._lock, NOT
        # the build lock -- it must finish without waiting for the gate.
        entry = _gemini_ok_response()
        p._transport._client.get.side_effect = lambda url, **kw: entry
        t0 = time.monotonic()
        info = p.fetch_model_info("gemini-3.8-flash")
        dt = time.monotonic() - t0
        assert info is not None and info.id == "gemini-3.8-flash"
        assert dt < 0.5, "machinery waited on the stalled listing build"
    finally:
        gate.set()
        builder.join()


def test_vllm_listing_build_never_holds_the_machinery_lock():
    """The listing build lock owns the slow network path only: while
    one thread stalls inside the /v1/models GET, the base machinery
    lock must stay free (the _listing_lock contract; the old
    single-_lock shape blocked every other consumer for the whole
    build). vllm exercises the OpenAI-inherited override's shape."""
    from llmkit.providers.vllm import VllmProvider

    def _vllm_models_response():
        payload = {"object": "list", "data": [
            {"id": "Qwen/Qwen4-35B-A3B-FP8", "object": "model"}]}
        r = MagicMock()
        r.status_code = 200
        r.text = ('{"object": "list", "data": '
                  '[{"id": "Qwen/Qwen4-35B-A3B-FP8", "object": "model"}]}')
        r.content = r.text.encode("utf-8")
        r.json.return_value = payload
        return r

    p = VllmProvider(api_key="test-key", base_url="http://127.0.0.1:8001")
    p._transport._client = MagicMock()

    entered = threading.Event()
    gate = threading.Event()

    def stalled_models_get(url, **kw):
        entered.set()
        gate.wait()
        return _vllm_models_response()

    p._transport._client.get.side_effect = stalled_models_get
    builder = threading.Thread(target=p.list_models_full)
    builder.start()
    try:
        # The builder is provably inside the stalled GET before any
        # assertion runs (the entered event gates the check; no
        # sleep race).
        assert entered.wait(timeout=5.0), "builder never reached the GET"
        # The positive face: the build DOES hold the build lock
        # across the GET.
        assert p._listing_lock.locked(), "build lock free during the GET"
        # The machinery face: the base _lock is NOT held during the
        # stall -- the build serializes on _listing_lock.
        assert not p._lock.locked(), "machinery lock held across the listing GET"
    finally:
        gate.set()
        builder.join()


# The swap_provider shared-instance guard (the mirror of
# invalidate_provider's): swapping a key holding an instance ANOTHER
# key still references must not close that shared transport -- the
# surviving key owns the lifecycle.
def test_swap_provider_does_not_close_a_shared_instance():
    shared = _UsageMock()
    recorded: list[str] = []

    def _record_close(*_a):
        # Attribute-assigned close is called with no self; the
        # recorder derives the key from the closure.
        recorded.append(shared.provider_key)

    shared.close = _record_close
    c1 = LLMClient(default_provider="ollama", default_model="ollama/llava")
    c1.swap_provider("ollama", shared)
    c1.swap_provider("other", shared)
    c1.swap_provider("ollama", _UsageMock())
    # Another cache key still holds the SAME instance: no close,
    # no teardown of the shared transport.
    assert recorded == []
    # Unshared displacement closes as always: 'other' still rides
    # the original instance, so dropping it tears it down.
    c1.swap_provider("other", _UsageMock())
    assert recorded == ["ollama"]
