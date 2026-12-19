"""Regression pins for streaming/retry first-chunk hygiene.

The three behaviors pinned here:

- note_finally_exception: no exception -> no-op; GeneratorExit /
  non-Exception BaseException -> early_closed; other Exception ->
  errored. All six provider finally sites (ollama x2, gemini x2,
  anthropic x2, openai x1) call the shared helper.

- retry.py first-chunk non-retryable path: a non-retryable first
  chunk error (LLMKitAuthError, LLMKitQuotaError, ...) must
  close()/aclose() the (async) generator before re-raising, on
  both the sync and async paths (the live HTTP connection must
  not leak).

- retry.py async first-chunk path: the iterator is driven via
  ``anext(agen)`` (mirrors the sync twin's next(gen)); the direct
  ``__anext__`` dunder call is pinned absent.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Any

from llmkit.errors import (
    LLMKitAuthError,
    LLMKitProviderError,
    LLMKitQuotaError,
)
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.types import StreamChunk

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"


# --- note_finally_exception state machine ------------------------------------


def _note_under(exc_type: type | None) -> StreamLifecycle:
    """Run note_finally_exception() with exc_type active."""
    lc = StreamLifecycle("test")
    if exc_type is None:
        lc.note_finally_exception()
    else:
        try:
            raise exc_type("x")
        except exc_type:
            lc.note_finally_exception()
    return lc


def test_note_finally_no_exception_is_noop():
    """No active exception: nothing recorded (normal flow)."""
    lc = _note_under(None)
    assert lc.early_closed is False
    assert lc.errored is False
    # truncated_final_chunk() would yield (no clean exit, no error).
    assert lc.truncated_final_chunk() is not None


def test_note_finally_generator_exit_early_closes():
    """GeneratorExit (consumer abandoned): early_closed; the truncated
    marker must NOT be yielded."""
    lc = _note_under(GeneratorExit)
    assert lc.early_closed is True
    assert lc.truncated_final_chunk() is None


def test_note_finally_regular_exception_errored():
    """A regular Exception: errored; the caller is about to see it, so
    the truncated marker is noise."""
    lc = _note_under(ValueError)
    assert lc.errored is True
    assert lc.truncated_final_chunk() is None


def test_note_finally_baseexception_early_closes():
    """A non-Exception BaseException (KeyboardInterrupt, SystemExit,
    asyncio.CancelledError) must be early_closed, NOT left to yield a
    spurious truncated chunk while the real exception propagates."""
    for exc_type in (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        lc = _note_under(exc_type)
        assert lc.early_closed is True, f"{exc_type.__name__} not early_closed"
        assert lc.errored is False
        assert lc.truncated_final_chunk() is None


def test_all_finally_sites_use_shared_helper():
    """Every provider finally site calls note_finally_exception();
    no inline `sys.exc_info()[0] is GeneratorExit` checks remain in the
    provider code (the drift-prone pattern the helper replaced)."""
    import llmkit.providers.openai.sse as sse
    import llmkit.providers.ollama.provider as ollama
    import llmkit.providers.anthropic.provider as anthropic
    import llmkit.providers.gemini.provider as gemini

    for mod in (ollama, anthropic, gemini, sse):
        src = inspect.getsource(mod)
        assert "note_finally_exception" in src, f"{mod.__name__} missing helper"
        assert "sys.exc_info()[0] is GeneratorExit" not in src, (
            f"{mod.__name__} still has an inline GeneratorExit check; "
            f"route it through note_finally_exception()."
        )


def test_stream_integration_baseexception_suppresses_truncated():
    """End-to-end: a stream generator that hits a BaseException
    (asyncio.CancelledError) before its terminator must NOT yield the
    truncated marker -- the consumer sees the cancellation, not a
    spurious chunk after it."""

    async def flaky_stream(lc: StreamLifecycle):
        try:
            yield "partial"
            raise asyncio.CancelledError()
        finally:
            lc.note_finally_exception()
            truncated = lc.truncated_final_chunk()
            if truncated is not None:
                yield truncated

    async def drive():
        lc = StreamLifecycle("test")
        gen = flaky_stream(lc)
        chunks = []
        try:
            async for chunk in gen:
                chunks.append(chunk)
        except asyncio.CancelledError:
            pass
        return lc, chunks

    lc, chunks = asyncio.run(drive())
    # Only the "partial" chunk was seen; no truncated marker.
    assert len(chunks) == 1
    assert chunks[0] == "partial"
    assert lc.early_closed is True


# --- non-retryable first-chunk error closes the generator --------------------
#
# Builtin generator objects cannot have close()/aclose() monkey-patched
# (slots), so these use observable fake iterators that implement the
# same interface the retry loop drives (next() / __anext__() +
# close()/aclose()).


class _SyncFakeGen:
    """One-shot sync iterator: raises *exc* on first next(), or yields
    *chunk*. Tracks close() calls."""

    def __init__(self, exc: Exception | None = None, chunk: Any = None) -> None:
        self._exc = exc
        self._chunk = chunk
        self._done = False
        self.closed = False

    def __next__(self) -> Any:
        if self._exc is not None:
            exc, self._exc = self._exc, None
            raise exc
        if self._done:
            raise StopIteration
        self._done = True
        return self._chunk

    def close(self) -> None:
        self.closed = True


class _AsyncFakeGen:
    """One-shot async iterator: the async twin of _SyncFakeGen."""

    def __init__(self, exc: Exception | None = None, chunk: Any = None) -> None:
        self._exc = exc
        self._chunk = chunk
        self._done = False
        self.closed = False

    async def __anext__(self) -> Any:
        if self._exc is not None:
            exc, self._exc = self._exc, None
            raise exc
        if self._done:
            raise StopAsyncIteration
        self._done = True
        return self._chunk

    async def aclose(self) -> None:
        self.closed = True


def test_sync_non_retryable_first_chunk_closes_generator():
    """A non-retryable error on the first next() must close the
    generator deterministically (was: leaked until GC)."""
    import llmkit.retry as retry

    gen = _SyncFakeGen(exc=LLMKitAuthError("openai", 401, "bad key"))

    def open_stream() -> Any:
        return gen

    try:
        retry._retry_first_chunk_sync(
            log=logging.getLogger("test"),
            full_model="openai/gpt-5",
            base_wait=0.01,
            budget=1.0,
            max_retries=3,
            open_stream=open_stream,
        )
        raise AssertionError("expected LLMKitAuthError")
    except LLMKitAuthError:
        pass
    assert gen.closed, "generator was not closed on the non-retryable path"


def test_async_non_retryable_first_chunk_acloses_generator():
    """Async twin: a non-retryable error on the first __anext__()
    must aclose() the async generator."""
    import llmkit.retry as retry

    agen = _AsyncFakeGen(exc=LLMKitQuotaError("openai", 429, "out of funds"))

    # open_stream is a sync factory returning the (unstarted) async
    # generator -- the same contract _retry_first_chunk_async uses in
    # production (Callable[[], AsyncGenerator]).
    def open_stream() -> Any:
        return agen

    async def drive():
        return await retry._retry_first_chunk_async(
            log=logging.getLogger("test"),
            full_model="openai/gpt-5",
            base_wait=0.01,
            budget=1.0,
            max_retries=3,
            open_stream=open_stream,
        )

    try:
        asyncio.run(drive())
        raise AssertionError("expected LLMKitQuotaError")
    except LLMKitQuotaError:
        pass
    assert agen.closed, "async generator was not aclose'd on the non-retryable path"


def test_retryable_first_chunk_still_retries_and_closes():
    """The retryable path's existing behavior is unchanged: the
    abandoned generator from a failed attempt is closed, and the loop
    retries until the first chunk arrives."""
    import llmkit.retry as retry

    failed = _SyncFakeGen(exc=LLMKitProviderError("openai", None, "connection refused"))
    ok = _SyncFakeGen(chunk=StreamChunk(text="ok-chunk"))
    gens = [failed, ok]

    def open_stream() -> Any:
        return gens.pop(0)

    gen, chunk = retry._retry_first_chunk_sync(
        log=logging.getLogger("test"),
        full_model="openai/gpt-5",
        base_wait=0.0,
        budget=1.0,
        max_retries=3,
        open_stream=open_stream,
    )
    assert chunk.text == "ok-chunk"
    assert failed.closed, "abandoned generator from the failed attempt was not closed"
    assert ok.closed is False
    gen.close()


# --- anext() instead of __anext__ --------------------------------------------


def test_async_retry_uses_anext_protocol():
    """The async first-chunk path drives the iterator via anext()
    (the protocol), not a direct __anext__() dunder call."""
    import llmkit.retry as retry

    src = inspect.getsource(retry._retry_first_chunk_async)
    assert "await anext(agen)" in src, (
        "_retry_first_chunk_async must drive the iterator via anext(agen)."
    )
    assert "agen.__anext__()" not in src, (
        "_retry_first_chunk_async calls __anext__ directly; use "
        "anext(agen)."
    )


def test_stream_pre_yield_stamp_failure_closes_generator(monkeypatch):
    # The engine-stream backstop: a raise between first-chunk and
    # the first yield (reasoning stamping) must still close the
    # live generator -- the httpx connection cannot leak until GC.
    import pytest

    import llmkit.client_engine as ce

    from llmkit import LLMClient, Message, Role
    from llmkit.client_config import ClientConfig
    from llmkit.errors import LLMKitStreamError

    gen = _SyncFakeGen(chunk="first")

    class _Prov:
        provider_key = "ollama"

        def complete_stream(self, request):
            return gen

    c = LLMClient(config=ClientConfig(
        default_provider="ollama", default_model="ollama/llama3.2"))
    c.swap_provider("ollama", _Prov())

    def _boom(*a, **k):
        raise RuntimeError("stamp boom")

    monkeypatch.setattr(ce, "_stamp_reasoning_info", _boom)
    with pytest.raises(LLMKitStreamError):
        list(c.complete_stream([Message(Role.USER, "hi")], model="ollama/llama3.2"))
    assert gen.closed, "pre-yield stamp failure leaked the live generator"
