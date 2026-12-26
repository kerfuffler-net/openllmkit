"""Cure pins: the stream session's preserve/overflow faces,
the empty-stream retry rung, the SSE object contract, and the
synthesized content-block index."""

from __future__ import annotations

import asyncio
import logging

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitLifecycleError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitStreamTextOverflowError,
)
from llmkit.stream_pump import SSEEvent, _parse_sse_event
from llmkit.stream_session import _StreamSession
from llmkit.types import StreamChunk


def _session(text: str = "", max_stream_text: int | None = 2_000_000):
    s = _StreamSession("stub", "m", max_stream_text=max_stream_text)
    if text:
        s.note_chunk(StreamChunk(text=text, raw={}))
    return s


class TestWrapErrorPreservesCallerFixableFaults:
    """A caller-fixable fault never reclassifies as a retryable
    stream error: it passes through typed and non-retryable."""

    def test_request_error_passes_through_type(self):
        err = LLMKitRequestError("bad messages shape")
        assert _session().wrap_error(err) is err

    def test_configuration_error_passes_through_type(self):
        err = LLMKitConfigurationError("bad config")
        assert _session().wrap_error(err) is err

    def test_lifecycle_error_passes_through_type(self):
        err = LLMKitLifecycleError("client closed")
        assert _session().wrap_error(err) is err


class TestStreamTextCap:
    def test_overflow_refuses_typed_and_rides_the_buffer_whole(self):
        """The recovery payload is content, never capped: the error
        carries the accumulated buffer whole."""
        s = _session(max_stream_text=10)
        s.note_chunk(StreamChunk(text="12345", raw={}))
        with pytest.raises(LLMKitStreamTextOverflowError) as ei:
            s.note_chunk(StreamChunk(text="6789AB", raw={}))
        assert ei.value.partial_text == "123456789AB"

    def test_none_cap_is_unbounded(self):
        s = _session(max_stream_text=None)
        s.note_chunk(StreamChunk(text="x" * 100, raw={}))
        assert s.partial_text == "x" * 100


def _open_factory_sync(empties: int):
    calls = {"n": 0}

    def open_stream():
        calls["n"] += 1
        if calls["n"] <= empties:
            def gen():
                return
                yield  # pragma: no cover
            return gen()

        def gen():
            yield StreamChunk(text="ok", raw={})
        return gen()

    return open_stream, calls


def _open_factory_async(empties: int):
    calls = {"n": 0}

    def open_stream():
        calls["n"] += 1
        if calls["n"] <= empties:
            async def agen():
                return
                yield  # pragma: no cover
            return agen()

        async def agen():
            yield StreamChunk(text="ok", raw={})
        return agen()

    return open_stream, calls


class TestEmptyStreamRetryRung:
    def test_sync_rung_recovers_within_budget(self, monkeypatch):
        import llmkit.retry as R
        monkeypatch.setattr(R.time, "sleep", lambda s: None)
        open_stream, calls = _open_factory_sync(2)
        gen, first = R._retry_first_chunk_sync(
            logging.getLogger("pin"), "mock/a", 0.01, 5.0, 3, open_stream)
        assert first.text == "ok"
        assert calls["n"] == 3
        gen.close()

    def test_sync_rung_exhausts_loud(self, monkeypatch, caplog):
        import llmkit.retry as R
        monkeypatch.setattr(R.time, "sleep", lambda s: None)

        def open_stream():
            def gen():
                return
                yield  # pragma: no cover
            return gen()

        with pytest.raises(LLMKitProviderError, match="no chunks"):
            R._retry_first_chunk_sync(
                logging.getLogger("pin"), "mock/a", 0.01, 5.0, 1, open_stream)
        assert any(
            "failed after" in r.getMessage() and "no chunks" in r.getMessage()
            for r in caplog.records
        )

    def test_async_rung_recovers_within_budget(self, monkeypatch):
        import llmkit.retry as R
        monkeypatch.setattr(R.asyncio, "sleep", _nosleep)

        async def _main():
            open_stream, calls = _open_factory_async(1)
            agen, first = await R._retry_first_chunk_async(
                logging.getLogger("pin"), "mock/a", 0.01, 5.0, 3, open_stream)
            await agen.aclose()
            return calls["n"], first.text

        n, txt = asyncio.run(_main())
        assert n == 2
        assert txt == "ok"


async def _nosleep(_s: float) -> None:
    return None


class TestSSEObjectContract:
    def test_a_scalar_data_frame_refuses_typed(self):
        with pytest.raises(LLMKitMalformedResponseError, match="not a JSON object"):
            _parse_sse_event("message", ['"oops"'], "stub")

    def test_a_list_data_frame_refuses_typed(self):
        with pytest.raises(LLMKitMalformedResponseError, match="not a JSON object"):
            _parse_sse_event("message", ["[1, 2]"], "stub")

    def test_an_object_data_frame_rides_whole(self):
        ev = _parse_sse_event("message", ['{"a": 1}'], "stub")
        assert ev == SSEEvent(kind=ev.kind, event_type="message", data={"a": 1})
        assert ev.data == {"a": 1}


class TestSynthesizedBlockIndex:
    def _start(self, data, open_blocks):
        from llmkit.providers.anthropic.sse import _handle_content_block_start
        return _handle_content_block_start(data, open_blocks, "anthropic")

    def test_absent_index_synthesizes_and_logs(self, caplog):
        open_blocks: dict = {}
        with caplog.at_level(logging.WARNING,
                             logger="llmkit.providers.anthropic"):
            self._start({"content_block": {"type": "text"}}, open_blocks)
        assert 0 in open_blocks
        assert open_blocks[0]["type"] == "text"
        assert any(
            "no index" in r.getMessage()
            for r in caplog.records
            if r.name == "llmkit.providers.anthropic"
        )

    def test_sequential_synthesis_skips_declared_slots(self):
        open_blocks: dict = {}
        self._start({"content_block": {"type": "text"}, "index": 5},
                    open_blocks)
        self._start({"content_block": {"type": "text"}}, open_blocks)
        assert set(open_blocks) == {5, 6}


def test_client_carries_max_stream_text():
    from llmkit import LLMClient
    c = LLMClient(default_provider="mock", default_model="mock/helmsman",
                  max_stream_text=7)
    assert c._max_stream_text == 7
    c2 = LLMClient(default_provider="mock", default_model="mock/helmsman")
    assert c2._max_stream_text == 2_000_000


def test_stream_error_merge_keeps_the_provider_own_copy():
    """wrap_error merges instead of overwriting: the session's
    accumulated buffer (the text the caller already saw) rides
    first, the provider's unyielded copy follows -- chronological,
    nothing lost."""
    from llmkit.errors import LLMKitStreamError

    s = _session()
    s.note_chunk(StreamChunk(text="session buffer", raw={}))
    err = LLMKitStreamError("anthropic", None, "boom",
                            partial_text="own copy")
    wrapped = s.wrap_error(err)
    assert wrapped is err
    assert err.partial_text == "session bufferown copy"

    empty = _session()
    err2 = LLMKitStreamError("anthropic", None, "boom",
                             partial_text="own copy")
    wrapped2 = empty.wrap_error(err2)
    assert wrapped2 is err2
    assert err2.partial_text == "own copy"


class TestWrapErrorPreservesProviderStatus:
    """The wrap carries the ORIGINAL provider status: the retry
    classifier reads the truth (a permanent 4xx stays non-retryable;
    a transient transport face keeps its retryable read). The
    recovery payload still rides whole."""

    def test_permanent_4xx_keeps_its_status(self):
        from llmkit.errors import LLMKitStreamError

        err = LLMKitProviderError("p", 404, "model not found")
        wrapped = _session().wrap_error(err)
        assert isinstance(wrapped, LLMKitStreamError)
        assert wrapped.status == 404
        assert wrapped.partial_text == ""

    def test_transport_face_keeps_none(self):
        from llmkit.errors import LLMKitStreamError

        err = LLMKitProviderError("p", None, "connection reset")
        wrapped = _session().wrap_error(err)
        assert isinstance(wrapped, LLMKitStreamError)
        assert wrapped.status is None

    def test_untyped_face_rides_none(self):
        from llmkit.errors import LLMKitStreamError

        wrapped = _session().wrap_error(RuntimeError("boom"))
        assert isinstance(wrapped, LLMKitStreamError)
        assert wrapped.status is None

    def test_wrap_carries_a_declared_retryability(self):
        from llmkit.stream_template import _UnnamedHookFaceError

        err = _UnnamedHookFaceError("p", None, "stream pump failed: boom")
        wrapped = _session().wrap_error(err)
        assert wrapped.retryable is False


def test_wrap_error_merge_is_idempotent_for_reused_instances():
    # A scripted stream error is REUSED across streams (the mock's
    # identity contract): the second session's merge never prepends
    # the first pass's merged text again -- one instance merges at
    # most once (the accumulation face never corrupts the recovery
    # payload).
    from llmkit.errors import LLMKitStreamError

    err = LLMKitStreamError(
        "anthropic", None, "boom", partial_text="own copy")

    first = _session()
    first.note_chunk(StreamChunk(text="first buffer", raw={}))
    assert first.wrap_error(err) is err
    assert err.partial_text == "first bufferown copy"

    second = _session()
    second.note_chunk(StreamChunk(text="second buffer", raw={}))
    assert second.wrap_error(err) is err
    # Identity preserved, merged AT MOST ONCE: the first session's
    # merged payload stays (the second wrap never re-prepends), so
    # the recovery payload never accumulates.
    assert err.partial_text == "first bufferown copy"
