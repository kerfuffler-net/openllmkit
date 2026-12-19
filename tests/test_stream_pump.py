"""Tests for stream_pump SSE framing.

Covers the critical double-yield bug in aiter_sse_lines.
and basic sync/async parity for iter_sse_lines.
"""

from __future__ import annotations


import httpx
import pytest

from llmkit.stream_pump import (
    SSEEvent,
    SSEKind,
    aiter_sse_lines,
    iter_sse_lines,
)


def _ev(event_type, data):
    """A DATA-frame SSEEvent (the common expected shape)."""
    return SSEEvent(kind=SSEKind.DATA, event_type=event_type, data=data)


def _done(event_type="message"):
    """The [DONE] terminator (observable, data=None)."""
    return SSEEvent(kind=SSEKind.DONE, event_type=event_type, data=None)


def _make_response(lines: list[str]) -> httpx.Response:
    """Build a fake httpx.Response whose iter_lines yields the given lines."""
    content = "\n".join(lines) + "\n"
    resp = httpx.Response(
        status_code=200,
        content=content.encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )
    # httpx.Response.iter_lines requires the response to be stream-able;
    # use the raw bytes directly.
    resp._stream = httpx._content.ByteStream(content.encode("utf-8"))
    return resp


# --- Sync iter_sse_lines ---

def test_sync_basic_event():
    lines = ["event: message", "data: {\"hello\": true}", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("message", {"hello": True})]


def test_sync_no_trailing_blank_line():
    """Stream ends without trailing blank line -- flush should fire exactly once."""
    lines = ["event: done", "data: {\"ok\": 1}"]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("done", {"ok": 1})]


def test_sync_multiple_events():
    lines = [
        "event: start", "data: {\"n\": 1}", "",
        "event: end", "data: {\"n\": 2}", "",
    ]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert len(events) == 2
    assert events[0] == _ev("start", {"n": 1})
    assert events[1] == _ev("end", {"n": 2})


def test_sync_data_without_event_defaults_to_message():
    lines = ["data: {\"x\": 42}", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("message", {"x": 42})]


def test_sync_ignores_comments_and_id():
    lines = [": comment", "id: abc123", "event: ping", "data: {}", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("ping", {})]


def test_sync_multiline_data():
    # SSE multi-line data is joined with \n and parsed as one JSON value
    lines = ["event: chunk", "data: {\"a\": 1,", "data: \"b\": 2}", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert len(events) == 1
    assert events[0].event_type == "chunk"
    assert events[0].data == {"a": 1, "b": 2}


def test_sync_malformed_json_raises():
    lines = ["event: bad", "data: not-json", ""]
    resp = _make_response(lines)
    from llmkit.errors import LLMKitProviderError
    with pytest.raises(LLMKitProviderError):
        list(iter_sse_lines(resp, provider_key="test"))


def test_sync_data_no_space_after_colon():
    # The SSE spec makes the space after the colon optional;
    # ``data:{...}`` is the same field as ``data: {...}``. The old
    # startswith("data: ") check silently dropped the space-less form.
    lines = ["event:chunk", "data:{\"x\": 1}", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("chunk", {"x": 1})]


def test_sync_mixed_space_and_no_space_frames():
    # Both spellings interleaved in one stream must both dispatch.
    lines = [
        "data: {\"n\": 1}", "",
        "data:{\"n\": 2}", "",
    ]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("message", {"n": 1}), _ev("message", {"n": 2})]


def test_sync_done_frame_is_not_an_error():
    # A literal non-JSON ``data: [DONE]`` frame must not crash with
    # LLMKitProviderError: it surfaces as an OBSERVABLE kind=DONE event
    # (data=None), not a swallowed None.
    lines = ["data: {\"n\": 1}", "", "data: [DONE]", ""]
    resp = _make_response(lines)
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [_ev("message", {"n": 1}), _done()]


@pytest.mark.asyncio
async def test_async_data_no_space_after_colon():
    # Async mirror of the space-less colon case.
    lines = ["data:{\"x\": 1}", ""]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert events == [SSEEvent(kind=SSEKind.DATA, event_type="message", data={"x": 1})]


@pytest.mark.asyncio
async def test_async_done_frame_is_not_an_error():
    # Async mirror of the [DONE] case.
    lines = ["data: {\"n\": 1}", "", "data: [DONE]", ""]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert events == [_ev("message", {"n": 1}), _done()]


def test_sync_empty_stream():
    resp = _make_response([])
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == []


# --- Async aiter_sse_lines ---

async def _aiter_lines(resp: httpx.Response, provider_key: str = "test"):
    """Collect all events from aiter_sse_lines into a list."""
    events = []
    async for event in aiter_sse_lines(resp, provider_key=provider_key):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_async_basic_event():
    lines = ["event: message", "data: {\"hello\": true}", ""]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert events == [_ev("message", {"hello": True})]


@pytest.mark.asyncio
async def test_async_no_trailing_blank_line_no_double_yield():
    """Critical regression test: stream ending without trailing blank line
    must yield exactly ONE event, not two.
    """
    lines = ["event: done", "data: {\"ok\": 1}"]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert events == [_ev("done", {"ok": 1})]
    assert len(events) == 1, "Double-yield bug: event emitted twice"


@pytest.mark.asyncio
async def test_async_multiple_events():
    lines = [
        "event: start", "data: {\"n\": 1}", "",
        "event: end", "data: {\"n\": 2}", "",
    ]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert len(events) == 2
    assert events[0] == _ev("start", {"n": 1})
    assert events[1] == _ev("end", {"n": 2})


@pytest.mark.asyncio
async def test_async_data_without_event_defaults_to_message():
    lines = ["data: {\"x\": 42}", ""]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert events == [_ev("message", {"x": 42})]


@pytest.mark.asyncio
async def test_async_empty_stream():
    resp = _make_response([])
    events = await _aiter_lines(resp)
    assert events == []


@pytest.mark.asyncio
async def test_async_malformed_json_raises():
    lines = ["event: bad", "data: not-json", ""]
    resp = _make_response(lines)
    from llmkit.errors import LLMKitProviderError
    with pytest.raises(LLMKitProviderError):
        await _aiter_lines(resp)


@pytest.mark.asyncio
async def test_async_multiline_data():
    # SSE multi-line data is joined with \n and parsed as one JSON value
    lines = ["event: chunk", "data: {\"a\": 1,", "data: \"b\": 2}", ""]
    resp = _make_response(lines)
    events = await _aiter_lines(resp)
    assert len(events) == 1
    assert events[0].event_type == "chunk"
    assert events[0].data == {"a": 1, "b": 2}


# --- Sync/async parity ---

@pytest.mark.asyncio
async def test_sync_async_parity_no_trailing_blank():
    """Both sync and async must produce identical results for the same input,
    including the no-trailing-blank-line edge case."""
    lines = ["event: a", "data: {\"v\": 1}", "", "event: b", "data: {\"v\": 2}", ""]
    sync_resp = _make_response(lines)
    async_resp = _make_response(lines)
    sync_events = list(iter_sse_lines(sync_resp, provider_key="test"))
    async_events = await _aiter_lines(async_resp)
    assert sync_events == async_events


# --- The bounded line source (single-giant-line face) ---


def test_a_never_terminated_giant_line_refuses_typed():
    """Chunks that never carry a newline cannot buffer without bound:
    the bounded byte splitter refuses once the unterminated buffer
    crosses the line ceiling -- the face the framing caps cannot see
    (a TERMINATED giant line is the framing payload cap's own face).
    """
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.stream_pump import _MAX_LINE_BYTES

    data = "x" * (_MAX_LINE_BYTES + 16)
    resp = httpx.Response(
        status_code=200,
        content=data.encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )
    with pytest.raises(LLMKitMalformedResponseError, match="byte cap"):
        list(iter_sse_lines(resp, provider_key="test"))


def test_crlf_terminated_lines_frame_identically():
    """CRLF line terminators are spec-legal and split at the byte
    layer: framing matches the LF wire, and no carriage return rides
    the event's fields."""
    resp = httpx.Response(
        status_code=200,
        content=b'event: chunk\r\ndata: {"a": 1}\r\n\r\n',
        headers={"content-type": "text/event-stream"},
    )
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert len(events) == 1
    assert events[0].event_type == "chunk"
    assert events[0].data == {"a": 1}


def test_a_lines_only_double_rides_the_line_primitive():
    """A non-Response double faking only iter_lines keeps working: the
    bounded splitter is the real-httpx face, the primitive is the
    double's own face."""
    from unittest.mock import MagicMock

    fake = MagicMock()
    fake.iter_lines.return_value = iter(
        ["event: e", 'data: {"v": 2}', ""])
    events = list(iter_sse_lines(fake, provider_key="test"))
    assert [e.event_type for e in events] == ["e"]
    assert events[0].data == {"v": 2}


def test_ndjson_never_terminated_giant_line_refuses_typed():
    """The bounded splitter serves both wire formats: an NDJSON framing
    refuses a never-terminated giant line the same way."""
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.stream_pump import _MAX_LINE_BYTES, iter_ndjson_lines

    data = "x" * (_MAX_LINE_BYTES + 16)
    resp = httpx.Response(
        status_code=200,
        content=data.encode("utf-8"),
        headers={"content-type": "application/x-ndjson"},
    )
    with pytest.raises(LLMKitMalformedResponseError, match="byte cap"):
        list(iter_ndjson_lines(resp, provider_key="test"))


# --- Splitter spec-law pins (CR/CRLF set, chunk boundaries, the async twin) ---


def test_a_bare_cr_terminators_split_across_chunks():
    """Bare CR is a spec-legal terminator: lines split at CR whatever
    the chunk boundaries look like, and a CR at the buffer's tail
    waits correctly (a lone trailing CR is a complete terminator at
    stream end)."""
    from llmkit.stream_pump import iter_sse_lines as _iter

    resp = httpx.Response(
        status_code=200,
        content=iter([b"event: ch", b'urk\rdata: {"', b'a": 2', b"}\r\r"]),
        headers={"content-type": "text/event-stream"},
    )
    events = list(_iter(resp, provider_key="test"))
    assert len(events) == 1
    assert events[0].event_type == "churk"
    assert events[0].data == {"a": 2}


def test_an_over_cap_terminated_line_in_one_chunk_refuses_typed():
    """The cap is per line, not per chunk face: a terminated line over
    the ceiling refuses even when one chunk carries it whole."""
    from llmkit.errors import LLMKitMalformedResponseError

    resp = httpx.Response(
        status_code=200,
        content=b"data: " + b"x" * 999_996 + b"\n",
        headers={"content-type": "text/event-stream"},
    )
    with pytest.raises(LLMKitMalformedResponseError, match="byte cap"):
        list(iter_sse_lines(resp, provider_key="test"))


@pytest.mark.asyncio
async def test_an_async_never_terminated_giant_line_refuses_typed():
    """The async splitter twin carries the same per-line bound."""
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.stream_pump import _MAX_LINE_BYTES, aiter_sse_lines

    data = "x" * (_MAX_LINE_BYTES + 16)
    resp = httpx.Response(
        status_code=200,
        content=data.encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )
    with pytest.raises(LLMKitMalformedResponseError, match="byte cap"):
        [e async for e in aiter_sse_lines(resp, provider_key="test")]


@pytest.mark.asyncio
async def test_async_crlf_frames_match_the_sync_twin():
    """The async twin splits the same terminator set as the sync face."""
    from llmkit.stream_pump import aiter_sse_lines

    resp = httpx.Response(
        status_code=200,
        content=b'event: a\r\ndata: {"v": 1}\r\n\r\n',
        headers={"content-type": "text/event-stream"},
    )
    events = [e async for e in aiter_sse_lines(resp, provider_key="test")]
    assert events[0].event_type == "a"
    assert events[0].data == {"v": 1}
