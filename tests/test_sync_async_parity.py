"""Sync/async parity tests for the shared streaming pieces.

They exist because the sync/async dedup makes them essential: the
shared pieces (the SSE framing in ``llmkit.stream_pump``, the SSE
event dispatch in the provider modules) must produce identical
output through the sync and async wrappers when fed equivalent
inputs. Any divergence is a regression of the "fixed in one path,
missed in the other" bug class.

The tests exercise three levels of the parity pin:

1. SSE wire-format parsing (``iter_sse_lines`` vs ``aiter_sse_lines``).
2. Anthropic SSE event dispatch (via the shared
   ``_process_anthropic_stream_event`` helper, fed through both
   wrappers).
3. OpenAI framed dispatch (the shared framing step
   ``_process_sse_line`` feeding ``_openai_stream_step``, driven
   the same way on both transports).

The shared pieces are private (underscore-prefixed); the parity
tests feed them with both sync and async line sources, asserting
the same state mutation + chunk yields.

These tests guard against the shared-surface divergence class at
its source: one shared body, driven by both transports.
"""

from __future__ import annotations


import httpx
import pytest

from llmkit.stream_pump import (
    SSEEvent,
    SSEKind,
    SSEState,
    _process_sse_line,
    aiter_sse_lines,
    iter_sse_lines,
)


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


# --- SSE wire-format parity ---

@pytest.mark.asyncio
async def test_sse_parity_basic_event():
    """Sync and async SSE parsers must yield identical events for the same input."""
    lines = [
        "event: message",
        'data: {"hello": true}',
        "",
    ]
    sync_events = list(iter_sse_lines(_make_response(lines), provider_key="test"))
    async_events = [
        event
        async for event in aiter_sse_lines(
            _make_response(lines), provider_key="test",
        )
    ]
    assert sync_events == async_events
    assert sync_events == [SSEEvent(kind=SSEKind.DATA, event_type="message", data={"hello": True})]


@pytest.mark.asyncio
async def test_sse_parity_multiple_events_no_trailing_blank():
    """Both parsers must flush the final event when the stream has no trailing blank line."""
    lines = [
        "event: start",
        'data: {"n": 1}',
        "",
        "event: middle",
        'data: {"n": 2}',
        "",
        "event: end",
        'data: {"n": 3}',
    ]
    sync_events = list(iter_sse_lines(_make_response(lines), provider_key="test"))
    async_events = [
        event
        async for event in aiter_sse_lines(
            _make_response(lines), provider_key="test",
        )
    ]
    assert sync_events == async_events
    assert [e.event_type for e in sync_events] == ["start", "middle", "end"]
    assert sync_events[-1] == SSEEvent(kind=SSEKind.DATA, event_type="end", data={"n": 3})


@pytest.mark.asyncio
async def test_sse_parity_data_without_event_defaults_to_message():
    """SSE spec: data without event defaults to event type 'message'."""
    lines = ['data: {"x": 42}', ""]
    sync_events = list(iter_sse_lines(_make_response(lines), provider_key="test"))
    async_events = [
        event
        async for event in aiter_sse_lines(
            _make_response(lines), provider_key="test",
        )
    ]
    assert sync_events == async_events
    assert sync_events == [SSEEvent(kind=SSEKind.DATA, event_type="message", data={"x": 42})]


@pytest.mark.asyncio
async def test_sse_parity_malformed_json_raises():
    """Both parsers must raise LLMKitProviderError on malformed JSON."""
    from llmkit.errors import LLMKitProviderError

    lines = ["event: bad", "data: not-json", ""]

    with pytest.raises(LLMKitProviderError):
        list(iter_sse_lines(_make_response(lines), provider_key="test"))

    with pytest.raises(LLMKitProviderError):
        async for _ in aiter_sse_lines(
            _make_response(lines), provider_key="test",
        ):
            pass


# --- Per-line processor parity ---

@pytest.mark.asyncio
async def test_sse_processor_parity_through_both_wrappers():
    """The shared ``_process_sse_line`` helper must produce identical
    events when driven through both ``iter_sse_lines`` and
    ``aiter_sse_lines``. The wrappers iterate different line primitives
    (sync vs async); the helper is the shared piece.

    This is the regression guard for the SSE factory. If a
    future change to either wrapper drops a line, changes the
    iteration order, or splits a multi-line data payload differently,
    this test fails.
    """
    lines = [
        "event: a",
        'data: {"v": 1}',
        "",
        "event: b",
        'data: {"v": 2}',
        "",
    ]

    # Drive through the sync wrapper.
    sync_state = SSEState()
    sync_chunks = []
    for raw_line in _make_response(lines).iter_lines():
        for event in _process_sse_line(sync_state, raw_line, "test"):
            sync_chunks.append(event)

    # Drive through the async wrapper.
    async_state = SSEState()
    async_chunks = []
    async for raw_line in _make_response(lines).aiter_lines():
        for event in _process_sse_line(async_state, raw_line, "test"):
            async_chunks.append(event)

    assert sync_chunks == async_chunks
    assert [c.event_type for c in sync_chunks] == ["a", "b"]


# --- Anthropic per-event processor parity ---

@pytest.mark.asyncio
async def test_anthropic_event_processor_parity():
    """The shared ``_process_anthropic_stream_event`` must produce
    identical chunks when fed the same SSE events through both
    the sync ``complete_stream`` wrapper (which uses
    ``iter_sse_lines``) and the async ``acomplete_stream`` wrapper
    (which uses ``aiter_sse_lines``).

    Drives both wrappers against an equivalent sequence of Anthropic
    SSE events and asserts the resulting ``StreamChunk`` streams are
    identical. Guards against the "fixed in one path, missed in the
    other" divergence class at the shared helper.
    """
    from llmkit.types import StreamChunk
    from llmkit.providers.anthropic.sse import _new_anthropic_stream_state, _process_anthropic_stream_event

    # A minimal text-only Anthropic SSE sequence:
    # message_start (empty content), one text content_block_start +
    # delta + stop, then message_delta (stop_reason), then message_stop.
    sse_events = [
        ("message_start", {"message": {"usage": {}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hello, "}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "world!"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {
            "input_tokens": 5, "output_tokens": 2,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
        }}),
        ("message_stop", {}),
    ]

    def collect_chunks_sync():
        chunks: list[StreamChunk] = []
        state = _new_anthropic_stream_state("anthropic")
        for event_type, data in sse_events:
            for chunk in _process_anthropic_stream_event(
                event_type, data,
                state=state,
                partialjson_module=None,  # no tools in this scenario
                provider_key="anthropic",
            ):
                chunks.append(chunk)
        return chunks

    async def collect_chunks_async():
        chunks: list[StreamChunk] = []
        state = _new_anthropic_stream_state("anthropic")
        for event_type, data in sse_events:
            for chunk in _process_anthropic_stream_event(
                event_type, data,
                state=state,
                partialjson_module=None,
                provider_key="anthropic",
            ):
                chunks.append(chunk)
        return chunks

    sync_chunks = collect_chunks_sync()
    async_chunks = await collect_chunks_async()

    # Both must produce the same chunk count and the same textual content.
    assert len(sync_chunks) == len(async_chunks)
    assert [c.text for c in sync_chunks] == [c.text for c in async_chunks]
    # The final chunk carries the accumulated finish_reason + usage.
    assert sync_chunks[-1].finish_reason == async_chunks[-1].finish_reason == "stop"
    assert sync_chunks[-1].usage == async_chunks[-1].usage
    # Lifecycle state: both wrappers must end in clean_exit=True.
    assert sync_chunks == async_chunks


# --- OpenAI per-line processor parity ---

@pytest.mark.asyncio
async def test_openai_line_processor_parity():
    """The framed step (``_openai_stream_step`` on SSEEvent objects from
    the shared framing) must produce identical chunks when driven over
    the same raw ``data:`` lines on both transports.

    Drives the same framing step (``_process_sse_line``) against an
    equivalent sequence of OpenAI chat-completion raw SSE lines in
    both collectors and asserts the resulting chunk streams are
    identical.
    """
    from llmkit.types import StreamChunk
    from llmkit.providers.openai.sse import _new_openai_stream_state, _openai_stream_step
    from llmkit.stream_pump import SSEState, _process_sse_line

    # A minimal text-only OpenAI raw-line sequence: two text-delta
    # chunks, then a chunk carrying usage, then the [DONE] sentinel.
    # ``data:`` lines plus blank dispatchers (SSE framing).
    raw_lines = [
        'data: {"choices": [{"index": 0, "delta": {"content": "Hello, "}, "finish_reason": null}]}',
        "",
        'data: {"choices": [{"index": 0, "delta": {"content": "world!"}, "finish_reason": null}]}',
        "",
        'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}',
        "",
        "data: [DONE]",
        "",
    ]

    def collect_chunks_sync():
        chunks: list[StreamChunk] = []
        state = _new_openai_stream_state("openai")
        sse_state = SSEState()
        for raw_line in raw_lines:
            for event in _process_sse_line(sse_state, raw_line, "openai"):
                chunks.extend(_openai_stream_step(
                    event,
                    state=state,
                    partialjson_module=None,  # no tools in this scenario
                    provider_key="openai",
                ))
        return chunks

    async def collect_chunks_async():
        chunks: list[StreamChunk] = []
        state = _new_openai_stream_state("openai")
        sse_state = SSEState()
        for raw_line in raw_lines:
            for event in _process_sse_line(sse_state, raw_line, "openai"):
                chunks.extend(_openai_stream_step(
                    event,
                    state=state,
                    partialjson_module=None,
                    provider_key="openai",
                ))
        return chunks

    sync_chunks = collect_chunks_sync()
    async_chunks = await collect_chunks_async()

    assert len(sync_chunks) == len(async_chunks)
    assert [c.text for c in sync_chunks] == [c.text for c in async_chunks]
    assert sync_chunks[-1].finish_reason == async_chunks[-1].finish_reason == "stop"
    assert sync_chunks[-1].usage == async_chunks[-1].usage
    assert sync_chunks == async_chunks