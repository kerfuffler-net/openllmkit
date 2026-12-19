"""Typed SSE events + typed state.

One frozen SSEEvent type (the kind enum includes DONE, data explicitly typed) plus a small typed state object replacing the convention-keyed dict. The [DONE] terminator becomes a first-class OBSERVABLE event instead of a None conflated with 'empty/unparsable'; providers observe it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import httpx
import pytest

from llmkit import stream_pump
from llmkit.stream_pump import SSEEvent, SSEKind, SSEState, iter_sse_lines


def _make_response(lines: list[str]) -> httpx.Response:
    content = "\n".join(lines) + "\n"
    resp = httpx.Response(
        status_code=200,
        content=content.encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )
    resp._stream = httpx._content.ByteStream(content.encode("utf-8"))
    return resp


def test_the_event_is_frozen_and_typed() -> None:
    ev = SSEEvent(kind=SSEKind.DATA, event_type="message", data={"x": 1})
    assert (ev.kind, ev.event_type, ev.data) == (SSEKind.DATA, "message", {"x": 1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.data = None  # type: ignore[misc]


def test_the_kind_enum_is_data_and_done() -> None:
    assert {k.name for k in SSEKind} == {"DATA", "DONE"}


def test_iter_sse_lines_yields_typed_events() -> None:
    resp = _make_response(["event: message", 'data: {"hello": true}', ""])
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events == [
        SSEEvent(kind=SSEKind.DATA, event_type="message", data={"hello": True})
    ]


def test_the_done_terminator_is_observable() -> None:
    # THE L4 pin: `data: [DONE]` used to be swallowed as data=None,
    # indistinguishable from an empty/unparsable frame. It is now a
    # first-class DONE event any consumer (truncation markers) sees.
    resp = _make_response(['data: {"n": 1}', "", "data: [DONE]", ""])
    events = list(iter_sse_lines(resp, provider_key="test"))
    assert events[0] == SSEEvent(
        kind=SSEKind.DATA, event_type="message", data={"n": 1}
    )
    assert events[1].kind is SSEKind.DONE
    assert events[1].data is None


@pytest.mark.asyncio
async def test_the_done_terminator_is_observable_async() -> None:
    from llmkit.stream_pump import aiter_sse_lines

    resp = _make_response(['data: {"n": 1}', "", "data: [DONE]", ""])
    events = []
    async for ev in aiter_sse_lines(resp, provider_key="test"):
        events.append(ev)
    assert [e.kind for e in events] == [SSEKind.DATA, SSEKind.DONE]


def test_the_state_object_replaces_the_dict() -> None:
    # The convention-keyed dict is gone; _new_sse_state is deleted
    # (the no-shims law). SSEState is the one state type.
    assert not hasattr(stream_pump, "_new_sse_state")
    state = SSEState()
    assert state.current_event is None
    assert state.data_buf == []


def test_the_line_step_takes_the_typed_state() -> None:
    from llmkit.stream_pump import _process_sse_line

    state = SSEState()
    assert list(_process_sse_line(state, "event: a", "test")) == []
    assert state.current_event == "a"
    assert list(_process_sse_line(state, 'data: {"v": 1}', "test")) == []
    out = list(_process_sse_line(state, "", "test"))
    assert out == [SSEEvent(kind=SSEKind.DATA, event_type="a", data={"v": 1})]


def test_the_consumers_read_the_typed_event() -> None:
    # Anthropic + Gemini wiring reads evt.event_type / evt.data; the
    # tuple positional convention (evt[0] / evt[1]) is dead.
    root = Path(__file__).resolve().parents[1]
    a = (root / "src/llmkit/providers/anthropic/provider.py").read_text()
    g = (root / "src/llmkit/providers/gemini/provider.py").read_text()
    assert "evt[0]" not in a and "evt[1]" not in a
    assert "evt.event_type" in a and "evt.data" in a
    assert "evt[1]" not in g and "evt.data" in g


def test_a_done_frame_is_a_no_op_for_the_shared_consumers() -> None:
    # The terminator observation is the provider's call: anthropic and
    # gemini end their streams on message_stop / finishReason, so a
    # DONE frame (data=None) through their step helpers yields
    # nothing -- cleanly, not with an AttributeError.
    from llmkit.providers.anthropic.sse import (
        _new_anthropic_stream_state,
        _process_anthropic_stream_event,
    )
    from llmkit.providers.gemini.provider import _step_gemini_sse_event
    from llmkit.stream_lifecycle import StreamLifecycle

    state = _new_anthropic_stream_state("anthropic")
    assert list(_process_anthropic_stream_event(
        "message", None, state=state, partialjson_module=None,
        provider_key="anthropic")) == []
    assert list(_step_gemini_sse_event(
        None, StreamLifecycle("gemini"), "gemini")) == []