"""Anthropic prompt caching (spec 111), the request side.

The ruled design (the 08:15 option a + the doc research):
EXPLICIT breakpoints only (the top-level automatic cache_control
is ruled out -- it marks the varying tail and never hits). Three
marks: the HEAD (system block list, or the last tool when no
system), the HISTORY common-prefix (auto-diff against the
remembered previous request), and the SAFETY mark (the previous
history-mark position stays marked one more request -- the
20-block lookback guard). Best-effort economics: a caching-seam
failure NEVER fails the call.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmkit import Message, Role, Tool
from llmkit.providers.anthropic import AnthropicProvider


_EPHEMERAL = {"type": "ephemeral"}


def _mock_response(status: int = 200, json_payload: dict | None = None) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.text = json.dumps(json_payload or {})
    r.json.return_value = json_payload or {}
    return r


def _ok_body() -> dict:
    return {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _provider() -> AnthropicProvider:
    p = AnthropicProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _mock_response(200, _ok_body())
    return p


def _sent_payload(p: AnthropicProvider) -> dict:
    p._transport._client.post.assert_called()
    return p._transport._client.post.call_args.kwargs["json"]


def _marks_in(payload: dict) -> int:
    n = 0
    for m in payload.get("messages") or []:
        for b in m.get("content") or []:
            if isinstance(b, dict) and "cache_control" in b:
                n += 1
    sys = payload.get("system")
    if isinstance(sys, list):
        n += sum(1 for b in sys if isinstance(b, dict) and "cache_control" in b)
    for t in payload.get("tools") or []:
        if isinstance(t, dict) and "cache_control" in t:
            n += 1
    return n


# ---------------------------------------------------------- the head mark

def test_head_mark_wraps_system():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "be brief"),
                Message(Role.USER, "hi")]))
    payload = _sent_payload(p)
    assert payload["system"] == [
        {"type": "text", "text": "be brief", "cache_control": dict(_EPHEMERAL)}
    ], "system rides as a marked block list"


def test_head_mark_rides_last_tool_without_system():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.USER, "hi")],
               tools=[Tool(name="t1", description="d", parameters={}),
                      Tool(name="t2", description="d", parameters={})]))
    payload = _sent_payload(p)
    assert payload["tools"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "no system -> the last tool carries the head mark"
    assert "cache_control" not in payload["tools"][0]


# ------------------------------------------------------ the history mark

def test_first_call_writes_no_message_marks():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]))
    payload = _sent_payload(p)
    assert _marks_in(payload) == 1, "head only -- no history state yet"
    for m in payload["messages"]:
        for b in m["content"]:
            assert "cache_control" not in b


def test_append_marks_common_prefix_not_the_new_tail():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1")]))
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1"), Message(Role.USER, "u2")]))
    payload = _sent_payload(p)
    msgs = payload["messages"]
    assert msgs[1]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the last OLD message is the history breakpoint"
    assert "cache_control" not in msgs[2]["content"][-1], \
        "the NEW tail (u2) is never marked -- the trap test"
    assert "cache_control" not in msgs[0]["content"][-1]


def test_head_edit_collapses_the_prefix():
    # The first turn diverged: the common prefix is empty, so the
    # history mark lands nowhere (a miss, then re-prime).
    base = [Message(Role.USER, "one"), Message(Role.USER, "carry"),
            Message(Role.USER, "tail")]
    edited = [Message(Role.USER, "ONE CHANGED"),
              Message(Role.USER, "carry"),
              Message(Role.USER, "tail")]
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5", base))
    p.complete(CompletionRequest("claude-sonnet-4-5", edited))
    assert _marks_in(_sent_payload(p)) == 0, \
        "no marks -- a head edit ends the prefix at index 0"


def test_mid_list_edit_keeps_the_shared_head_marked():
    # A mid-list edit ends the prefix at the edit: the shared head
    # stays marked (the server still holds it), the edited tail
    # never rides a false boundary mark.
    base = [Message(Role.USER, "one"), Message(Role.USER, "carry"),
            Message(Role.USER, "tail")]
    edited = [Message(Role.USER, "one"),
              Message(Role.USER, "CARRY CHANGED"),
              Message(Role.USER, "tail")]
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5", base))
    p.complete(CompletionRequest("claude-sonnet-4-5", edited))
    payload = _sent_payload(p)
    assert "cache_control" in payload["messages"][0]["content"][-1], \
        "the shared head carries the mark"
    assert _marks_in(payload) == 1, "head only -- the edit ends the prefix"


def test_safety_mark_keeps_previous_position():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]))
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1"), Message(Role.USER, "u2")]))
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1"), Message(Role.USER, "u2"),
                Message(Role.ASSISTANT, "a2"), Message(Role.USER, "u3")]))
    payload = _sent_payload(p)
    msgs = payload["messages"]
    assert msgs[2]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the new history mark (u2, the common-prefix boundary)"
    assert msgs[0]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the safety mark: the previous mark position stays marked"
    assert "cache_control" not in msgs[1]["content"][-1]
    assert _marks_in(payload) == 3, "head + history + safety -- 3 of 4 slots"


def test_identical_request_marks_last_message():
    msgs = [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
            Message(Role.ASSISTANT, "a1")]
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5", msgs))
    p.complete(CompletionRequest("claude-sonnet-4-5", msgs))
    payload = _sent_payload(p)
    msgs_w = payload["messages"]
    assert msgs_w[-1]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "identical request re-reads: the whole history is the common prefix"


def test_trim_collapse_marks_nothing():
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1")]))
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "DIFFERENT"),
                Message(Role.ASSISTANT, "a2")]))
    payload = _sent_payload(p)
    for m in payload["messages"]:
        for b in m["content"]:
            assert "cache_control" not in b, \
                "a rewritten transcript has no common prefix: no marks, no crash"


# -------------------------------------------------- the stream + async paths

def _stream_response(lines: list[str]) -> MagicMock:
    cm = MagicMock()
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


def _sse_lines(events: list[tuple[str, dict]]) -> list[str]:
    lines: list[str] = []
    for event_type, data in events:
        lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


def test_stream_carries_the_marks():
    p = _provider()
    events = [
        ("message_start", {"type": "message_start"}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    p._transport._client.stream.return_value = _stream_response(_sse_lines(events))
    m1 = [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]
    list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", m1)))
    p._transport._client.stream.return_value = _stream_response(_sse_lines(events))
    m2 = m1 + [Message(Role.ASSISTANT, "a1"), Message(Role.USER, "u2")]
    list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", m2)))
    payload = p._transport._client.stream.call_args.kwargs["json"]
    msgs = payload["messages"]
    assert msgs[0]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the stream path marks the same breakpoints"


@pytest.mark.asyncio
async def test_acomplete_carries_the_marks():
    p = _provider()
    p._transport.apost = AsyncMock(return_value=_mock_response(200, _ok_body()))
    m1 = [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]
    await p.acomplete(CompletionRequest("claude-sonnet-4-5", m1))
    m2 = m1 + [Message(Role.ASSISTANT, "a1"), Message(Role.USER, "u2")]
    await p.acomplete(CompletionRequest("claude-sonnet-4-5", m2))
    payload = p._transport.apost.call_args.kwargs["json"]
    msgs = payload["messages"]
    assert msgs[0]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the async path marks the same breakpoints"


# --------------------------------------------------- the never-fail law

def test_caching_failure_never_fails_the_call():
    p = _provider()

    def boom(payload, messages):
        raise RuntimeError("caching seam broke")

    p._apply_prompt_caching = boom  # type: ignore[method-assign]
    resp = p.complete(CompletionRequest("claude-sonnet-4-5",
                      [Message(Role.SYSTEM, "s"), Message(Role.USER, "hi")]))
    assert resp.text == "ok", "the call proceeds uncached; economics never breaks the wire"


def test_breakpoint_budget_never_exceeds_three():
    p = _provider()
    msgs = [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]
    for i in range(6):
        p.complete(CompletionRequest("claude-sonnet-4-5",
                   msgs + [Message(Role.ASSISTANT, f"a{i}"),
                           Message(Role.USER, f"u{i}")]))
        msgs = msgs + [Message(Role.ASSISTANT, f"a{i}"),
                       Message(Role.USER, f"u{i}")]
    payload = _sent_payload(p)
    assert _marks_in(payload) <= 3, "head + history + safety: one slot always spare"