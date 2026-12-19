"""The stop_details passthrough contract (anthropic).

A refusal-class finish carries provider-native stop_details beside the
normalized finish_reason. The pairing law: wherever finish_reason rides,
stop_details rides beside it -- ChatResponse (non-streaming) and
StreamChunk (streaming terminal + truncation markers). Anthropic serves
{"type": "refusal", "category": ..., "explanation": ...}; other providers
omit the field and read None. The dict-guard: a non-dict stop_details
honest-folds to None (the wire owns the shape, the consumer owns the
guard).
"""
from __future__ import annotations

from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
from llmkit.providers.anthropic.sse import (
    _new_anthropic_stream_state,
    _process_anthropic_stream_event,
)

REFUSAL_DETAILS = {
    "type": "refusal",
    "category": "reasoning_extraction",
    "explanation": "blocked by ToS (see the probe's captured body)",
}


def test_nonstream_refusal_carries_stop_details():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [],
        "stop_reason": "refusal",
        "stop_details": REFUSAL_DETAILS,
        "usage": {"input_tokens": 78, "output_tokens": 0},
    })
    assert r.finish_reason == "content_filter"
    assert r.stop_details == REFUSAL_DETAILS
    assert r.raw["stop_reason"] == "refusal"


def test_nonstream_absent_details_stay_none():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
    })
    assert r.finish_reason == "stop"
    assert r.stop_details is None


def test_nonstream_non_dict_details_fold_to_none():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [],
        "stop_reason": "refusal",
        "stop_details": "not-a-dict",
    })
    assert r.finish_reason == "content_filter"
    assert r.stop_details is None


def test_sse_refusal_rides_stop_details_to_final_chunk():
    events = [
        ("message_start", {"type": "message_start",
                           "message": {"id": "m", "usage": {"input_tokens": 10}}}),
        ("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": "refusal",
                                     "stop_details": REFUSAL_DETAILS},
                           "usage": {"output_tokens": 0}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    state = _new_anthropic_stream_state("anthropic")
    chunks = []
    for etype, data in events:
        chunks.extend(_process_anthropic_stream_event(
            etype, data,
            state=state,
            partialjson_module=None,
            provider_key="anthropic"))
    terminal = [c for c in chunks if c.finish_reason][-1]
    assert terminal.finish_reason == "content_filter"
    assert terminal.stop_details == REFUSAL_DETAILS
    assert terminal.final is True


def test_sse_missing_details_leave_none_on_final_chunk():
    events = [
        ("message_start", {"type": "message_start",
                           "message": {"id": "m", "usage": {"input_tokens": 10}}}),
        ("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 5}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    state = _new_anthropic_stream_state("anthropic")
    chunks = []
    for etype, data in events:
        chunks.extend(_process_anthropic_stream_event(
            etype, data,
            state=state,
            partialjson_module=None,
            provider_key="anthropic"))
    terminal = [c for c in chunks if c.finish_reason][-1]
    assert terminal.finish_reason == "stop"
    assert terminal.stop_details is None
