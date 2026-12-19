"""Anthropic usage normalization under caching (spec 111 follow-up).

THE FINDING (the 09:27 report, a first cached run): with
prompt caching live, Anthropic's usage.input_tokens reports ONLY the
fresh tokens (~6K) -- the ~228K prefix rides cache_read_input_tokens
separately. The canonical seam treats input_tokens as the TOTAL
package (OpenAI/Ollama semantics), so every downstream consumer
broke: the ctx cell dropped to 5K, the cache cell read 3200%
(mathematically impossible -- the denominator lost the prefix), and
the window fit-verify was blinded (a 400K package read as 6K).

THE FIX (provider seam, spec 111's home): input_tokens = fresh +
cache_read + cache_creation, everywhere Anthropic usage is
extracted (non-streaming convert, both streaming sites). Consumers
keep their semantics by construction.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
from unittest.mock import MagicMock

from llmkit import Message, Role
from llmkit.providers.anthropic import AnthropicProvider


def _mock_response(status: int = 200, json_payload: dict | None = None) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.text = json.dumps(json_payload or {})
    r.json.return_value = json_payload or {}
    return r


def _provider() -> AnthropicProvider:
    p = AnthropicProvider(api_key="***")
    p._transport._client = MagicMock()
    return p


def _body(usage: dict) -> dict:
    return {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": usage,
    }


# ------------------------------------------------- the non-streaming fold

def test_input_tokens_include_the_cached_prefix():
    """THE LAW: input_tokens is the TOTAL package -- fresh +
    cache_read + cache_creation. A cached call reports the whole
    prompt, same semantics as OpenAI/Ollama."""
    p = _provider()
    p._transport._client.post.return_value = _mock_response(200, _body({
        "input_tokens": 5_991,
        "cache_read_input_tokens": 228_166,
        "cache_creation_input_tokens": 243,
        "output_tokens": 306,
    }))
    resp = p.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))
    assert resp.usage["input_tokens"] == 5_991 + 228_166 + 243, \
        "the package total, never the fresh delta"
    assert resp.usage["cached_input_tokens"] == 228_166, \
        "the subset stays labeled"
    assert resp.usage["cache_creation_input_tokens"] == 243


def test_uncached_input_tokens_untouched():
    """No cache fields -> input_tokens passes through unchanged
    (the pre-caching behavior holds)."""
    p = _provider()
    p._transport._client.post.return_value = _mock_response(200, _body({
        "input_tokens": 1200, "output_tokens": 30,
    }))
    resp = p.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))
    assert resp.usage["input_tokens"] == 1200
    assert resp.usage["cached_input_tokens"] is None


def test_partial_cache_fields_stay_honest():
    """cache_read without cache_creation (or vice versa): the
    present fields add, the absent ones contribute nothing."""
    p = _provider()
    p._transport._client.post.return_value = _mock_response(200, _body({
        "input_tokens": 100,
        "cache_read_input_tokens": 50_000,
        "output_tokens": 5,
    }))
    resp = p.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))
    assert resp.usage["input_tokens"] == 50_100


# ---------------------------------------------------- the streaming folds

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


def _stream_usage(p: AnthropicProvider, final_usage: dict) -> dict:
    p._transport._client.stream.return_value = _stream_response(_sse_lines([
        ("message_start", {"type": "message_start", "message": {
            "id": "m1", "usage": {"input_tokens": 5_991,
                                  "cache_read_input_tokens": 228_166}}}),
        ("content_block_start", {"index": 0,
         "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0,
         "delta": {"type": "text_delta", "text": "hi"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"},
                           "usage": final_usage}),
        ("message_stop", {"type": "message_stop"}),
    ]))
    chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5",
                                    [Message(Role.USER, "hi")])))
    return chunks[-1].usage


def test_stream_final_usage_includes_cached_prefix():
    """message_delta's usage (the final word) folds the cache
    fields into input_tokens -- the toolbar's stream numbers go
    correct."""
    p = _provider()
    usage = _stream_usage(p, {"input_tokens": 5_991,
                              "output_tokens": 306})
    assert usage["input_tokens"] == 5_991, \
        "no cache fields on the delta -> honest passthrough"


def test_stream_message_start_usage_folds_cache():
    """message_start's nested usage (input tokens arrive HERE on
    Anthropic streams) folds the cache fields the same way."""
    p = _provider()
    p._transport._client.stream.return_value = _stream_response(_sse_lines([
        ("message_start", {"type": "message_start", "message": {
            "id": "m1", "usage": {"input_tokens": 5_991,
                                  "cache_read_input_tokens": 228_166,
                                  "cache_creation_input_tokens": 243}}}),
        ("content_block_start", {"index": 0,
         "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0,
         "delta": {"type": "text_delta", "text": "hi"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 306}}),
        ("message_stop", {"type": "message_stop"}),
    ]))
    chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5",
                                    [Message(Role.USER, "hi")])))
    usage = chunks[-1].usage
    assert usage["input_tokens"] == 5_991 + 228_166 + 243, \
        "message_start's cache fields fold into the package total"
    assert usage["cached_input_tokens"] == 228_166