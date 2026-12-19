"""Thinking TEXT on Anthropic and Gemini (spec 110).

Live probes:
- Anthropic returns `thinking` content blocks. Adaptive thinking on the newer
  models returns them EMPTY unless thinking carries display="summarized"
  (accepted live on every model tried). Stream: thinking_delta events.
- Gemini returns `thought: true` parts only when thinkingConfig.includeThoughts
  is true; those parts must never leak into the answer text.
- OpenAI chat completions hides reasoning: honest None (unchanged).

Rule (same as Ollama): the request asks for the text whenever a reasoning
level is set; ChatResponse.reasoning carries it, include_reasoning=False
strips it; streams surface it on StreamChunk.reasoning only when
include_reasoning=True (streaming default False, spec 110).
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import json

import httpx
import respx

from llmkit import Message, Role
from llmkit.providers.anthropic.convert import (
    _anthropic_response_to_chat,
    _build_chat_payload as anth_build,
)
from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.anthropic.sse import (
    _new_anthropic_stream_state,
    _process_anthropic_stream_event,
)
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.gemini.provider import _step_gemini_sse_event
from llmkit.providers.gemini.convert import _build_chat_payload as gem_build
from llmkit.providers.gemini.parse import _handle_gemini_sse_event, _parse_response
from llmkit.stream_lifecycle import StreamLifecycle

MSGS = [Message(Role.USER, "hi")]


# -- anthropic request -------------------------------------------------------

def test_anthropic_adaptive_asks_for_summarized_display():
    p = anth_build("claude-opus-5", MSGS, reasoning="on")
    assert p["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_anthropic_enabled_budget_asks_for_summarized_display():
    p = anth_build("claude-haiku-4-5-20251001", MSGS, reasoning="on")
    assert p["thinking"]["type"] == "enabled"
    assert p["thinking"]["display"] == "summarized"
    assert p["thinking"]["budget_tokens"] == 4096


def test_anthropic_off_has_no_display():
    p = anth_build("claude-opus-5", MSGS, reasoning="off")
    assert p["thinking"] == {"type": "disabled"}


def test_anthropic_unset_still_sends_nothing():
    assert "thinking" not in anth_build("claude-opus-5", MSGS)


# -- anthropic response ------------------------------------------------------

def _anth_data(blocks):
    return {"content": blocks, "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_anthropic_parse_collects_thinking_blocks_apart_from_text():
    r = _anthropic_response_to_chat("anthropic", "m", _anth_data([
        {"type": "thinking", "thinking": "step one. "},
        {"type": "thinking", "thinking": "step two."},
        {"type": "text", "text": "391"}]))
    assert r.text == "391"
    assert r.reasoning == "step one. step two."


def test_anthropic_parse_empty_or_absent_thinking_is_none():
    r = _anthropic_response_to_chat("anthropic", "m", _anth_data([
        {"type": "thinking", "thinking": ""}, {"type": "text", "text": "391"}]))
    assert r.reasoning is None
    r = _anthropic_response_to_chat("anthropic", "m", _anth_data([
        {"type": "text", "text": "391"}]))
    assert r.reasoning is None


def test_anthropic_redacted_thinking_is_not_surfaced():
    r = _anthropic_response_to_chat("anthropic", "m", _anth_data([
        {"type": "redacted_thinking", "data": "xxxx"}, {"type": "text", "text": "391"}]))
    assert r.reasoning is None and r.text == "391"


# -- anthropic stream --------------------------------------------------------

def _anth_events(include):
    state = _new_anthropic_stream_state("anthropic")
    evs = [
        ("content_block_start", {"index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "hm "}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "ok"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": "391"}}),
    ]
    out = []
    for et, d in evs:
        out += list(_process_anthropic_stream_event(
            et, d, state=state, partialjson_module=None,
            provider_key="anthropic", include_reasoning=include))
    return out


def test_anthropic_stream_thinking_deltas_ride_reasoning_when_included():
    out = _anth_events(True)
    assert "".join(c.text for c in out) == "391"
    assert "".join(c.reasoning or "" for c in out) == "hm ok"
    assert all(c.text == "" for c in out if c.reasoning)


def test_anthropic_stream_thinking_deltas_skipped_when_not_included():
    out = _anth_events(False)
    assert "".join(c.text for c in out) == "391"
    assert all(c.reasoning is None for c in out)


# -- anthropic provider: strip on request ------------------------------------

@respx.mock
def test_anthropic_complete_strips_reasoning_when_excluded():
    url = "https://api.anthropic.com/v1/messages"
    body = _anth_data([{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "391"}])
    respx.post(url).mock(return_value=httpx.Response(200, json=body))
    p = AnthropicProvider(api_key="k")
    kept = p.complete(CompletionRequest("claude-opus-5", MSGS, reasoning="on"))
    assert kept.reasoning == "hm"
    sent = json.loads(respx.calls.last.request.content)
    assert sent["thinking"]["display"] == "summarized"
    stripped = p.complete(CompletionRequest("claude-opus-5", MSGS, reasoning="on", include_reasoning=False))
    assert stripped.reasoning is None and stripped.text == "391"


# -- gemini request ----------------------------------------------------------

def test_gemini_reasoning_asks_for_thoughts():
    p = gem_build("gemini-3.8-flash", MSGS, reasoning="max")
    tc = p["generationConfig"]["thinkingConfig"]
    assert tc["thinkingLevel"] == "high" and tc["includeThoughts"] is True


def test_gemini_unset_sends_no_thinking_config():
    p = gem_build("gemini-3.8-flash", MSGS)
    assert "thinkingConfig" not in p.get("generationConfig", {})


# -- gemini response ---------------------------------------------------------

def _gem(parts):
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}


def test_gemini_parse_thought_parts_never_leak_into_text():
    r = _parse_response("gemini", "m", _gem([
        {"text": "weigh it. ", "thought": True},
        {"text": "more.", "thought": True},
        {"text": "391"}]))
    assert r.text == "391"
    assert r.reasoning == "weigh it. more."


def test_gemini_parse_without_thoughts_reasoning_is_none():
    assert _parse_response("gemini", "m", _gem([{"text": "391"}])).reasoning is None


# -- gemini stream -----------------------------------------------------------

def _gem_stream(include):
    out = []
    for parts in ([{"text": "think a", "thought": True}],
                  [{"text": "think b", "thought": True}],
                  [{"text": "391"}]):
        lc = StreamLifecycle("gemini")
        data = {"candidates": [{"content": {"parts": parts}}]}
        out += list(_step_gemini_sse_event(data, lc, "gemini", include_reasoning=include))
    return out


def test_gemini_stream_thought_parts_ride_reasoning_when_included():
    out = _gem_stream(True)
    assert "".join(c.text for c in out) == "391"
    assert "".join(c.reasoning or "" for c in out) == "think athink b"


def test_gemini_stream_thought_parts_skipped_when_not_included():
    out = _gem_stream(False)
    assert "".join(c.text for c in out) == "391"
    assert all(c.reasoning is None for c in out)


def test_gemini_sse_handler_never_puts_thought_in_text():
    res = _handle_gemini_sse_event(
        {"candidates": [{"content": {"parts": [{"text": "secret", "thought": True}]}}]})
    assert res.chunk is None or res.chunk.text == ""


# -- gemini provider: strip on request ---------------------------------------

@respx.mock
def test_gemini_complete_strips_reasoning_when_excluded():
    p = GeminiProvider(api_key="k")
    url = f"{p.base_url}/v1beta/models/gemini-3.8-flash:generateContent"
    respx.post(url).mock(return_value=httpx.Response(200, json=_gem([
        {"text": "hm", "thought": True}, {"text": "391"}])))
    assert p.complete(CompletionRequest("gemini-3.8-flash", MSGS, reasoning="on")).reasoning == "hm"
    out = p.complete(CompletionRequest("gemini-3.8-flash", MSGS, reasoning="on", include_reasoning=False))
    assert out.reasoning is None and out.text == "391"
