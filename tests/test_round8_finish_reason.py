"""One finish_reason vocabulary across providers.

Normalized: stop | length | tool_calls | content_filter (None stays None;
a truncated stream marker keeps None). The provider's native value stays
available in `raw`. Gemini/Ollama report plain "stop" even when the model
called a tool -- a response that carries tool calls normalizes to tool_calls.
"""
from __future__ import annotations

import pytest

from llmkit.errors import LLMKitConfigurationError, LLMKitProviderError
from llmkit.finish_reason import normalize_finish_reason as N
from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
from llmkit.providers.gemini.parse import _handle_gemini_sse_event, _parse_response
from llmkit.providers.ollama.convert import _ollama_response_to_chat
from llmkit.providers.openai.convert import _openai_response_to_chat


@pytest.mark.parametrize("provider,raw,tools,expect", [
    ("anthropic", "end_turn", False, "stop"),
    ("anthropic", "stop_sequence", False, "stop"),
    ("anthropic", "max_tokens", False, "length"),
    ("anthropic", "tool_use", True, "tool_calls"),
    ("anthropic", "refusal", False, "content_filter"),
    ("openai", "stop", False, "stop"),
    ("openai", "length", False, "length"),
    ("openai", "tool_calls", True, "tool_calls"),
    ("openai", "function_call", True, "tool_calls"),
    ("openai", "content_filter", False, "content_filter"),
    ("gemini", "STOP", False, "stop"),
    ("gemini", "STOP", True, "tool_calls"),
    ("gemini", "MAX_TOKENS", False, "length"),
    ("gemini", "SAFETY", False, "content_filter"),
    ("gemini", "RECITATION", False, "content_filter"),
    ("gemini", "BLOCKLIST", False, "content_filter"),
    ("gemini", "PROHIBITED_CONTENT", False, "content_filter"),
    ("ollama", "stop", False, "stop"),
    ("ollama", "stop", True, "tool_calls"),
    ("ollama", "length", False, "length"),
    ("ollama", "load", False, "stop"),
])
def test_normalizer_table(provider, raw, tools, expect):
    assert N(provider, raw, tools) == expect


def test_none_stays_none():
    for p in ("anthropic", "openai", "gemini", "ollama"):
        assert N(p, None, False) is None
        assert N(p, None, True) is None


def test_unknown_native_value_is_refused_loud_not_passed_through():
    with pytest.raises(LLMKitProviderError):
        N("anthropic", "brand_new_reason", False)


def test_missing_finish_reason_table_is_a_setup_face():
    with pytest.raises(LLMKitConfigurationError):
        N("brand_new_provider", "stop")


# -- parse-level: the real response paths -----------------------------------

def test_anthropic_nonstream():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1}})
    assert r.finish_reason == "stop" and r.raw["stop_reason"] == "end_turn"
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}],
        "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}})
    assert r.finish_reason == "tool_calls"


def test_openai_nonstream_passthrough_values():
    r = _openai_response_to_chat("openai", "m", {
        "choices": [{"message": {"role": "assistant", "content": "x"},
                     "finish_reason": "length"}]})
    assert r.finish_reason == "length"


def test_gemini_nonstream_tool_call_and_max_tokens():
    fc = {"candidates": [{"content": {"parts": [{"functionCall": {"name": "f", "args": {}}}]},
                          "finishReason": "STOP"}]}
    assert _parse_response("gemini", "m", fc).finish_reason == "tool_calls"
    mt = {"candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": "MAX_TOKENS"}]}
    r = _parse_response("gemini", "m", mt)
    assert r.finish_reason == "length" and r.raw["candidates"][0]["finishReason"] == "MAX_TOKENS"


def test_gemini_stream_final_chunk_normalized():
    res = _handle_gemini_sse_event({"candidates": [
        {"content": {"parts": [{"text": "x"}]}, "finishReason": "STOP"}]})
    assert res.chunk.finish_reason == "stop"
    res = _handle_gemini_sse_event({"candidates": [
        {"content": {"parts": [{"functionCall": {"name": "f", "args": {}}}]},
         "finishReason": "STOP"}]})
    assert res.chunk.finish_reason == "tool_calls"


def test_ollama_nonstream():
    r = _ollama_response_to_chat("ollama", "m", {
        "message": {"content": "x"}, "done": True, "done_reason": "stop"})
    assert r.finish_reason == "stop"
    r = _ollama_response_to_chat("ollama", "m", {
        "message": {"content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {}}}]},
        "done": True, "done_reason": "stop"})
    assert r.finish_reason == "tool_calls"


def test_gemini_sse_surfaces_a_prompt_level_safety_block():
    # The streaming handler mirrors the non-streaming parser: a
    # prompt-level block raises the typed error instead of an
    # empty stream wearing a truncated marker.
    with pytest.raises(LLMKitProviderError, match="prompt blocked: SAFETY"):
        _handle_gemini_sse_event({"promptFeedback": {"blockReason": "SAFETY"}})
    res = _handle_gemini_sse_event({})
    assert res.chunk is None and not res.is_message_stop


def test_vllm_table_is_the_openai_table_itself():
    # The vllm table is openai's, aliased at load: no parallel
    # copy can lag when the openai vocabulary grows.
    from llmkit.finish_reason import _TABLES
    assert _TABLES["vllm"] is _TABLES["openai"]
