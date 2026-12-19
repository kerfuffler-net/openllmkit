"""One usage rule across providers.

output_tokens is ALWAYS the billed total (reasoning included);
reasoning_tokens is ALWAYS the thinking subset of it (None when the provider
does not report one). The Gemini-only thoughts_token_count key is gone.
"""
from __future__ import annotations

from llmkit.pricing import compute_cost
from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
from llmkit.providers.anthropic.sse import _extract_usage
from llmkit.providers.gemini.parse import _handle_gemini_sse_event, _parse_response
from llmkit.types import CANONICAL_USAGE_KEYS, TokenUsage, empty_usage

from llmkit.pricing import ModelPricing
PRICES = ModelPricing(input_per_million=1.0, output_per_million=10.0)


def _gem(um):
    return {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": um}


def test_canonical_keys_have_no_thoughts_key():
    assert "thoughts_token_count" not in CANONICAL_USAGE_KEYS
    assert "reasoning_tokens" in CANONICAL_USAGE_KEYS
    assert "thoughts_token_count" not in empty_usage()


def test_token_usage_has_no_thoughts_field():
    assert not hasattr(TokenUsage(), "thoughts_token_count")


def test_gemini_output_includes_thoughts_and_reasoning_is_the_subset():
    r = _parse_response("gemini", "m", _gem(
        {"promptTokenCount": 14, "candidatesTokenCount": 3, "thoughtsTokenCount": 221}))
    assert r.usage["output_tokens"] == 224
    assert r.usage["reasoning_tokens"] == 221
    assert "thoughts_token_count" not in r.usage


def test_gemini_without_thoughts_reports_none_reasoning():
    r = _parse_response("gemini", "m", _gem(
        {"promptTokenCount": 14, "candidatesTokenCount": 3}))
    assert r.usage["output_tokens"] == 3
    assert r.usage["reasoning_tokens"] is None


def test_gemini_stream_final_follows_the_same_rule():
    res = _handle_gemini_sse_event(_gem(
        {"promptTokenCount": 14, "candidatesTokenCount": 3, "thoughtsTokenCount": 221}))
    u = res.chunk.usage
    assert u["output_tokens"] == 224 and u["reasoning_tokens"] == 221
    assert "thoughts_token_count" not in u


def test_anthropic_nonstream_reasoning_from_output_tokens_details():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 47, "output_tokens": 60,
                  "output_tokens_details": {"thinking_tokens": 54}}})
    assert r.usage["output_tokens"] == 60 and r.usage["reasoning_tokens"] == 54
    assert "thoughts_token_count" not in r.usage


def test_anthropic_nonstream_no_details_is_none():
    r = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 47, "output_tokens": 5}})
    assert r.usage["reasoning_tokens"] is None


def test_anthropic_stream_message_delta_carries_reasoning():
    u = _extract_usage({"usage": {"input_tokens": 47, "output_tokens": 60,
                                  "output_tokens_details": {"thinking_tokens": 54}}})
    assert u["output_tokens"] == 60 and u["reasoning_tokens"] == 54
    assert "thoughts_token_count" not in u


def test_cost_bills_output_total_once_no_thoughts_add_on():
    u = {"input_tokens": 14, "output_tokens": 224, "reasoning_tokens": 221}
    assert compute_cost(PRICES, u) == (14 * 1.0 + 224 * 10.0) / 1e6


def test_token_usage_accumulates_reasoning():
    a = TokenUsage().accumulated("m", {"input_tokens": 1, "output_tokens": 224,
                                       "reasoning_tokens": 221}, None)
    b = a.accumulated("m", {"input_tokens": 1, "output_tokens": 10,
                            "reasoning_tokens": None}, None)
    assert b.output_tokens == 234 and b.reasoning_tokens == 221
