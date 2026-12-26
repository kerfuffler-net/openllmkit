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


def test_unknown_reason_raise_carries_the_raw_value():
    with pytest.raises(LLMKitProviderError) as exc:
        N("anthropic", "brand_new_reason", False)
    assert exc.value.raw_finish_reason == "brand_new_reason"
    assert exc.value.provider == "anthropic"


def test_register_native_adds_a_normalizable_pair():
    from llmkit import finish_reason as fr

    with pytest.raises(LLMKitProviderError):
        N("anthropic", "grace_new_reason", False)
    fr.register_native("anthropic", "grace_new_reason", "stop")
    assert N("anthropic", "grace_new_reason", False) == "stop"
    assert fr.tables()["anthropic"]["grace_new_reason"] == "stop"


def test_register_native_refuses_bad_shapes_and_unknown_providers():
    from llmkit import finish_reason as fr

    with pytest.raises(LLMKitConfigurationError):
        fr.register_native("anthropic", "x", "mystery")
    with pytest.raises(LLMKitConfigurationError):
        fr.register_native("brand_new_provider", "x", "stop")
    with pytest.raises(LLMKitConfigurationError):
        fr.register_native("anthropic", "", "stop")


def test_register_native_rides_alias_identity():
    from llmkit import finish_reason as fr

    fr.register_native("openai", "shared_new_reason", "length")
    assert N("vllm", "shared_new_reason", False) == "length"


def test_register_native_refuses_a_meaning_change():
    from llmkit import finish_reason as fr

    with pytest.raises(LLMKitConfigurationError):
        fr.register_native("anthropic", "end_turn", "length")


def test_blocked_finish_reason_carries_the_models_own_words():
    # A safety verdict beside prose: the refusal carries the model's
    # own words (a safety verdict is an answer, not an anomaly).
    with pytest.raises(
        LLMKitProviderError,
        match="response blocked: finishReason=SAFETY: I can't help",
    ):
        _parse_response(
            "gemini", "m",
            {"candidates": [{
                "finishReason": "SAFETY",
                "content": {"parts": [{
                    "text": "  I can't help with that request.  "},
                ]},
            }],
            })
    # No prose beside the verdict: the bare face stays byte-stable.
    with pytest.raises(LLMKitProviderError) as bare:
        _parse_response(
            "gemini", "m",
            {"candidates": [{"finishReason": "SAFETY"}]},
        )
    assert str(bare.value) == (
        "[gemini] response blocked: finishReason=SAFETY")
    # A malformed parts face in a blocked response: the typed block
    # verdict fires (best-effort prose contributes nothing, never a
    # bare TypeError); the non-blocked walk types the container
    # itself.
    with pytest.raises(LLMKitProviderError) as guarded:
        _parse_response(
            "gemini", "m",
            {"candidates": [{
                "finishReason": "SAFETY",
                "content": {"parts": 5},
            }]},
        )
    assert str(guarded.value) == (
        "[gemini] response blocked: finishReason=SAFETY")
    with pytest.raises(
        LLMKitProviderError, match="not a list"
    ):
        _parse_response(
            "gemini", "m",
            {"candidates": [{
                "finishReason": "STOP",
                "content": {"parts": 5},
            }]},
        )
    # A thought part beside the verdict: thought is reasoning, never
    # answer prose -- the bare verdict face holds.
    with pytest.raises(LLMKitProviderError) as thought:
        _parse_response(
            "gemini", "m",
            {"candidates": [{
                "finishReason": "SAFETY",
                "content": {
                    "parts": [{"thought": True, "text": "reasoning"}]},
            }]},
        )
    assert str(thought.value) == (
        "[gemini] response blocked: finishReason=SAFETY")


def test_unknown_reason_survives_copy_and_pickle():
    import copy
    import pickle

    from llmkit.finish_reason import _UnknownNativeReasonError

    err = _UnknownNativeReasonError(
        "anthropic", "boom", raw_finish_reason="new_reason")
    clone = pickle.loads(pickle.dumps(err))
    assert clone.raw_finish_reason == "new_reason"
    assert clone.provider == "anthropic"
    assert copy.deepcopy(err).raw_finish_reason == "new_reason"


def test_unknown_native_reason_is_a_permanent_contract_change():
    # The unknown-native face is declared permanent: the classifier
    # reads the declaration down the MRO before the family's status
    # rules, so a vendor vocabulary change is never retried (a
    # contract change is not a transient face -- the retry budget is
    # never spent re-billing it).
    import pickle

    from llmkit.finish_reason import _UnknownNativeReasonError
    from llmkit.retry import _is_retryable

    err = _UnknownNativeReasonError(
        "anthropic", "boom", raw_finish_reason="new_reason")
    assert err.retryable is False
    assert _is_retryable(err) is False
    assert pickle.loads(pickle.dumps(err)).retryable is False


def test_malformed_finish_reason_is_a_permanent_contract_face():
    # The malformed-wire-reason face (a non-string raw) rides the
    # same declared-permanent law: a deterministic wire bug is never
    # retried through the budget.
    from llmkit.finish_reason import _MalformedFinishReasonError
    from llmkit.retry import _is_retryable

    err = _MalformedFinishReasonError("anthropic", "boom")
    assert err.retryable is False
    assert _is_retryable(err) is False
