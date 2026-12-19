"""The response fields (spec 110 v2).

Every non-streaming response made with a reasoning level carries
ChatResponse.reasoning_info: requested level, native setting actually sent,
exact/degraded flag, resolution rung, and the provider's reasoning token
count where reported. Unset -> None. A degraded level logs a warning.
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import json
import logging
from unittest.mock import MagicMock

from llmkit import Message, Role
from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.openai.provider import OpenAIProvider

MSGS = [Message(Role.USER, "hi")]


def _resp(payload: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.json.return_value = payload
    r.text = json.dumps(payload)
    return r


def _anthropic(model: str, level, thinking_tokens=None):
    p = AnthropicProvider(api_key="k")
    usage = {"input_tokens": 5, "output_tokens": 50}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _resp({
        "content": [{"type": "text", "text": "ok"}],
        "usage": usage, "stop_reason": "end_turn", "model": model})
    kw = {} if level is None else {"reasoning": level}
    return p.complete(CompletionRequest(model, MSGS, **kw))


def _openai(model: str, level, reasoning_tokens=None):
    p = OpenAIProvider(api_key="k")
    usage = {"prompt_tokens": 5, "completion_tokens": 50}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _resp({
        "choices": [{"message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": usage, "model": model})
    kw = {} if level is None else {"reasoning": level}
    return p.complete(CompletionRequest(model, MSGS, **kw))


def _gemini(model: str, level, thoughts=None):
    p = GeminiProvider(api_key="k")
    um = {"promptTokenCount": 5, "candidatesTokenCount": 50}
    if thoughts is not None:
        um["thoughtsTokenCount"] = thoughts
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _resp({
        "candidates": [{"content": {"parts": [{"text": "ok"}]},
                        "finishReason": "STOP"}],
        "usageMetadata": um, "modelVersion": model})
    kw = {} if level is None else {"reasoning": level}
    return p.complete(CompletionRequest(model, MSGS, **kw))


def test_unset_carries_no_info():
    assert _anthropic("claude-opus-5", None).reasoning_info is None
    assert _openai("gpt-5", None).reasoning_info is None
    assert _gemini("gemini-3.8-flash", None).reasoning_info is None


def test_anthropic_info_and_native_token_count():
    i = _anthropic("claude-opus-5", "on", thinking_tokens=764).reasoning_info
    assert i.requested == "on"
    assert i.native["thinking"] == {"type": "adaptive"}
    assert i.native["output_config"] == {"effort": "medium"}
    assert i.exact is True and i.rung == "bundled-exact"
    assert i.tokens == 764


def test_anthropic_no_thinking_tokens_reported_is_none_not_zero():
    assert _anthropic("claude-opus-5", "on").reasoning_info.tokens is None


def test_anthropic_disabled_reports_zero_tokens():
    i = _anthropic("claude-opus-5", "off", thinking_tokens=0).reasoning_info
    assert i.exact is True and i.tokens == 0


def test_degraded_off_flag_and_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        i = _anthropic("claude-fable-5", "off", thinking_tokens=120).reasoning_info
    assert i.exact is False
    assert i.native["output_config"] == {"effort": "low"}
    assert any("DEGRADED" in r.getMessage() for r in caplog.records)


def test_exact_level_logs_no_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        _anthropic("claude-opus-5", "off", thinking_tokens=0)
    assert not any("DEGRADED" in r.getMessage() for r in caplog.records)


def test_openai_info_and_reasoning_tokens():
    i = _openai("gpt-5", "max", reasoning_tokens=2304).reasoning_info
    assert i.requested == "max" and i.native == {"reasoning_effort": "high"}
    assert i.exact is True and i.tokens == 2304


def test_openai_family_rung():
    assert _openai("gpt-6-sol", "on", reasoning_tokens=10).reasoning_info.rung == "bundled-exact"


def test_gemini_thoughts_count_and_absent_means_zero():
    assert _gemini("gemini-3.8-flash", "on", thoughts=1576).reasoning_info.tokens == 1576
    off = _gemini("gemini-3.8-flash", "off").reasoning_info
    # 3.8 'off' is thinkingLevel low: DEGRADED (live e2e: low still thinks)
    assert off.tokens == 0 and off.exact is False


def test_explicit_dict_layer_info():
    i = _openai("gpt-5", {"effort": "low"}, reasoning_tokens=5).reasoning_info
    assert i.requested == {"effort": "low"}
    assert i.native == {"reasoning_effort": "low"}


