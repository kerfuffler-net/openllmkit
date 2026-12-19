"""Gemini 3 thinking models return a ``thoughtSignature`` beside each functionCall part and refuse the next
turn (HTTP 400 'Function call is missing a thought_signature') unless it is echoed back.

The receipt (gemini-3-flash-preview): the signature is a SIBLING of ``functionCall`` on the part,
in the blocking response and in the streamed chunk. ToolCall and ToolUseBlock carry an optional
``provider_data`` dict (the vendor-extension pattern, like Tool.provider_options); only Gemini fills and
reads it.
"""
from __future__ import annotations

from llmkit import Message, Role, ToolUseBlock, ToolResultBlock, ToolCall
from llmkit.providers.gemini.convert import _block_to_part, _messages_to_gemini
from llmkit.providers.gemini.parse import _handle_gemini_sse_event, _parse_response

SIG = "c2lnbmF0dXJl" * 8


def _data(part):
    return {"candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}], "usageMetadata": {}}


FC = {"name": "get_weather", "args": {"city": "Paris"}}


def test_types_carry_an_optional_provider_data():
    assert ToolCall(id="1", name="n").provider_data is None
    assert ToolUseBlock(id="1", name="n", input={}).provider_data is None
    assert ToolCall(id="1", name="n", provider_data={"a": 1}).provider_data == {"a": 1}


def test_blocking_parse_captures_the_signature():
    r = _parse_response("gemini", "gemini-3-flash-preview", _data({"functionCall": FC, "thoughtSignature": SIG}))
    assert r.tool_calls[0].provider_data == {"thoughtSignature": SIG}


def test_blocking_parse_without_a_signature_leaves_none():
    r = _parse_response("gemini", "gemini-3-flash-preview", _data({"functionCall": FC}))
    assert r.tool_calls[0].provider_data is None


def test_stream_parse_captures_the_signature():
    res = _handle_gemini_sse_event(_data({"functionCall": FC, "thoughtSignature": SIG}))
    assert res.chunk.tool_calls[0].provider_data == {"thoughtSignature": SIG}


def test_stream_parse_without_a_signature_leaves_none():
    res = _handle_gemini_sse_event(_data({"functionCall": FC}))
    assert res.chunk.tool_calls[0].provider_data is None


def test_builder_writes_the_signature_back_beside_the_function_call():
    part = _block_to_part(ToolUseBlock(id="c1", name="get_weather", input={"city": "Paris"},
                                       provider_data={"thoughtSignature": SIG}))
    assert part["thoughtSignature"] == SIG
    assert part["functionCall"]["name"] == "get_weather" and "thoughtSignature" not in part["functionCall"]


def test_builder_without_provider_data_adds_nothing():
    part = _block_to_part(ToolUseBlock(id="c1", name="get_weather", input={}))
    assert set(part) == {"functionCall"}


def test_a_whole_tool_loop_round_trips_the_signature():
    r = _parse_response("gemini", "g", _data({"functionCall": {**FC, "id": "c1"}, "thoughtSignature": SIG}))
    tc = r.tool_calls[0]
    msgs = [
        Message(Role.USER, "weather?"),
        Message(Role.ASSISTANT, [ToolUseBlock(id=tc.id, name=tc.name, input=tc.arguments,
                                              provider_data=tc.provider_data)]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id=tc.id, content="sunny")]),
    ]
    _system, contents = _messages_to_gemini(msgs)
    model_parts = [p for c in contents if c["role"] == "model" for p in c["parts"]]
    assert model_parts[0]["thoughtSignature"] == SIG


def test_other_providers_ignore_provider_data():
    from llmkit.providers.anthropic.convert import _build_chat_payload as anth
    from llmkit.providers.openai.convert import _build_payload as oai
    blk = ToolUseBlock(id="c1", name="get_weather", input={"city": "Paris"}, provider_data={"thoughtSignature": SIG})
    msgs = [Message(Role.USER, "w?"), Message(Role.ASSISTANT, [blk]),
            Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="sunny")])]
    assert SIG not in repr(anth("claude-sonnet-4-5", msgs))
    assert SIG not in repr(oai("gpt-5-mini", msgs, stream=False, options=None))


def test_legacy_gemini_25_rows_are_dropped():
    from llmkit.model_resolve import resolve
    for mid in ("gemini-2.5-flash", "gemini-2.5-pro",
                "gemini-2.5-flash-lite", "gemini-2.5-flash-image"):
        assert resolve("gemini", mid) is None, mid
