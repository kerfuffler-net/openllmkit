"""Pins for the openai-responses provider (spec 116)."""

from __future__ import annotations

import io
import json
import logging

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.finish_reason import known_provider
from llmkit.messages import (
    ImageBlock,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.model_info import get_lookup
from llmkit.model_resolve import resolve
from llmkit.orchestration import _reasoning_tokens
from llmkit.providers import build_provider
from llmkit.request import CompletionRequest
from llmkit.providers.openai_responses.convert_responses import (
    _build_responses_payload,
    _messages_to_responses_input,
    _tool_choice_to_responses,
)
from llmkit.providers.openai_responses.parse_responses import (
    ResponsesResult,
    _responses_response_to_chat,
)
from llmkit.types import ChatResponse, Tool, ToolCall, ToolChoice


# -- the registry + identity ------------------------------------------------

def test_registry_resolves_the_key() -> None:
    prov = build_provider("openai-responses", api_key="sk-test")
    assert prov.provider_key == "openai-responses"
    from llmkit.providers.openai_responses import OpenAIResponsesProvider
    assert isinstance(prov, OpenAIResponsesProvider)


def test_constructor_refuses_unknown_kwargs() -> None:
    with pytest.raises(TypeError):
        build_provider("openai-responses", api_key="sk-test", wrong=1)


def test_constructor_refuses_missing_credentials() -> None:
    with pytest.raises(LLMKitConfigurationError):
        OpenAIResponsesProviderShim()


# tiny helper: constructing without an api_key in an env-clean run
# (the openai provider refuses loud)
def OpenAIResponsesProviderShim():  # noqa: N802 (test-facing name)
    import os
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        return build_provider("openai-responses")
    finally:
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved


# -- the result contract -----------------------------------------------------

def test_responses_result_subclasses_chatresponse() -> None:
    assert issubclass(ResponsesResult, ChatResponse)


# -- the payload builder ------------------------------------------------------

def _msg(role: Role, content) -> Message:
    return Message(role=role, content=content)


def test_builder_happy_payload() -> None:
    payload = _build_responses_payload("gpt-5.5-pro", [_msg(Role.USER, "hi")])
    assert payload["model"] == "gpt-5.5-pro"
    assert payload["input"] == [{"role": "user", "content": "hi"}]


def test_builder_refuses_seed_and_stop_typed() -> None:
    with pytest.raises(LLMKitRequestError, match="seed"):
        _build_responses_payload("m", [], seed=42)
    with pytest.raises(LLMKitRequestError, match="stop"):
        _build_responses_payload("m", [], stop=["\n\n"])


def test_builder_options_allowlist_is_fail_closed() -> None:
    with pytest.raises(LLMKitRequestError, match="unsupported option"):
        _build_responses_payload("m", [], options={"foo": 1, "bar": 2})


def test_builder_maps_chat_max_faces() -> None:
    one = _build_responses_payload("m", [], options={"max_tokens": 99})
    two = _build_responses_payload(
        "m", [], options={"max_completion_tokens": 99})
    both = dict(max_tokens=1, max_completion_tokens=2)
    assert one["max_output_tokens"] == 99
    assert two["max_output_tokens"] == 99
    with pytest.raises(LLMKitRequestError, match="exactly one"):
        _build_responses_payload("m", [], options=both)


def test_builder_cap_replace_is_the_chat_law() -> None:
    payload = _build_responses_payload(
        "m", [], options={"max_tokens": 900}, output_cap=100)
    assert payload["max_output_tokens"] == 900
    payload = _build_responses_payload("m", [], output_cap=100)
    assert payload["max_output_tokens"] == 100
    # The third REPLACE face: the native max_output_tokens survives a
    # concurrent output_cap untouched (the caller's own face wins).
    payload = _build_responses_payload(
        "m", [], options={"max_output_tokens": 777}, output_cap=100)
    assert payload["max_output_tokens"] == 777


def test_builder_state_faces_pass_through() -> None:
    payload = _build_responses_payload(
        "m", [],
        options={"previous_response_id": "resp_9", "store": True,
                 "include": ["reasoning.encrypted_content"]})
    assert payload["previous_response_id"] == "resp_9"
    assert payload["store"] is True
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_builder_tools_flat_shape_and_choice() -> None:
    tool = Tool(name="get", description="d", parameters={})
    payload = _build_responses_payload(
        "m", [], tools=[tool], tool_choice=ToolChoice.tool("get"))
    assert payload["tools"] == [
        {"type": "function", "name": "get", "description": "d",
         "parameters": {}}]
    assert payload["tool_choice"] == {"type": "function", "name": "get"}
    # The parallel switch rides only the disable face (the chat wire's
    # request-level law, mirrored) -- absent without it.
    assert "parallel_tool_calls" not in payload


def test_builder_requires_dict_tool_items() -> None:
    with pytest.raises(LLMKitRequestError, match="name"):
        _build_responses_payload("m", [], tools=[{"parameters": {}}])
    with pytest.raises(LLMKitRequestError, match="Tool or dict"):
        _build_responses_payload("m", [], tools=["nope"])


def test_builder_reasoning_envelope() -> None:
    payload = _build_responses_payload("gpt-5.5-pro", [], reasoning="on")
    assert payload["reasoning"] == {"effort": "medium"}


def test_builder_structured_output_faces() -> None:
    from llmkit.types import ResponseSchema
    schema = ResponseSchema(name="out", schema={"type": "object"})
    payload = _build_responses_payload("m", [], format_schema=schema)
    assert payload["text"]["format"]["type"] == "json_schema"
    plain = _build_responses_payload(
        "m", [], format_schema={"type": "object", "properties": {}})
    assert plain["text"]["format"] == {"type": "json_object"}


def test_builder_text_conflict_refuses() -> None:
    from llmkit.types import ResponseSchema
    schema = ResponseSchema(name="out", schema={"type": "object"})
    with pytest.raises(LLMKitRequestError, match="one home"):
        _build_responses_payload("m", [], format_schema=schema,
                                 options={"text": {"format": {"type": "x"}}})


def test_tool_choice_translation_faces() -> None:
    assert _tool_choice_to_responses("auto") == "auto"
    assert _tool_choice_to_responses(ToolChoice.none()) == "none"
    with pytest.raises(LLMKitRequestError):
        _tool_choice_to_responses(3.5)


# -- the typed-items walker ---------------------------------------------------

def test_walker_tool_turns_become_call_items() -> None:
    msgs = [
        _msg(Role.SYSTEM, "be brief"),
        _msg(Role.ASSISTANT, [
            TextBlock(text="calling"),
            ToolUseBlock(id="call_1", name="get", input={"a": 1}),
        ]),
        _msg(Role.TOOL, [
            ToolResultBlock(tool_call_id="call_1", content='{"ok": true}'),
        ]),
    ]
    items = _messages_to_responses_input(msgs)
    kinds = [(i.get("type") or i.get("role"), i.get("call_id"))
             for i in items]
    assert kinds == [
        ("system", None),
        ("assistant", None),
        ("function_call", "call_1"),
        ("function_call_output", "call_1"),
    ]
    call_item = items[2]
    assert call_item["arguments"] == json.dumps({"a": 1})


def test_walker_image_becomes_input_image_part() -> None:
    msgs = [_msg(Role.USER, [
        TextBlock(text="look"),
        ImageBlock(data=b"\x89PNG", media_type="image/png"),
    ])]
    items = _messages_to_responses_input(msgs)
    parts = items[0]["content"]
    assert parts[0]["type"] == "input_text"
    assert parts[1]["type"] == "input_image"
    assert parts[1]["image_url"].startswith("data:image/png;base64,")


def test_walker_refuses_bad_shapes_typed() -> None:
    with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
        _messages_to_responses_input([_msg(Role.TOOL, "str")])
    with pytest.raises(LLMKitRequestError, match="Unsupported"):
        _messages_to_responses_input([
            _msg(Role.USER, [object()])])


# -- the parser ---------------------------------------------------------------

def _body(items, **extra):
    base = {"id": "resp_x", "object": "response",
            "status": "completed", "output": items}
    base.update(extra)
    return base


def test_parser_extracts_text_reasoning_and_tool_calls() -> None:
    body = _body(
        [{"type": "message", "content": [
            {"type": "output_text", "text": "hi there"}]},
         {"type": "reasoning", "summary": [
             {"type": "summary_text", "text": "thinking"}]},
         {"type": "function_call", "call_id": "c9", "name": "get",
          "arguments": '{"b": 2}'}],
        usage={"input_tokens": 9, "output_tokens": 4, "total_tokens": 13,
               "output_tokens_details": {"reasoning_tokens": 3}},
        store=False)
    r = _responses_response_to_chat("openai-responses", "x", body)
    assert isinstance(r, ResponsesResult)
    assert r.text == "hi there"
    assert r.reasoning == "thinking"
    assert r.finish_reason == "tool_calls"
    assert r.tool_calls[0].id == "c9"
    assert r.tool_calls[0].arguments == {"b": 2}
    assert r.response_id == "resp_x"
    assert r.store is False
    assert r.usage == {"input_tokens": 9, "output_tokens": 4,
                       "cached_input_tokens": None,
                       "cache_creation_input_tokens": None,
                       "reasoning_tokens": 3}


def test_parser_incomplete_keeps_output_and_rides_length() -> None:
    r = _responses_response_to_chat("openai-responses", "x", _body(
        [{"type": "message", "content": [
            {"type": "output_text", "text": "partial"}]}],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"}))
    assert r.finish_reason == "length"
    assert r.incomplete_details == {"reason": "max_output_tokens"}
    assert r.text == "partial"


def test_incomplete_details_and_usage_details_coexist() -> None:
    # On a carried-usage incomplete response the incomplete_details
    # face AND the extended usage keys ride together -- one must
    # not null the other (the stream's stop_details rides the
    # same face).
    r = _responses_response_to_chat("openai-responses", "x", _body(
        [{"type": "message", "content": [
            {"type": "output_text", "text": "partial"}]}],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        usage={"input_tokens": 1, "output_tokens": 3,
               "total_tokens": 4,
               "input_tokens_details": {"cached_tokens": 1},
               "output_tokens_details": {"reasoning_tokens": 2}}))
    assert r.incomplete_details == {"reason": "max_output_tokens"}
    assert r.finish_reason == "length"
    assert r.usage == {"input_tokens": 1, "output_tokens": 3,
                       "cached_input_tokens": 1,
                       "cache_creation_input_tokens": None,
                       "reasoning_tokens": 2}


def test_parser_failed_raises_typed() -> None:
    with pytest.raises(LLMKitProviderError, match="failed"):
        _responses_response_to_chat(
            "openai-responses", "x",
            _body([], status="failed", error={"message": "boom"}))


def test_parser_unknown_item_types_carry_without_crashing() -> None:
    r = _responses_response_to_chat("openai-responses", "x", _body(
        [{"type": "message", "content": [
            {"type": "output_text", "text": "a"},
            {"type": "unknown_part", "x": 1}]},
         {"type": "web_search_call", "id": "ws_1"}]))
    assert r.text == "a"
    assert len(r.output_items) == 2


@pytest.mark.parametrize("body,match", [
    (["nope"], "not an object"),
    (_body("nope"), "non-list"),
    (_body([7]), "non-object item"),
    (_body([{"type": "message", "content": "str"}]), "non-list"),
    (_body([{"type": "function_call", "name": "f"}]), "call_id"),
    (_body([{"type": "function_call", "call_id": "c", "name": "f",
             "arguments": "{bad"}]), "valid JSON"),
    (_body([{"type": "function_call", "call_id": "c", "name": "f",
             "arguments": "3"}]), "non-object"),
])
def test_parser_malformed_envelopes_refuse_typed(
        body, match: str) -> None:
    with pytest.raises(LLMKitMalformedResponseError, match=match):
        _responses_response_to_chat("openai-responses", "x", body)


def test_parser_args_dict_passes_through() -> None:
    r = _responses_response_to_chat("openai-responses", "x", _body(
        [{"type": "function_call", "call_id": "c", "name": "f",
          "arguments": {"a": 1}}]))
    assert r.tool_calls[0].arguments == {"a": 1}


# -- the shared-layer additive rows --------------------------------------------

def test_data_alias_shares_one_lookup_instance() -> None:
    assert get_lookup("openai-responses") is get_lookup("openai")


def test_bundled_resolution_rides_the_alias() -> None:
    assert resolve("openai-responses", "gpt-5.5-pro") is not None


def test_finish_reason_table_carries_the_key() -> None:
    assert known_provider("openai-responses")


@pytest.mark.parametrize("key", ["openai", "openai-responses"])
def test_reasoning_tokens_carries_the_key(key: str) -> None:
    # The shared extractor answers on the Responses wire's usage
    # vocabulary (output_tokens_details) for the new key, keeping zero
    # change on the chat wire's.
    data = {"usage": {"output_tokens_details": {"reasoning_tokens": 5}}}
    if key == "openai-responses":
        assert _reasoning_tokens(key, data) == 5
    else:
        # The openai branch predates this provider and stays untouched.
        assert _reasoning_tokens(key, data) is None
    chat_vocab = {"usage": {"completion_tokens_details":
                            {"reasoning_tokens": 7}}}
    if key == "openai":
        assert _reasoning_tokens(key, chat_vocab) == 7
    else:
        assert _reasoning_tokens(key, chat_vocab) is None


# -- the provider wiring (the E2E seam, the strip-honesty face) ---------------


def _e2e_body() -> dict:
    return {
        "id": "resp_e2e", "object": "response", "status": "completed",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "hi there"}]}],
        "usage": {"input_tokens": 3, "output_tokens": 2,
                  "total_tokens": 5},
        "store": True,
    }


def test_complete_end_to_end_seam() -> None:
    import httpx
    from unittest.mock import MagicMock

    prov = build_provider("openai-responses", api_key="sk-test")
    prov._transport._client = MagicMock()
    prov._transport._client.post.return_value = httpx.Response(
        200, json=_e2e_body(),
        request=httpx.Request(
            "POST", "https://api.openai.com/v1/responses"))
    req = CompletionRequest(
        model="gpt-4.1-mini",
        messages=[Message(role=Role.USER, content="say hi")])
    out = prov.complete(req)
    assert isinstance(out, ResponsesResult)
    assert out.text == "hi there"
    assert out.response_id == "resp_e2e"
    # The URL seam rides one explicit /v1 under the family convention
    url_arg = prov._transport._client.post.call_args[0][0]
    assert url_arg.endswith("/v1/responses")
    assert "v1/v1" not in url_arg


def test_include_reasoning_strip_preserves_the_subclass() -> None:
    import httpx
    from unittest.mock import MagicMock

    body = {
        "id": "resp_strip", "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [
                {"type": "summary_text", "text": "thrashing"}]},
            {"type": "message", "content": [
                {"type": "output_text", "text": "answer"}]},
        ],
        "usage": {"input_tokens": 2, "output_tokens": 1,
                  "total_tokens": 3},
    }
    prov = build_provider("openai-responses", api_key="sk-test")
    prov._transport._client = MagicMock()
    prov._transport._client.post.return_value = httpx.Response(
        200, json=body,
        request=httpx.Request(
            "POST", "https://api.openai.com/v1/responses"))
    req = CompletionRequest(
        model="gpt-4.1-mini",
        messages=[Message(role=Role.USER, content="q")],
        include_reasoning=False)
    out = prov.complete(req)
    assert isinstance(out, ResponsesResult)
    assert out.reasoning is None
    assert out.response_id == "resp_strip"
    assert out.text == "answer"


def _sse(etype: str, **extra):
    from llmkit.stream_pump import SSEEvent, SSEKind
    data = {"type": etype}
    data.update(extra)
    return SSEEvent(SSEKind.DATA, etype, data)


def _new_stream_state():
    from llmkit.providers.openai_responses.sse_responses import (
        _new_responses_stream_state,
    )
    return _new_responses_stream_state("openai-responses")


def _stream_step(state, sse, include_reasoning=None):
    from llmkit.providers.openai_responses.sse_responses import (
        _responses_stream_step,
    )
    return list(_responses_stream_step(
        sse, state=state, provider_key="openai-responses",
        include_reasoning=include_reasoning))


def _terminal_event(**overrides):
    resp = {"id": "resp_s", "object": "response", "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "hi there"}]},
                {"type": "function_call", "call_id": "call_9",
                 "name": "get", "arguments": '{"b": 2}'}],
            "usage": {"input_tokens": 1, "output_tokens": 2,
                      "total_tokens": 3}}
    resp.update(overrides)
    return _sse("response.completed", response=resp)


def test_complete_stream_end_to_end_semantic() -> None:
    from unittest.mock import MagicMock

    terminal = {"id": "resp_s", "object": "response",
                "status": "completed",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": "hello there"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 2,
                          "total_tokens": 3}}
    lines = [
        'data: {"type": "response.output_text.delta", "delta": "he"}',
        "",
        'data: {"type": "response.output_text.delta", "delta": "llo"}',
        "",
        "data: " + json.dumps({"type": "response.completed",
                               "response": terminal}),
        "",
    ]
    prov = build_provider("openai-responses", api_key="sk-test")
    prov._transport._client = MagicMock()
    cm = MagicMock()
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    prov._transport._client.stream.return_value = cm
    req = CompletionRequest(
        model="gpt-4.1-mini",
        messages=[Message(role=Role.USER, content="say")])
    chunks = list(prov.complete_stream(req))
    assert "".join(c.text for c in chunks) == "hello there"
    last = chunks[-1]
    assert last.final and last.finish_reason == "stop"
    assert last.usage == {"input_tokens": 1, "output_tokens": 2,
                          "cached_input_tokens": None,
                          "cache_creation_input_tokens": None,
                          "reasoning_tokens": None}
    args, kwargs = prov._transport._client.stream.call_args
    assert args[0] == "POST" and args[1].endswith("/v1/responses")
    assert kwargs["json"]["stream"] is True


def test_acomplete_stream_end_to_end_semantic() -> None:
    import asyncio
    from unittest.mock import MagicMock

    lines = [
        'data: {"type": "response.output_text.delta", "delta": "he"}',
        "",
        "data: " + json.dumps({"type": "response.completed",
                               "response": {
                                   "id": "resp_a", "object": "response",
                                   "status": "completed",
                                   "output": [{"type": "message",
                                               "content": [
                                                   {"type": "output_text",
                                                    "text": "hello"}]}],
                                   "usage": {"input_tokens": 1,
                                             "output_tokens": 1,
                                             "total_tokens": 2}}}),
        "",
    ]

    class _Ctx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def aiter_lines(self):
            for ln in lines:
                yield ln

        @property
        def status_code(self):
            return 200

    prov = build_provider("openai-responses", api_key="sk-test")
    fake_async = MagicMock()
    fake_async.stream.return_value = _Ctx()
    prov._transport.async_client = MagicMock(return_value=fake_async)
    req = CompletionRequest(
        model="gpt-4.1-mini",
        messages=[Message(role=Role.USER, content="say")])

    async def _run():
        return [c async for c in prov.acomplete_stream(req)]

    chunks = asyncio.run(_run())
    assert "".join(c.text for c in chunks) == "hello"
    assert chunks[-1].final and chunks[-1].usage is not None


def test_stream_text_deltas_are_incremental() -> None:
    state = _new_stream_state()
    c1 = _stream_step(
        state, _sse("response.output_text.delta", delta="hel"))[0]
    assert c1.text == "hel"
    assert c1.final is False and c1.finish_reason is None
    term = _stream_step(state, _terminal_event(
        output=[{"type": "message", "content": [
            {"type": "output_text", "text": "hello"}]},
            {"type": "function_call", "call_id": "call_9",
             "name": "get", "arguments": '{"b": 2}'}]))
    final = term[-1]
    assert len(term) == 2  # the tool_calls chunk + the terminal chunk
    assert final.final and final.finish_reason == "tool_calls"
    # the terminal carries exactly the unseen remainder
    assert final.text == "lo"
    assert final.usage == {"input_tokens": 1, "output_tokens": 2,
                           "cached_input_tokens": None,
                           "cache_creation_input_tokens": None,
                           "reasoning_tokens": None}


def test_stream_tool_call_completes_once() -> None:
    state = _new_stream_state()
    assert _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item1", "call_id": "call_9",
        "name": "get"})) == []
    assert _stream_step(
        state, _sse("response.function_call_arguments.delta",
                    item_id="item1", delta='{"b":')) == []
    assert _stream_step(
        state, _sse("response.function_call_arguments.delta",
                    item_id="item1", delta=" 2}")) == []
    chunks = _stream_step(state, _terminal_event())
    tc = [c for c in chunks if c.tool_calls]
    assert len(tc) == 1
    assert tc[0].tool_calls[0] == ToolCall(
        id="call_9", name="get", arguments={"b": 2})


def test_stream_flushes_call_absent_from_terminal() -> None:
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "call_id": "call_x", "name": "get"}))
    _stream_step(state, _sse("response.function_call_arguments.delta",
                             item_id="call_x", delta='{"a": 1}'))
    chunks = _stream_step(state, _sse("response.completed", response={
        "id": "r", "status": "completed",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}]}))
    calls = [c.tool_calls for c in chunks if c.tool_calls]
    assert calls and calls[0][0].id == "call_x"
    assert calls[0][0].arguments == {"a": 1}


def test_stream_truncated_flush_is_tolerant() -> None:
    from llmkit.providers.openai_responses.sse_responses import (
        _responses_stream_final,
    )
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item1", "call_id": "call_1",
        "name": "get"}))
    _stream_step(state, _sse("response.function_call_arguments.delta",
                             item_id="item1", delta='{"a": '))
    chunk = _responses_stream_final(state)
    assert chunk is not None and chunk.final and chunk.truncated
    assert chunk.tool_calls[0].arguments == {}
    # the terminal path keeps its strict decoder: clean-end garbage
    # args refuse typed, exactly like the non-streaming parse
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "call_id": "call_x", "name": "get"}))
    _stream_step(state, _sse("response.function_call_arguments.delta",
                             item_id="call_x", delta="not-json"))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.completed", response={
            "id": "r", "status": "completed", "output": []}))


def test_stream_bare_error_event_raises_typed() -> None:
    state = _new_stream_state()
    with pytest.raises(LLMKitProviderError, match="stream error"):
        _stream_step(state, _sse("error", code="overload", message="busy"))


def test_stream_reasoning_text_delta_faces() -> None:
    state = _new_stream_state()
    chunk = _stream_step(state, _sse(
        "response.reasoning_text.delta", delta="raw thought"))[0]
    assert chunk.text == "" and chunk.reasoning == "raw thought"
    state = _new_stream_state()
    assert _stream_step(
        state, _sse("response.reasoning_text.delta", delta="raw"),
        include_reasoning=False) == []
    # The terminal remainder face: exactly what the deltas did not
    # already say -- never a re-send of the streamed prefix.
    state = _new_stream_state()
    _stream_step(state, _sse("response.reasoning_text.delta",
                             delta="raw thought"))
    resp = {"id": "r", "status": "completed", "output": [
        {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "raw thought tail"}]},
        {"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}]}
    final = _stream_step(state, _sse(
        "response.completed", response=resp))[-1]
    assert final.reasoning == " tail"


def test_stream_refusal_delta_streams_as_text() -> None:
    state = _new_stream_state()
    chunk = _stream_step(state, _sse("response.refusal.delta",
                                     delta="can't"))[0]
    assert chunk.text == "can't" and chunk.reasoning is None


def test_stream_mismatch_suppresses_never_resends() -> None:
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_text.delta", delta="abc"))
    chunks = _stream_step(state, _terminal_event(
        output=[{"type": "message", "content": [
            {"type": "output_text", "text": "xyz"}]}]))
    assert chunks[-1].text == ""


def test_stream_done_face_replaces_streamed_deltas() -> None:
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item1", "call_id": "call_9",
        "name": "get"}))
    _stream_step(state, _sse("response.function_call_arguments.delta",
                             item_id="item1", delta='{"b":'))
    _stream_step(state, _sse("response.function_call_arguments.done",
                             item_id="item1", arguments='{"b": 3}'))
    chunks = _stream_step(state, _terminal_event(
        output=[{"type": "function_call", "call_id": "call_9",
                 "name": "get", "arguments": '{"b": 3}'}]))
    tc = [c for c in chunks if c.tool_calls]
    assert tc[0].tool_calls[0].arguments == {"b": 3}


def test_stream_double_terminal_mints_one_final() -> None:
    from llmkit.providers.openai_responses.sse_responses import (
        _responses_stream_final,
    )
    state = _new_stream_state()
    _stream_step(state, _terminal_event())
    assert _stream_step(state, _terminal_event()) == []
    assert _responses_stream_final(state) is None


def test_stream_options_stream_face_refuses() -> None:
    with pytest.raises(LLMKitRequestError, match="unsupported option"):
        _build_responses_payload("m", [], options={"stream": True})


def test_stream_event_type_field_fallback() -> None:
    from llmkit.stream_pump import SSEEvent, SSEKind
    state = _new_stream_state()
    chunks = _stream_step(state, SSEEvent(
        SSEKind.DATA, "response.output_text.delta", {"delta": "ev"}))
    assert chunks[0].text == "ev"


def test_added_event_inline_arguments_face_flows() -> None:
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item1", "call_id": "call_i",
        "name": "f", "arguments": '{"z": 9}'}))
    chunks = _stream_step(state, _sse("response.completed", response={
        "id": "r", "status": "completed", "output": []}))
    calls = [c.tool_calls for c in chunks if c.tool_calls]
    assert calls and calls[0][0].arguments == {"z": 9}


def test_complete_stream_truncates_through_the_template() -> None:
    from unittest.mock import MagicMock

    lines = [
        "event: response.output_item.added",
        'data: {"type": "response.output_item.added", "item": '
        '{"type": "function_call", "id": "item1", "call_id": "c1", '
        '"name": "f"}}',
        "",
        'data: {"type": "response.function_call_arguments.delta", '
        '"item_id": "item1", "delta": "{\\"a\\": "}',
        "",
    ]
    prov = build_provider("openai-responses", api_key="sk-test")
    prov._transport._client = MagicMock()
    cm = MagicMock()
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    prov._transport._client.stream.return_value = cm
    req = CompletionRequest(
        model="gpt-4.1-mini",
        messages=[Message(role=Role.USER, content="call it")])
    chunks = list(prov.complete_stream(req))
    marks = [c for c in chunks if c.truncated]
    assert len(marks) == 1
    m = marks[0]
    assert m.final and m.finish_reason is None
    assert [tc.id for tc in m.tool_calls] == ["c1"]
    assert m.tool_calls[0].truncated and m.tool_calls[0].arguments == {}

def test_state_round_trip_call_id_chain() -> None:
    """The multi-turn chain: the wire's call_id -> ToolCall -> the
    caller replays ToolUseBlock/ToolResultBlock -> the next payload
    carries the linked items. Every link rides its own typed face;
    the chain pins keep the three homes from drifting apart."""
    body = {"id": "resp_1", "object": "response", "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "I'll look"}]},
                {"type": "function_call", "id": "fc_1",
                 "call_id": "call_x", "name": "get",
                 "arguments": '{"q": "w"}'}]}
    res = _responses_response_to_chat("openai-responses", "test", body)
    assert res.tool_calls[0].id == "call_x"

    replay = [
        Message(role=Role.ASSISTANT, content=[
            ToolUseBlock(id=res.tool_calls[0].id, name="get",
                         input={"q": "w"})]),
        Message(role=Role.TOOL, content=[
            ToolResultBlock(tool_call_id=res.tool_calls[0].id,
                            content='{"temp": 21}')])]
    items = _messages_to_responses_input(replay)
    assert items == [
        {"type": "function_call", "call_id": "call_x", "name": "get",
         "arguments": '{"q": "w"}'},
        {"type": "function_call_output", "call_id": "call_x",
         "output": '{"temp": 21}'}]
    payload = _build_responses_payload("m", replay, options={})
    kinds = [(i.get("type"), i.get("call_id")) for i in payload["input"]]
    assert kinds == [
        ("function_call", "call_x"),
        ("function_call_output", "call_x")]


def test_state_round_trip_encrypted_reasoning_and_response_id() -> None:
    """Stateless replay: the first response's state faces extract
    (response_id/store on the result, the reasoning item kept whole
    with its encrypted_content riding output_items) and the caller
    feeds the response_id + include face back through the options
    allowlist verbatim on the next request."""
    body = {"id": "resp_1", "object": "response", "status": "completed",
            "store": True,
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [
                    {"type": "summary_text", "text": "pondered"}],
                 "encrypted_content": "gAAAA-blob-9"},
                {"type": "message", "content": [
                    {"type": "output_text", "text": "done"}]}]}
    res = _responses_response_to_chat("openai-responses", "test", body)
    assert res.response_id == "resp_1"
    assert res.store is True
    reasoning_item = next(
        i for i in res.output_items if i.get("type") == "reasoning")
    assert reasoning_item["encrypted_content"] == "gAAAA-blob-9"
    assert res.reasoning == "pondered"

    payload = _build_responses_payload(
        "m", [],
        options={"previous_response_id": res.response_id, "store": True,
                 "include": ["reasoning.encrypted_content"]})
    assert payload["previous_response_id"] == "resp_1"
    assert payload["store"] is True
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_stream_clean_terminal_builds_no_marker() -> None:
    from llmkit.providers.openai_responses.sse_responses import (
        _responses_stream_final,
    )
    # The terminal event marks the clean exit; the finally's
    # truncated-marker builder must then refuse to fire.
    state = _new_stream_state()
    _stream_step(state, _terminal_event())
    assert _responses_stream_final(state) is None
    assert state["lifecycle"].clean_exit and not state["lifecycle"].errored


def test_stream_reasoning_delta_faces() -> None:
    state = _new_stream_state()
    chunk = _stream_step(state, _sse(
        "response.reasoning_summary_text.delta", delta="think"))[0]
    assert chunk.text == "" and chunk.reasoning == "think"
    # the strip law: include_reasoning=False strips the deltas
    state = _new_stream_state()
    assert _stream_step(
        state, _sse("response.reasoning_summary_text.delta",
                    delta="think"), include_reasoning=False) == []
    # the terminal carries exactly the unseen remainder
    state = _new_stream_state()
    _stream_step(state, _sse("response.reasoning_summary_text.delta",
                             delta="think"))
    resp = {"id": "r", "status": "completed", "output": [
        {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "thinking hard"}]},
        {"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}]}
    final = _stream_step(state, _sse(
        "response.completed", response=resp))[-1]
    assert final.reasoning == "ing hard"
    state = _new_stream_state()
    _stream_step(state, _sse("response.reasoning_summary_text.delta",
                             delta="think"))
    final = _stream_step(state, _sse(
        "response.completed", response=dict(resp)),
        include_reasoning=False)[-1]
    assert final.reasoning is None


def test_stream_failed_refuses_typed() -> None:
    state = _new_stream_state()
    with pytest.raises(LLMKitProviderError, match="failed"):
        _stream_step(state, _sse("response.failed", response={
            "id": "r", "status": "failed",
            "error": {"message": "boom"}, "output": []}))


def test_stream_unknown_types_ride_through() -> None:
    from llmkit.stream_pump import SSEEvent, SSEKind
    state = _new_stream_state()
    assert _stream_step(state, _sse(
        "response.file_search_call.in_progress", id="fs_1")) == []
    assert _stream_step(state, _sse("response.output_item.added", item={
        "type": "reasoning", "id": "rs_1"})) == []
    assert _stream_step(state, SSEEvent(SSEKind.DONE, "", None)) == []


def test_stream_stop_details_rides_incomplete() -> None:
    state = _new_stream_state()
    final = _stream_step(state, _sse("response.incomplete", response={
        "id": "r", "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "par"}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1,
                  "total_tokens": 2}}))[-1]
    assert final.finish_reason == "length"
    assert final.stop_details == {"reason": "max_output_tokens"}
    assert final.text == "par" and final.final


def test_stream_malformed_faces_refuse() -> None:
    from llmkit.stream_pump import SSEEvent, SSEKind
    state = _new_stream_state()
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, SSEEvent(SSEKind.DATA, "", None))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.output_text.delta",
                                 delta=None))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.function_call_arguments.delta",
                                 item_id="missing", delta="x"))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.output_item.added"))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.output_item.added", item={
            "type": "function_call", "call_id": "c"}))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.completed"))
    with pytest.raises(LLMKitMalformedResponseError):
        _stream_step(state, _sse("response.function_call_arguments.done",
                                 arguments=None))
    with pytest.raises(LLMKitMalformedResponseError):
        # an EMPTY type is the malformed face; a non-empty unknown
        # type rides through (test_stream_unknown_types_ride_through)
        _stream_step(state, _sse(""))


# -- the review-cure faces (conflicts, walker edges, status faces) -----------


def test_builder_refuses_ambiguous_max_faces() -> None:
    with pytest.raises(LLMKitRequestError, match="one output-token face"):
        _build_responses_payload(
            "m", [], options={"max_tokens": 1, "max_output_tokens": 2})


def test_builder_refuses_parallel_tool_call_conflicts() -> None:
    with pytest.raises(LLMKitRequestError, match="parallel_tool_calls"):
        _build_responses_payload(
            "m", [], options={"parallel_tool_calls": True},
            tool_choice=ToolChoice.tool("get",
                                        disable_parallel_tool_use=True))


def test_builder_refuses_a_nondict_text_option() -> None:
    with pytest.raises(LLMKitRequestError, match="must be a dict"):
        _build_responses_payload("m", [], options={"text": "x"})


def test_builder_accepts_verbosity_and_reasoning_dict() -> None:
    payload = _build_responses_payload(
        "m", [], options={"verbosity": "low"})
    assert payload["verbosity"] == "low"
    # The dict layer rides a reasoning row (the sibling pin holds the
    # typed refusal on a non-reasoning model); the resolved native
    # effort maps into the envelope.
    payload = _build_responses_payload(
        "gpt-5.5-pro", [], reasoning={"effort": "low"})
    assert payload["reasoning"] == {"effort": "low"}


def test_reasoning_on_nonreasoning_model_refuses_typed() -> None:
    with pytest.raises(LLMKitNotSupportedError, match="reasoning"):
        _build_responses_payload("gpt-4.1-mini", [], reasoning="on")


def test_builder_refuses_empty_and_nontyped_content() -> None:
    with pytest.raises(LLMKitRequestError, match="empty"):
        _messages_to_responses_input([_msg(Role.USER, [])])
    with pytest.raises(LLMKitRequestError, match="non-list message content"):
        _messages_to_responses_input(
            [Message(role=Role.USER, content=None)])


def test_walker_refuses_tool_result_nonstr_content() -> None:
    with pytest.raises(LLMKitRequestError, match="string"):
        _messages_to_responses_input([
            _msg(Role.TOOL, [ToolResultBlock(tool_call_id="c", content=5)])])


def test_walker_refuses_toolturn_image_mix_and_assistant_images() -> None:
    with pytest.raises(LLMKitRequestError, match="replay shape"):
        _messages_to_responses_input([
            _msg(Role.ASSISTANT, [
                ToolUseBlock(id="c1", name="f", input={}),
                ImageBlock(data=b"x", media_type="image/png")])])
    with pytest.raises(LLMKitRequestError, match="assistant turn"):
        _messages_to_responses_input([
            _msg(Role.ASSISTANT, [
                ImageBlock(data=b"x", media_type="image/png")])])


def test_walker_emits_two_call_items_in_block_order() -> None:
    items = _messages_to_responses_input([
        _msg(Role.ASSISTANT, [
            ToolUseBlock(id="c1", name="f", input={}),
            ToolUseBlock(id="c2", name="g", input={})])])
    assert [i.get("type") for i in items] == [
        "function_call", "function_call"]
    assert [i["call_id"] for i in items] == ["c1", "c2"]


def test_walker_prose_join_face() -> None:
    items = _messages_to_responses_input([
        _msg(Role.USER, [TextBlock(text="a"), TextBlock(text="b")])])
    assert items[0]["content"] == "a b"


def test_tool_dict_without_description_omits_the_key() -> None:
    payload = _build_responses_payload(
        "m", [], tools=[{"name": "f", "parameters": {}}])
    assert "description" not in payload["tools"][0]


def test_parser_refuses_unknown_status_faces() -> None:
    for st in ("cancelled", "queued", "in_progress", 7):
        with pytest.raises(LLMKitMalformedResponseError, match="status"):
            _responses_response_to_chat(
                "openai-responses", "x", _body([], status=st))


def test_usage_canonical_shape_no_total_tokens() -> None:
    # The canonical one-home law: every canonical key present (the
    # slots the wire omits ride None); no ad-hoc total_tokens key.
    r = _responses_response_to_chat("openai-responses", "x", _body(
        [{"type": "message", "content": [
            {"type": "output_text", "text": "hi"}]}],
        usage={"input_tokens": 3, "output_tokens": 2,
               "total_tokens": 5}))
    assert r.usage == {"input_tokens": 3, "output_tokens": 2,
                       "cached_input_tokens": None,
                       "cache_creation_input_tokens": None,
                       "reasoning_tokens": None}


def test_usage_string_slot_refuses_typed() -> None:
    body = _body([{"type": "message", "content": [
        {"type": "output_text", "text": "hi"}]}],
        usage={"input_tokens": "3", "output_tokens": 2})
    with pytest.raises(LLMKitMalformedResponseError, match="input_tokens"):
        _responses_response_to_chat("openai-responses", "x", body)


# -- the minimum-output floor (the bundle grace) -----------------------

def test_floor_lifts_a_tiny_ask_with_the_warn() -> None:
    buf = io.StringIO()
    log = logging.getLogger("llmkit")
    handler = logging.StreamHandler(buf)
    log.addHandler(handler)
    log.setLevel(logging.WARNING)
    try:
        payload = _build_responses_payload(
            "gpt-6.2-sol", [_msg(Role.USER, "hi")],
            options={"max_tokens": 1})
    finally:
        log.removeHandler(handler)
    assert payload["max_output_tokens"] == 16
    assert "lifted to the" in buf.getvalue()


def test_floor_lifts_15_and_rides_16_and_100() -> None:
    p = _build_responses_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        options={"max_tokens": 15})
    assert p["max_output_tokens"] == 16
    p = _build_responses_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        options={"max_tokens": 16})
    assert p["max_output_tokens"] == 16
    p = _build_responses_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        options={"max_tokens": 100})
    assert p["max_output_tokens"] == 100


def test_floor_reads_at_the_alias_chain() -> None:
    # the wire key resolves to the openai bundle (one instance, one
    # era); the row is read at this route's own spelling
    lk = get_lookup("openai-responses")
    row = lk.minimum_output_cap()
    assert row is not None and row["openai-responses"] == 16


def test_chat_wire_builder_never_clamps() -> None:
    # The openai CHAT wire reads no floor: its validate_options keys
    # only max_tokens/max_completion_tokens, so a max_output_tokens
    # passthrough is impossible at the seam. A reasoning-classified
    # model maps the caller's max_tokens onto max_completion_tokens;
    # the classification premise is probed here, not assumed.
    from llmkit.providers.openai.convert import (
        _build_payload,
        _is_reasoning_model,
    )
    assert _is_reasoning_model("gpt-6.2-sol") is True
    payload = _build_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        stream=False, options={"max_tokens": 1})
    # The no-floor law reads: the tiny ask rides UNLIFTED on the
    # classification-chosen key (a floor face would have lifted it),
    # and no max_output_tokens key ever appears.
    assert payload["max_completion_tokens"] == 1
    assert "max_tokens" not in payload
    assert "max_output_tokens" not in payload


def test_broken_bundle_degrades_to_none() -> None:
    from llmkit.providers.openai_responses.convert_responses import (
        _route_minimum_floor,
    )
    lk = get_lookup("openai-responses")
    saved_loaded = lk._loaded

    def _broken_path() -> None:
        raise LLMKitConfigurationError(
            "bundled model data missing (pin probe)")

    # Both degrades together: the cached era must be cleared (the
    # fast path would return it without ever consulting the data
    # path) and the data path must raise (the loader's documented
    # LLMKitConfigurationError arm). The warn rides the next pin;
    # this one pins the None face alone.
    lk._data_path = _broken_path
    lk._loaded = None
    try:
        assert _route_minimum_floor() is None
    finally:
        del lk.__dict__["_data_path"]
        lk._loaded = saved_loaded


def test_broken_bundle_degrade_warns() -> None:
    from llmkit.providers.openai_responses.convert_responses import (
        _route_minimum_floor,
    )
    lk = get_lookup("openai-responses")
    saved_loaded = lk._loaded

    def _broken_path() -> None:
        raise LLMKitConfigurationError(
            "bundled model data missing (pin probe)")

    handler = logging.StreamHandler(io.StringIO())
    log = logging.getLogger("llmkit")
    log.addHandler(handler)
    lk._data_path = _broken_path
    lk._loaded = None
    try:
        assert _route_minimum_floor() is None
        assert "degraded to no-floor:" in handler.stream.getvalue()
    finally:
        log.removeHandler(handler)
        del lk.__dict__["_data_path"]
        lk._loaded = saved_loaded


def test_no_declared_row_never_clamps() -> None:
    from llmkit.providers.openai_responses.convert_responses import (
        _build_responses_payload,
    )
    from llmkit.model_catalog import _Loaded

    lk = get_lookup("openai-responses")
    saved_loaded = lk._loaded

    # The missing-row face: the era record loads clean with no floor
    # declared -- the ask rides verbatim, the payload is never lifted.
    def _era():
        return _Loaded()
    lk._loaded = _era()
    try:
        payload = _build_responses_payload(
            "gpt-6.2-sol", [_msg(Role.USER, "hi")],
            options={"max_output_tokens": 1})
        assert payload["max_output_tokens"] == 1
    finally:
        lk._loaded = saved_loaded


def test_caller_native_below_floor_lifts() -> None:
    # The precedence face: a below-floor ask lifts no matter which
    # face carried it -- the caller's own native max_output_tokens
    # included (the wire floor is a wire fact, not a cap judgment);
    # an at-or-above ask rides verbatim.
    from llmkit.providers.openai_responses.convert_responses import (
        _build_responses_payload,
    )
    payload = _build_responses_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        options={"max_output_tokens": 3})
    assert payload["max_output_tokens"] == 16
    payload = _build_responses_payload(
        "gpt-6.2-sol", [_msg(Role.USER, "hi")],
        options={"max_output_tokens": 20})
    assert payload["max_output_tokens"] == 20


def test_non_mapping_options_refuse_typed():
    from llmkit.providers.openai_responses.convert_responses import (
        _build_responses_payload,
    )
    # A scalar options value is caller error: a string, an int, and a
    # pair-list that would silently mimic a dict all refuse typed at
    # the door.
    for bad in ("stream=1", 42, ["max_tokens", 10]):
        with pytest.raises(LLMKitRequestError, match="must be a dict"):
            _build_responses_payload(
                "gpt-6.2-sol", [_msg(Role.USER, "hi")], options=bad)


def test_extended_usage_counts_integer_gated_typed():
    from llmkit.providers.openai_responses.parse_responses import (
        _responses_response_to_chat,
    )
    cases = [
        ({"input_tokens": "7"}, "input_tokens"),
        ({"input_tokens": False}, "input_tokens"),
        ({"output_tokens": -2}, "output_tokens"),
        ({"output_tokens_details": {"reasoning_tokens": "7"}},
         "reasoning_tokens"),
        ({"output_tokens_details": {"reasoning_tokens": True}},
         "reasoning_tokens"),
        ({"input_tokens_details": {"cached_tokens": -1}},
         "cached_tokens"),
    ]
    for usage_raw, slot in cases:
        resp = {"id": "r", "model": "m", "status": "completed",
                "usage": {"input_tokens": 5, "output_tokens": 3,
                          **usage_raw}}
        with pytest.raises(LLMKitMalformedResponseError, match=slot):
            _responses_response_to_chat(
                "openai-responses", "stream", resp)
    good = {"id": "r", "model": "m", "status": "completed",
            "usage": {"input_tokens": 5, "output_tokens": 3,
                      "output_tokens_details": {"reasoning_tokens": 1},
                      "input_tokens_details": {"cached_tokens": 2}}}
    result = _responses_response_to_chat(
        "openai-responses", "stream", good)
    assert result.usage["reasoning_tokens"] == 1
    assert result.usage["cached_input_tokens"] == 2


def test_stream_inline_args_seed_is_provisional():
    # The inline seed is consumed ONLY when no delta ever arrives:
    # a gateway that both inlines and streams never yields the
    # concatenated double-emit -- its deltas supersede the seed (the
    # done face still REPLACES both). The flush face (the call
    # absent from the terminal output) is where the seed matters.
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item_p", "call_id": "call_p",
        "name": "get", "arguments": '{"a": 1}'}))
    _stream_step(state, _sse("response.function_call_arguments.delta",
                             item_id="item_p", delta='{"b": 2}'))
    chunks = _stream_step(state, _sse("response.completed", response={
        "id": "r", "status": "completed",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}]}))
    calls = [c.tool_calls for c in chunks if c.tool_calls]
    assert calls and calls[0][0].id == "call_p"
    assert calls[0][0].arguments == {"b": 2}


def test_stream_inline_only_seeds_the_arguments():
    # An inliner that never streams: the seed IS the arguments on
    # the same flush face (the tolerant flush stays honest).
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item_q", "call_id": "call_q",
        "name": "get", "arguments": '{"a": 1}'}))
    chunks = _stream_step(state, _sse("response.completed", response={
        "id": "r", "status": "completed",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}]}))
    calls = [c.tool_calls for c in chunks if c.tool_calls]
    assert calls and calls[0][0].id == "call_q"
    assert calls[0][0].arguments == {"a": 1}


def test_stream_truncated_flush_carries_the_inline_seed():
    # The truncated marker's flush faces the same seed law: a call
    # that only inlined (no deltas ever arrived) still yields its
    # seeded arguments on the truncated chunk.
    from llmkit.providers.openai_responses.sse_responses import (
        _responses_stream_final,
    )
    state = _new_stream_state()
    _stream_step(state, _sse("response.output_item.added", item={
        "type": "function_call", "id": "item_s", "call_id": "call_s",
        "name": "get", "arguments": '{"a": 1}'}))
    chunk = _responses_stream_final(state)
    assert chunk is not None and chunk.final and chunk.truncated
    assert chunk.tool_calls[0].arguments == {"a": 1}


def test_terminal_dispatch_reads_the_constant_behaviorally(
    monkeypatch,
):
    # The load-bearing face, behaviorally: the dispatch reads the
    # module's constant -- flipping its value retires the retired
    # event from the terminal set (a comment can fake a source
    # match; a flipped constant cannot).
    from llmkit.providers.openai_responses import sse_responses as sse_mod

    monkeypatch.setattr(
        sse_mod, "_TERMINAL_EVENTS", ("response.completed",))
    state = _new_stream_state()
    chunks = _stream_step(state, _sse("response.incomplete", response={
        "id": "r", "status": "incomplete", "output": []}))
    assert chunks == []  # non-terminal under the flipped constant