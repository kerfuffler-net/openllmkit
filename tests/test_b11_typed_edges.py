"""B11 typed-edges sweep pins (D1): the boundary types every edge --
the ToolCall construction gates, the strict parse_json door, the
pricing-declaration face, the typed gemini/embed/format/option doors,
and the provider parse faces that refuse their wire bugs beside the
shared gate law."""

import pytest

from llmkit.errors import (
    LLMKitJsonError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.json_parse import parse_json


# -- the ToolCall construction gates (#22 + #34) --------------------------

def test_toolcall_gates_refuse_typed():
    from llmkit.types import ToolCall
    with pytest.raises(LLMKitRequestError, match="name must be a non-empty string"):
        ToolCall(id="c1", name="")
    with pytest.raises(LLMKitRequestError, match="name must be a non-empty string"):
        ToolCall(id="c1", name=None)
    with pytest.raises(LLMKitRequestError, match="id must be a string"):
        ToolCall(id=None, name="n")
    with pytest.raises(LLMKitRequestError, match="arguments must be a dict"):
        ToolCall(id="c1", name="n", arguments="{}")


def test_toolcall_gemini_empty_id_default_survives():
    # Gemini omits ``id`` on legitimate functionCall parts: "" stays
    # the designed default (a string, passable), only a non-string
    # id refuses.
    from llmkit.types import ToolCall
    assert ToolCall(id="", name="search").id == ""


def test_openai_parse_door_refuses_nameless_call():
    from llmkit.providers.openai.convert_parse import _openai_response_to_chat
    doc = {
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": None, "arguments": "{}"},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {},
    }
    with pytest.raises(LLMKitMalformedResponseError, match="lacks id or name"):
        _openai_response_to_chat("openai", "m", doc)


def test_gemini_parser_refuses_nameless_call():
    from llmkit.providers.gemini.parse import _part_to_tool_call
    with pytest.raises(LLMKitProviderError, match="no/null name"):
        _part_to_tool_call({"functionCall": {"name": ""}}, "gemini")


def test_gemini_parser_no_falsy_laundering_of_wire_bugs():
    from llmkit.providers.gemini.parse import _part_to_tool_call
    # A present non-string id and a present non-dict args ride the
    # gate's refusal face; they must not vanish into the designed
    # ""/{} absent-key defaults.
    with pytest.raises(LLMKitProviderError, match="rejected at construction"):
        _part_to_tool_call(
            {"functionCall": {"name": "f", "id": 0, "args": {}}}, "gemini")
    with pytest.raises(LLMKitProviderError, match="rejected at construction"):
        _part_to_tool_call(
            {"functionCall": {"name": "f", "id": "ok", "args": None}},
            "gemini")
    # The absent-key defaults survive the de-laundering.
    tc = _part_to_tool_call(
        {"functionCall": {"name": "f", "args": {"a": 1}}}, "gemini")
    assert tc.id == "" and tc.arguments == {"a": 1}


def test_ollama_degrade_skips_gate_refused_entry():
    from llmkit.providers.ollama.tool_calls import _extract_tool_calls
    # A non-string name rides past the falsy-name guard (truthy) into
    # the typed gate, which refuses it; the row degrades like every
    # malformed entry. A list-arguments value stays the documented
    # _raw degrade (a dict, the gate accepts).
    calls = _extract_tool_calls(
        {"tool_calls": [{"function": {"name": 123, "arguments": {}}}]}
    )
    assert calls == []
    raw = _extract_tool_calls(
        {"tool_calls": [{"function": {"name": "f", "arguments": [1, 2]}}]}
    )
    assert len(raw) == 1 and raw[0].arguments == {"_raw": [1, 2]}


def test_responses_flush_degrades_on_malformed_item():
    from llmkit.providers.openai_responses.sse_responses import _flush_call
    # The in-flight item carries ``parts`` (the buffered decode):
    # an unparsable buffer drops to the degraded truncated form
    # (empty arguments), never the unbuildable loud edge.
    tc = _flush_call(
        {"call_id": "c1", "name": "f", "parts": ["{bad"]}, "openai"
    )
    assert tc.arguments == {}


def test_openai_stream_flush_degrades_on_gate_refusal():
    from llmkit.providers.openai.sse import _flush_in_flight_core
    calls = _flush_in_flight_core(
        {0: {"id": None, "name": "f", "arguments_buffer": "{}"}},
        None, "openai", strict=False,
    )
    assert calls == []


# -- the strict parse_json door (#20) --------------------------------------

def test_parse_json_strict_runs_no_ladder():
    # The ladder still repairs by default; the strict door refuses.
    fenced = '```json\n{"a": 1}\n```'
    assert parse_json(fenced).data == {"a": 1}
    with pytest.raises(LLMKitJsonError, match="strict"):
        parse_json(fenced, strict=True)
    prose = 'Here you go: {"a": 1}'
    assert parse_json(prose).data == {"a": 1}
    with pytest.raises(LLMKitJsonError, match="strict"):
        parse_json(prose, strict=True)
    broken = '{"a": 1,}'
    assert parse_json(broken).data == {"a": 1}
    with pytest.raises(LLMKitJsonError, match="strict"):
        parse_json(broken, strict=True)


def test_parse_json_strict_accepts_clean_object():
    parsed = parse_json('{"a": 1, "b": [2, 3]}', strict=True)
    assert parsed.data == {"a": 1, "b": [2, 3]}
    assert parsed.steps == ()


def test_parse_json_strict_keeps_decode_door_face():
    with pytest.raises(LLMKitJsonError, match="not an object"):
        parse_json("[1, 2]", strict=True)


# -- the pricing-declaration face (#26) ------------------------------------

def test_declared_pricing_requires_complete_rates():
    from llmkit.model_info import ModelPricing
    from llmkit.model_resolve import _declared
    assert _declared(None) is False
    assert _declared("") is False
    assert _declared(0) is True
    assert _declared(ModelPricing()) is False
    real = ModelPricing(input_per_million=5.0, output_per_million=25.0)
    assert _declared(real) is True


# -- the typed gemini embeddings door (#27) --------------------------------

def test_gemini_embed_door_refuses_absent_list():
    from llmkit.providers.gemini.parse import _parse_embed_response
    with pytest.raises(LLMKitProviderError, match="no 'embeddings'"):
        _parse_embed_response("gemini", "m", {})
    with pytest.raises(LLMKitProviderError, match="not a list"):
        _parse_embed_response("gemini", "m", {"embeddings": {"a": "b"}})
    # A truthy non-list values row is the malformed-envelope law's
    # face; a clean vector parses through.
    with pytest.raises(LLMKitProviderError, match="values"):
        _parse_embed_response(
            "gemini", "m", {"embeddings": [{"values": {"a": "b"}}]}
        )
    assert _parse_embed_response(
        "gemini", "m", {"embeddings": [{"values": [1.0]}]}
    ) == [[1.0]]


# -- the Responses numeric-option face (#28) -------------------------------

def test_responses_numeric_options_refuse_typed():
    from llmkit.providers.openai_responses.convert_responses import (
        _build_responses_payload,
    )
    for opts in ({"temperature": "hot"}, {"top_p": True},
                 {"temperature": [0.7]}):
        with pytest.raises(LLMKitRequestError, match="must be a number"):
            _build_responses_payload("m", [], options=opts)
    ok = _build_responses_payload(
        "m", [], options={"temperature": 0.7, "top_p": 0.9}
    )
    assert ok["temperature"] == 0.7
    assert ok["top_p"] == 0.9


# -- the gemini dict-tools gate (#33) ---------------------------------------

def test_gemini_tools_refuse_dict_items_typed():
    from llmkit.providers.gemini.convert import _tools_to_gemini
    ok = _tools_to_gemini([{"name": "f", "parameters": {}}])
    assert ok["functionDeclarations"][0]["name"] == "f"
    with pytest.raises(LLMKitRequestError, match="non-empty 'name'"):
        _tools_to_gemini([{"name": "", "parameters": {}}])
    with pytest.raises(LLMKitRequestError, match="needs a 'parameters' dict"):
        _tools_to_gemini([{"name": "f", "parameters": "x"}])
    with pytest.raises(LLMKitRequestError, match="must be Tool or dict"):
        _tools_to_gemini(["f"])


def test_gemini_tools_sanitize_rides_dict_parameters():
    from llmkit.providers.gemini.convert import _tools_to_gemini
    out = _tools_to_gemini([{
        "name": "f",
        "parameters": {"type": "OBJECT", "properties": {"x": {"type": "STRING"}}},
    }])
    assert out["functionDeclarations"][0]["parameters"]["type"] == "OBJECT"


# -- the typed format gate (#56) -------------------------------------------

def test_anthropic_profile_refuses_non_string_format_typed():
    from llmkit.schema_utils import (
        ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE,
        validate_schema_against_profile,
    )
    with pytest.raises(LLMKitRequestError, match="is not supported"):
        validate_schema_against_profile(
            {"type": "object", "format": 42},
            ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE,
        )
    validate_schema_against_profile(
        {"type": "string", "format": "email"},
        ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE,
    )


# -- the embed caller-input hoist (#55) ------------------------------------

class _NeverResolve:
    """A client whose _resolve must never fire: the hoisted caller-input
    gate is the first read, so a bad payload is refused without
    reaching it."""

    def _resolve(self, model, capability):
        raise AssertionError("the caller-input gate must ride before _resolve")


def test_embed_texts_gate_orders_before_resolution_sync():
    from llmkit.client_engine import _EmbedOp, _execute_embed_sync
    with pytest.raises(LLMKitRequestError, match="list of strings"):
        _execute_embed_sync(
            _NeverResolve(), _EmbedOp(model="m", texts="nope"))


def test_embed_texts_gate_orders_before_resolution_async():
    import asyncio
    from llmkit.client_engine import _EmbedOp, _execute_embed_async
    with pytest.raises(LLMKitRequestError, match="list of strings"):
        asyncio.run(_execute_embed_async(
            _NeverResolve(), _EmbedOp(model="m", texts=None)))


def test_embed_images_gate_orders_before_resolution_sync():
    from llmkit.client_engine import (
        _EmbedImagesOp, _execute_embed_images_sync,
    )
    with pytest.raises(LLMKitRequestError, match="list of bytes"):
        _execute_embed_images_sync(
            _NeverResolve(), _EmbedImagesOp(model="m", images=None))


def test_embed_images_gate_orders_before_resolution_async():
    import asyncio
    from llmkit.client_engine import (
        _EmbedImagesOp, _execute_embed_images_async,
    )
    with pytest.raises(LLMKitRequestError, match="list of bytes"):
        asyncio.run(_execute_embed_images_async(
            _NeverResolve(), _EmbedImagesOp(model="m", images=None)))
