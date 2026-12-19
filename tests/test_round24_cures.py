"""Pins for the finder-24 wave (rc57): every contract the wave's
cures landed, exercised against the live code. Cheap,
self-contained; no optional-dependency faces.
"""

import httpx
import pytest

from llmkit import density
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, ToolUseBlock, validate_messages
from llmkit.providers.anthropic.convert import (
    _anthropic_response_to_chat,
    _build_chat_payload,
    _guard_output_tokens,
)
from llmkit.providers.anthropic.sse import _handle_error
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.request import CompletionRequest
from llmkit.schema_utils import (
    STRUCTURAL_KEYS,
    SchemaSupportProfile,
    _validate_pattern,
    inject_additional_properties_false,
    validate_schema_against_profile,
)
from llmkit.transport import ProviderTransport
from llmkit.types import TokenUsage, Tool, empty_usage

# -- types: the Tool.parameters string-key family --------------------------


def test_tool_parameters_non_string_keys_refuse():
    with pytest.raises(LLMKitRequestError, match="strings"):
        Tool(name="t", description="d", parameters={1: "x"})


def test_tool_parameters_string_keys_ride():
    Tool(name="t", description="d", parameters={"a": 1})


def test_tool_parameters_non_dict_refuses():
    with pytest.raises(LLMKitRequestError, match="dict"):
        Tool(name="t", description="d", parameters=[])


# -- types: TokenUsage.accumulated non-negative law ------------------------


def test_accumulated_negative_cost_refuses():
    with pytest.raises(LLMKitRequestError, match="non-negative"):
        TokenUsage().accumulated("m", {}, -1.0)


def test_accumulated_negative_counts_refuse():
    with pytest.raises(
        LLMKitRequestError, match="non-negative integers"
    ):
        TokenUsage().accumulated(
            "m", {"input_tokens": -5}, None
        )


def test_accumulated_positive_cost_rides():
    out = TokenUsage().accumulated("m", {"input_tokens": 2}, 0.5)
    assert out.cost_usd == 0.5


# -- llmkit.client.base: the shape gate rides the same integer law ----------------

from llmkit.client.base import _validate_usage_shape  # noqa: E402


def test_usage_shape_float_token_count_refuses():
    with pytest.raises(LLMKitRequestError, match="integer"):
        _validate_usage_shape("m", {"input_tokens": 10.5})


def test_usage_shape_bool_token_count_refuses():
    with pytest.raises(LLMKitRequestError):
        _validate_usage_shape("m", {"input_tokens": True})


def test_usage_shape_integers_ride():
    _validate_usage_shape("m", {"input_tokens": 3, "output_tokens": None})


# -- messages: the per-turn dup check rides set membership -----------------


def test_duplicate_tool_call_ids_still_refuse():
    b = ToolUseBlock(id="call_1", name="f", input={})
    with pytest.raises(LLMKitRequestError, match="duplicate"):
        validate_messages(
            [
                Message(
                    "assistant",
                    [b, ToolUseBlock(id="call_1", name="f", input={})],
                )
            ]
        )


# -- schema_utils: the backref masking parity ------------------------------


def test_validate_pattern_masked_backref_is_legal():
    # a backslash-escaped digit pair is a literal, not a backreference
    _validate_pattern("a\\\\2{2}", "$")


def test_validate_pattern_backref_still_fires():
    with pytest.raises(LLMKitRequestError, match="backreference"):
        _validate_pattern("(x)" + chr(92) + "1", "$")


def test_validate_pattern_lookaround_still_fires():
    with pytest.raises(LLMKitRequestError, match="lookahead"):
        _validate_pattern("(?=x)", "$")


# -- schema_utils: dependencies/dependentSchemas walk into the tables ------


def test_dependency_tables_carry_the_draft_keys():
    assert "dependencies" in STRUCTURAL_KEYS
    assert "dependentSchemas" in STRUCTURAL_KEYS


def test_injector_walks_into_schemavalued_dependencies():
    schema = {
        "type": "object",
        "dependencies": {
            "a": {"type": "object", "properties": {"b": {"type": "string"}}},
            "c": ["x"],  # array form carries no subschema: skipped
        },
        "dependentSchemas": {
            "d": {"type": "object", "properties": {"e": {"type": "string"}}}
        },
    }
    out = inject_additional_properties_false(schema)
    assert out["dependencies"]["a"]["additionalProperties"] is False
    assert out["dependentSchemas"]["d"]["additionalProperties"] is False


def test_validator_walks_into_schemavalued_dependencies():
    profile = SchemaSupportProfile(banned={"pattern": "refused"})
    with pytest.raises(LLMKitError):
        validate_schema_against_profile(
            {"dependencies": {"a": {"pattern": "(?=x)"}}}, profile
        )


# -- transport: the GET body rides the error-body collar -------------------


class _P:
    import logging

    _log = logging.getLogger("llmkit.test")
    provider_key = "t"
    timeout = 5.0


def test_get_binds_4xx_read_to_the_error_body_collar():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=400, content=b"x" * 2048)

    t = ProviderTransport(_P())  # type: ignore[arg-type]
    t._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://mock.local",
    )
    try:
        resp = t.get("http://mock.local/z")
        assert resp.status_code == 400
        assert len(resp.content) <= ProviderTransport.ERROR_BODY_MAX_BYTES
        big = b"y" * (ProviderTransport.ERROR_BODY_MAX_BYTES + 4096)

        def handler_big(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code=418, content=big)

        t._client = httpx.Client(
            transport=httpx.MockTransport(handler_big),
            base_url="http://mock.local",
        )
        resp = t.get("http://mock.local/z")
        assert len(resp.content) <= ProviderTransport.ERROR_BODY_MAX_BYTES
    finally:
        t._client = None
        t.close()


def test_lease_kind_annotated_literal():
    import typing

    hints = typing.get_type_hints(ProviderTransport.lease)
    assert set(typing.get_args(hints["kind"])) == {"sync", "async"}


# -- anthropic: the budget row gate rides typed -----------------------------


def test_budget_tokens_caller_bool_refuses_typed():
    from llmkit.model_info_parse import ModelInfo

    row = ModelInfo(
        id="claude-x",
        provider="anthropic",
        reasoning_model=True,
        reasoning_profile="claude-opus-4-5",
    )
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_chat_payload(
            "claude-x",
            [Message("user", "hi")],
            reasoning={"budget_tokens": True},
            model_info=row,
        )


def test_budget_tokens_caller_int_rides():
    from llmkit.model_info_parse import ModelInfo

    row = ModelInfo(
        id="claude-x",
        provider="anthropic",
        reasoning_model=True,
        reasoning_profile="claude-opus-4-5",
    )
    payload = _build_chat_payload(
        "claude-x",
        [Message("user", "hi")],
        reasoning={"budget_tokens": 4096},
        model_info=row,
    )
    assert payload["thinking"]["budget_tokens"] == 4096


# -- anthropic: the count guard ---------------------------------------------


def test_guard_output_tokens_faces():
    assert _guard_output_tokens(None, "anthropic") is None
    assert _guard_output_tokens(42, "anthropic") == 42
    assert _guard_output_tokens("42", "anthropic") == 42
    with pytest.raises(LLMKitMalformedResponseError):
        _guard_output_tokens(True, "anthropic")
    with pytest.raises(LLMKitMalformedResponseError):
        _guard_output_tokens("nope", "anthropic")
    with pytest.raises(LLMKitMalformedResponseError):
        _guard_output_tokens(1.5, "anthropic")


def test_sse_error_non_string_message_rides_the_raw_face():
    with pytest.raises(LLMKitProviderError, match="stream error"):
        _handle_error(
            {"error": {"type": "api_error", "message": 123}}, "anthropic"
        )


def test_sse_error_string_message_rides():
    with pytest.raises(LLMKitProviderError, match="boom"):
        _handle_error(
            {"error": {"type": "api_error", "message": "boom"}},
            "anthropic",
        )


# -- anthropic: exact_tokens refuses a bool count ---------------------------


def test_exact_tokens_bool_count_refuses():
    from llmkit.providers.anthropic.provider import AnthropicProvider

    p = AnthropicProvider(api_key="test-key")
    t = ProviderTransport(_P())  # type: ignore[arg-type]
    t.post = lambda *a, **k: httpx.Response(
        200, json={"input_tokens": True}
    )
    p._transport = t  # type: ignore[assignment]
    with pytest.raises(LLMKitProviderError, match="non-negative integer"):
        p.exact_tokens("hi", "claude-x")


# -- gemini: the malformed-envelope faces -----------------------------------


def test_gemini_non_list_candidates_refuse():
    from llmkit.providers.gemini.parse import _parse_response

    with pytest.raises(LLMKitProviderError, match="not a list"):
        _parse_response(
            "gemini", "gemini-x", {"candidates": {"0": {}}}
        )


def test_gemini_non_dict_part_refuses():
    from llmkit.providers.gemini.parse import _parse_response

    with pytest.raises(LLMKitProviderError, match="not an object"):
        _parse_response(
            "gemini",
            "gemini-x",
            {"candidates": [{"content": {"parts": ["nope"]}}]},
        )


def test_gemini_sse_non_list_candidates_refuse():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event

    with pytest.raises(LLMKitProviderError, match="not a list"):
        _handle_gemini_sse_event(
            {"candidates": {"0": {}}}, provider_key="gemini"
        )


def test_gemini_sse_non_dict_part_refuses():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event

    with pytest.raises(LLMKitProviderError, match="not an object"):
        _handle_gemini_sse_event(
            {"candidates": [{"content": {"parts": [None]}}]},
            provider_key="gemini",
        )


# -- mock: the str-callable rides the canonical usage shape ------------------


def test_mock_str_callable_usage_is_canonical():
    mock = MockLLMProvider(responses={"complete": lambda **kw: "hi"})
    req = CompletionRequest(
        model="mock-model", messages=[Message("user", "hi")]
    )
    resp = mock.complete(req)
    assert set(resp.usage.keys()) == set(empty_usage().keys())


# -- density: the dict-form read side + the public reload face ---------------


def test_row_match_reads_the_dict_form():
    assert density._row_match({"m": {"scale": 2.0}}, "m") == ("m", 2.0)
    assert density._row_match({"m": 2.0}, "m") == ("m", 2.0)


def test_record_actual_model_less_pair_skips():
    assert density.record_actual(None, 10, 12) is False


def test_reload_families_in_all():
    assert "reload_families" in density.__all__


# -- model_info: the warn reset rides before the cache commit ----------------


def test_load_warned_resets_before_cache_commit():
    import inspect

    from llmkit.model_info import ModelInfoLookup

    src = inspect.getsource(ModelInfoLookup._ensure_loaded)
    assert src.index("self._load_warned = None") < src.index(
        "self._loaded = loaded"
    )


# -- provider: the contract docstring names the optional family --------------


def test_provider_contract_docstring_names_the_optional_family():
    from llmkit.provider import LLMProvider

    doc = LLMProvider.__doc__
    assert "Optional capabilities" in doc
    assert "Two capabilities" not in doc


# -- onnx: the dtype contract validates at session build ---------------------


class _FakeInput:
    def __init__(self, name, type, shape):
        self.name = name
        self.type = type
        self.shape = shape


class _FakeSess:
    def __init__(self, dtype="tensor(float)"):
        self._dtype = dtype

    def get_inputs(self):
        return [_FakeInput("x", self._dtype, [None, 4])]

    def get_outputs(self):
        return [_FakeInput("y", "tensor(float)", [None, 4])]


def _onnx_prov():
    from llmkit.providers.onnx.provider import OnnxProvider

    return OnnxProvider.__new__(OnnxProvider)


def test_dtype_contract_mismatch_refuses():
    io = {
        "input": {"tensor": {"name": "x", "dtype": "int64", "shape": []}},
        "output": {"select": 0},
    }
    with pytest.raises(LLMKitConfigurationError, match="dtype"):
        _onnx_prov()._validate_tensor_contract(
            "m", _FakeSess(), io
        )


def test_dtype_contract_match_rides():
    io = {
        "input": {"tensor": {"name": "x", "dtype": "float32", "shape": []}},
        "output": {"select": 0},
    }
    _onnx_prov()._validate_tensor_contract("m", _FakeSess(), io)


# -- anthropic: the chat-parse usage guard rides ----------------------------


def test_chat_parse_bool_output_tokens_refuse():
    with pytest.raises(LLMKitMalformedResponseError, match="bool"):
        _anthropic_response_to_chat(
            "anthropic",
            "m",
            {"content": [], "usage": {"output_tokens": True}},
        )


# -- anthropic: the payload budget gate rides a caller budget ---------------


def test_payload_budget_row_bool_refuses_with_caller_budget():
    from llmkit.model_info_parse import ModelInfo

    row = ModelInfo(
        id="claude-x",
        provider="anthropic",
        reasoning_model=True,
        reasoning_profile="claude-opus-4-5",
        raw={"thinking": {"type": "enabled", "budget_tokens": 1024}},
    )
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_chat_payload(
            "claude-x",
            [Message("user", "hi")],
            reasoning={"budget_tokens": True},
            model_info=row,
        )
