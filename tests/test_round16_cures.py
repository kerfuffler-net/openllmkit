"""Round-16 cures: the r18 stream's typed-boundary-completion wave.

The five high faces (per-call retry overrides, the pricing shape gate,
the configure_logging docstring truth beside its typed raise, the
provider_configs type-string guard, the split_model str guard) plus the
two-stream-converged guard family
(Tool/ToolChoice/ResponseSchema name types, the engine's options door,
estimate_request's tool loop and format_schema face, the retry
knobs' finite rung, the provider_configs build-door re-type). Every pin
rides a premise verified against source before this pin was written.
"""

from __future__ import annotations

import logging

import llmkit
import pytest

from llmkit import (
    ClientConfig,
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRequestError,
    Message,
    ResponseSchema,
    Role,
    Tool,
    ToolChoice,
)
from llmkit.client.base import split_model
from llmkit.client_engine import _check_audio_cap, _output_cap_kw
from llmkit.diagnostics import configure_logging
from llmkit.density import estimate_request
from llmkit.messages import ToolResultBlock, ToolUseBlock, validate_messages
from llmkit.models import translate_ollama_entry
from llmkit.option_types import validate_option_types
from llmkit.providers.gemini.convert import _tool_choice_to_gemini
from llmkit.providers.ollama.payload import _build_chat_payload, _parse_embed_basic
from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.providers.openai.convert import _build_payload


class _ProviderStub:
    provider_key = "mock"


def test_per_call_retry_overrides_validate_like_the_config_knobs():
    client = llmkit.LLMClient(
        config=llmkit.ClientConfig(
            default_provider="mock", default_model="mock/test"
        )
    )
    with pytest.raises(LLMKitRequestError, match="retries"):
        client._resolve_retry(True, None, None, _ProviderStub(), "m")
    with pytest.raises(LLMKitRequestError, match=">= 0"):
        client._resolve_retry(-1, None, None, _ProviderStub(), "m")
    with pytest.raises(LLMKitRequestError, match="whole number"):
        client._resolve_retry(2.5, None, None, _ProviderStub(), "m")
    with pytest.raises(LLMKitRequestError, match="retry_budget"):
        client._resolve_retry(None, "5", None, _ProviderStub(), "m")
    with pytest.raises(LLMKitRequestError, match="retry_backoff"):
        client._resolve_retry(None, None, -0.5, _ProviderStub(), "m")
    # Non-finite floats survive the type and negative rungs (NaN
    # compares False to everything): the finite rung is the loop's
    # own law.
    with pytest.raises(LLMKitRequestError, match="finite"):
        client._resolve_retry(None, float("nan"), None, _ProviderStub(), "m")
    with pytest.raises(LLMKitRequestError, match="finite"):
        client._resolve_retry(None, None, float("inf"), _ProviderStub(), "m")
    # A legal override rides: the knobs typed, finite, non-negative,
    # whole retries.
    assert client._resolve_retry(3, 5.0, 0.25, _ProviderStub(), "m") == (
        3, 5.0, 0.25, "mock/m"
    )
    # A beyond-float-range int rides: integers cannot be non-finite
    # (the finite rung is the float face's own law -- no OverflowError
    # escape).
    assert client._resolve_retry(10**400, None, None, _ProviderStub(), "m")[0] == 10**400
    # The None face rides the raw door: a None override falls back to
    # the client's own defaults verbatim (their construction law --
    # including the unlimited-budget inf face -- holds untouched).
    knobs = client._resolve_retry(None, None, None, _ProviderStub(), "m")
    assert knobs == (
        client.default_retries,
        client.default_retry_budget,
        client.default_retry_backoff,
        "mock/m",
    )


def test_config_validate_types_the_pricing_shape():
    with pytest.raises(LLMKitConfigurationError, match="pricing"):
        ClientConfig(pricing="nope").validate()
    # A dict pricing (tuple-valued per the contract) validates clean.
    ClientConfig(pricing={"mock": (1.0, 2.0)}).validate()


def test_config_validate_refuses_non_string_provider_type_at_the_gate():
    with pytest.raises(LLMKitConfigurationError, match="type"):
        ClientConfig(provider_configs={"p": {"type": ["x"]}}).validate()
    with pytest.raises(LLMKitConfigurationError, match="type"):
        ClientConfig(provider_configs={"p": {"type": True}}).validate()
    # The string face stays legal at construction.
    ClientConfig(provider_configs={"p": {"type": "ollama"}}).validate()


def test_split_model_refuses_non_string_model_before_the_slash_walk():
    for bad in (None, 7, ["mock/m"]):
        with pytest.raises(LLMKitRequestError, match="string"):
            split_model(bad)
    assert split_model("mock/m") == ("mock", "m")


def test_output_cap_options_door_refuses_non_dict_at_the_one_home():
    class _DoorClient:
        _log = logging.getLogger("test.options.door")

    with pytest.raises(LLMKitRequestError, match="options"):
        _output_cap_kw(
            _DoorClient(), _ProviderStub(), "m", options="not-a-dict", row=None
        )
    with pytest.raises(LLMKitRequestError, match="options"):
        _output_cap_kw(
            _DoorClient(), _ProviderStub(), "m", options=["opt"], row=None
        )
    # The None face rides (no row → the bundled ladder path); the
    # dict face rides beside it (the one legal options shape).
    _output_cap_kw(_DoorClient(), _ProviderStub(), "m", options=None, row=None)
    _output_cap_kw(_DoorClient(), _ProviderStub(), "m", options={"k": 1}, row=None)


def test_estimate_request_refuses_wrong_shaped_tools():
    msgs = [Message(Role.USER, "hi")]
    with pytest.raises(LLMKitRequestError, match="Tool or"):
        estimate_request(msgs, tools=[42])
    with pytest.raises(LLMKitRequestError, match="Tool or"):
        estimate_request(msgs, tools=[object()])
    # The dict face and the Tool face both estimate clean.
    estimate_request(msgs, tools=[{"name": "t", "description": "d", "parameters": {}}])
    estimate_request(msgs, tools=[Tool(name="t", description="d")])


def test_estimate_request_format_schema_refuses_wrong_body_shape():
    msgs = [Message(Role.USER, "hi")]
    # A wrapper without a dict body and a wrong-typed raw value both
    # refuse typed at the face the serializer would have eaten (or
    # serialized to a silently wrong estimate).
    with pytest.raises(LLMKitRequestError, match="ResponseSchema or a dict"):
        estimate_request(msgs, format_schema=object())
    with pytest.raises(LLMKitRequestError, match="ResponseSchema or a dict"):
        estimate_request(msgs, format_schema="schema.json")
    # The dict face and the ResponseSchema face both estimate clean.
    estimate_request(msgs, format_schema={"type": "object"})
    estimate_request(msgs, format_schema=ResponseSchema(
        name="extract", schema={"type": "object"}
    ))


def test_tool_constructor_types_name_and_description():
    with pytest.raises(LLMKitRequestError, match="name"):
        Tool(name=123, description="d")
    with pytest.raises(LLMKitRequestError, match="name"):
        Tool(name=True, description="d")
    with pytest.raises(LLMKitRequestError, match="description"):
        Tool(name="t", description=123)
    with pytest.raises(LLMKitRequestError, match="description"):
        Tool(name="t", description=["x"])
    assert Tool(name="t", description="d").name == "t"


def test_toolchoice_refuses_non_string_names_and_non_bool_flag():
    with pytest.raises(LLMKitRequestError, match="string tool name"):
        ToolChoice.tool(123)
    with pytest.raises(LLMKitRequestError, match="string tool name"):
        ToolChoice.tool(True)
    with pytest.raises(LLMKitRequestError, match="string tool name"):
        ToolChoice(mode="tool", name=["x"])
    with pytest.raises(LLMKitRequestError, match="bool"):
        ToolChoice(mode="auto", disable_parallel_tool_use="yes")
    # The string-name and bool faces stay legal.
    assert ToolChoice.tool("pick").name == "pick"
    assert ToolChoice(mode="auto", disable_parallel_tool_use=False)


def test_response_schema_refuses_non_string_name():
    with pytest.raises(LLMKitRequestError, match="name is required"):
        ResponseSchema(name=123, schema={})
    assert ResponseSchema(name="x", schema={}).strict is False


def test_configure_logging_docstring_reads_the_typed_contract():
    # The docstring's raise-face names the type the code has always raised
    # (per-call caller input), never the stdlib ValueError it used to claim.
    doc = configure_logging.__doc__ or ""
    assert "ValueError" not in doc
    assert "LLMKitRequestError" in doc
    with pytest.raises(LLMKitRequestError, match="log level"):
        configure_logging("noisy")


def test_provider_config_type_mutation_refuses_at_the_build_door():
    cfg = llmkit.ClientConfig(
        default_provider="mock",
        default_model="mock/test",
        provider_configs={"p": {"type": "mock"}},
    )
    client = llmkit.LLMClient(config=cfg)
    # The client's private configs are its own dicts (copied at
    # construction, isolated from the caller's object) -- the build-door
    # law reads the client's face: a mid-stream re-type of a provider
    # dict refuses at use with the same typed face.
    client._provider_configs["p"]["type"] = ["x"]
    with pytest.raises(LLMKitConfigurationError, match="string"):
        client.get_provider("p")


def test_openai_output_cap_and_seed_refuse_non_int():
    # Booleans ride int as 0/1: the first-class output_cap and seed
    # params refuse typed at the shared payload builder.
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_payload("x", [], stream=False, output_cap=True)
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_payload("x", [], stream=False, output_cap=100.5)
    payload = _build_payload("x", [], stream=False, output_cap=100)
    assert payload["max_tokens"] == 100
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_payload("x", [], stream=False, seed=True)
    with pytest.raises(LLMKitRequestError, match="must be an int"):
        _build_payload("x", [], stream=False, seed="41")
    payload = _build_payload("x", [], stream=False, seed=41)
    assert payload["seed"] == 41


def test_gemini_tool_choice_refuses_non_translatable_typed():
    with pytest.raises(LLMKitRequestError, match="ToolChoice, str, or dict"):
        _tool_choice_to_gemini(42)
    assert _tool_choice_to_gemini("auto")


def test_ollama_tool_choice_refuses_non_translatable_typed():
    with pytest.raises(LLMKitRequestError, match="ToolChoice, str, or dict"):
        _build_chat_payload("m", [], stream=False, tool_choice=42)
    payload = _build_chat_payload("m", [], stream=False, tool_choice="auto")
    assert payload["tool_choice"] == "auto"


def test_option_types_dict_rung_precedes_timeout_membership():
    for bad in ("nope", 5):
        with pytest.raises(LLMKitRequestError, match="must be a dict"):
            validate_option_types("openai", bad)
    with pytest.raises(LLMKitRequestError, match="timeout"):
        validate_option_types("openai", {"timeout": 5})


def test_configure_logging_refuses_non_string_level():
    with pytest.raises(LLMKitRequestError, match="Invalid log level"):
        configure_logging(42)
    with pytest.raises(LLMKitRequestError, match="Invalid log level"):
        configure_logging(None)
    configure_logging("info")


def test_tool_use_block_input_must_be_json_serializable():
    block = ToolUseBlock(id="c1", name="t", input={"x": object()})
    with pytest.raises(LLMKitRequestError, match="JSON-serializable"):
        validate_messages([Message(Role.ASSISTANT, [block])])
    ok = validate_messages(
        [Message(
            Role.ASSISTANT,
            [ToolUseBlock(id="c1", name="t", input={"x": {"deep": [1, 2]}})],
        ), Message(
            Role.TOOL,
            [ToolResultBlock(tool_call_id="c1", content="ok")],
        )]
    )
    assert ok is None


def test_audio_cap_refuses_non_bytes_items():
    class _AudioClient:
        _max_audio_bytes = 1024

    with pytest.raises(LLMKitRequestError, match="must be bytes"):
        _check_audio_cap(_AudioClient(), 42)
    with pytest.raises(LLMKitRequestError, match="must be bytes"):
        _check_audio_cap(_AudioClient(), bytearray(b"ok"))
    with pytest.raises(LLMKitRequestError, match=r"audio\[1\] must be bytes"):
        _check_audio_cap(_AudioClient(), [b"ok", 42])
    _check_audio_cap(_AudioClient(), b"ok")


def test_onnx_empty_env_var_is_the_no_model_dir_face(monkeypatch):
    monkeypatch.delenv("LLMKIT_ONNX_MODEL_DIR", raising=False)
    with pytest.raises(LLMKitConfigurationError, match="set LLMKIT_ONNX_MODEL_DIR"):
        OnnxProvider()
    monkeypatch.setenv("LLMKIT_ONNX_MODEL_DIR", "")
    with pytest.raises(LLMKitConfigurationError, match="set LLMKIT_ONNX_MODEL_DIR"):
        OnnxProvider()


def test_ollama_embed_vectors_must_be_list_of_vectors():
    with pytest.raises(LLMKitProviderError, match="list of vectors"):
        _parse_embed_basic("ollama", "m", {"embeddings": "nope"})
    with pytest.raises(LLMKitProviderError, match="list of vectors"):
        _parse_embed_basic("ollama", "m", {"embeddings": [42]})
    parsed = _parse_embed_basic("ollama", "m", {"embeddings": [[1.0, 2.0]]})
    assert parsed == [[1.0, 2.0]]
    parsed = _parse_embed_basic("ollama", "m", {"embedding": [1, 2]})
    assert parsed == [[1.0, 2.0]]


def test_ollama_context_window_bool_excluded():
    row = translate_ollama_entry(
        {"model": "m", "model_info": {"general.architecture": "llama", "llama.context_length": True}}
    )
    assert row.context_window is None
    row = translate_ollama_entry(
        {"model": "m", "model_info": {"general.architecture": "llama", "llama.context_length": 8192}}
    )
    assert row.context_window == 8192
