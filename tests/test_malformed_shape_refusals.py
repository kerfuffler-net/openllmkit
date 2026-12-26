"""Regression pins: malformed wire/config shapes refuse with the typed
llmkit error hierarchy, never a bare AttributeError/TypeError/KeyError/
RecursionError; non-boolean stream termination flags refuse; the async
stream's explicit-cap override refuses eagerly at the call (the sync
twin's contract) while the row-derived face stays lazy (its fetch is
I/O); slash handlers materialize lazy listings inside their own error catch."""

from __future__ import annotations

import json

import pytest

from llmkit.client.base import _load_consumer_data
from llmkit.client_config import ClientConfig
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitRequestTooLargeError,
)
from llmkit.messages import (
    Message,
    Role,
    ToolResultBlock,
    ToolUseBlock,
    validate_messages,
)
from llmkit.model_info import ModelInfo
from llmkit.models import translate_anthropic_entry, translate_ollama_entry
from llmkit.cli_helpers.model_parsing import parse_provider_model_with_reason
from llmkit.cli_slash._models import _cmd_caps
from llmkit.cli_state import ReplState
from llmkit.provider import LLMProvider
from llmkit.providers.onnx.embed_io import _require_param, resolve_out_index
from llmkit.providers.ollama import convert as ollama_convert
from llmkit.providers.ollama import payload as ollama_payload
from llmkit.providers.ollama.provider import OllamaProvider
from llmkit.types import canonicalize_format_schema


def _config(**kw):
    return ClientConfig(**kw)


def _state(model: str, client) -> ReplState:
    return ReplState(
        history=[], image_queue=[], model=model, show_usage=False,
        show_timing=False, temperature=None, max_tokens=None,
        stream=False, client=client,
    )


# -- translate_anthropic_entry: malformed capability shapes read absent --


def test_anthropic_malformed_capability_rows_read_absent():
    info = translate_anthropic_entry({
        "id": "claude-m",
        "capabilities": {"pdf_input": "malformed",
                         "thinking": {"supported": True}},
    })
    # The live reads ride the api_caps field (compose() merges it per
    # spec 050); a malformed non-dict row reads absent, a well-formed
    # row reads its value, and nothing crashes.
    assert info.api_caps == {"thinking": True}
    assert info.capabilities.get("pdf") is False  # default fill


def test_anthropic_non_dict_capabilities_container_read_absent():
    info = translate_anthropic_entry(
        {"id": "claude-m", "capabilities": "garbage"})
    assert info.capabilities.get("pdf") is False


# -- format_schema serialization: deep nesting types like bad types --


def test_serialize_schema_for_cap_types_deep_nesting():
    deep: dict = {}
    cur = deep
    for _ in range(60000):
        cur["n"] = {}
        cur = cur["n"]
    with pytest.raises(LLMKitRequestError, match="nested payload exceeds"):
        canonicalize_format_schema(deep)


def test_serialize_schema_for_cap_still_types_type_error():
    bad: dict = {}
    cur = bad
    cur["when"] = object()  # non-JSON-serializable leaf
    with pytest.raises(LLMKitRequestError, match="JSON-serializable"):
        canonicalize_format_schema(bad)


def test_serialize_schema_cap_rejects_oversize():
    giant = {"chunks": ["x" * 4096] * 600}
    with pytest.raises(LLMKitRequestTooLargeError, match="hard cap"):
        canonicalize_format_schema(giant)


# -- onnx io params: bool is excluded from every want, not just int --


def test_onnx_io_param_bool_refused_for_tuple_want():
    with pytest.raises(LLMKitConfigurationError):
        _require_param({"resize": True}, "resize", (int, float), "t")


# -- provider error bodies: integer codes stringify into the face --


def test_error_body_integer_code_stringified():
    code, msg = LLMProvider._code_and_message_from_body(
        None, {"error": {"code": 401, "message": "boom"}}, 429)
    assert code == "401"
    assert msg == "boom"


def test_error_body_or_rung_rescues_int_type_pair():
    # The or-rung's type arm: a code-less error body reads the type
    # face as the structured code.
    code, msg = LLMProvider._code_and_message_from_body(
        None, {"error": {"type": 401, "message": "boom"}}, 429)
    assert code == "401"
    assert msg == "boom"


def test_error_body_string_code_unchanged():
    code, _ = LLMProvider._code_and_message_from_body(
        None, {"error": {"code": "insufficient_quota", "message": "m"}}, 200)
    assert code == "insufficient_quota"


def test_error_body_boolean_code_stays_unstructured():
    code, _ = LLMProvider._code_and_message_from_body(
        None, {"error": {"code": True, "message": "m"}}, 200)
    assert code is None


# -- message validation: ToolUseBlock.name non-empty --


def test_message_validation_refuses_empty_tool_use_name():
    bad = ToolUseBlock(id="c2", name="", input={})
    msgs = [Message(role=Role.ASSISTANT, content=[bad])]
    with pytest.raises(LLMKitRequestError, match="ToolUseBlock.name must be"):
        validate_messages(msgs)


def test_message_validation_named_tool_use_passes():
    good = ToolUseBlock(id="c1", name="get_weather", input={"x": 1})
    tr = ToolResultBlock(tool_call_id="c1", content="r", is_error=False)
    msgs = [
        Message(role=Role.ASSISTANT, content=[good]),
        Message(role=Role.TOOL, content=[tr]),
    ]
    validate_messages(msgs)


# -- ollama stream: non-boolean done flag refuses --


def test_ollama_stream_non_boolean_done_refused():
    line = json.dumps({"done": "false", "message": {"content": "x"}})
    with pytest.raises(LLMKitProviderError, match="non-boolean 'done'"):
        ollama_payload._parse_stream_line("ollama", line)


def test_ollama_stream_boolean_done_still_terminates():
    line = json.dumps({"done": True, "done_reason": "stop", "message": {}})
    result = ollama_payload._parse_stream_line("ollama", line)
    assert result[4] is True
    assert result[1] == "stop"


# -- ollama /api/tags guard: non-dict body types --


def test_ollama_tags_guard_refuses_non_dict_body():
    prov = OllamaProvider()
    with pytest.raises(LLMKitProviderError, match="non-object body"):
        prov._tags_models_field([1, 2])
    with pytest.raises(LLMKitProviderError, match="non-object body"):
        prov._tags_models_field("garbage")


def test_ollama_tags_guard_keeps_known_faces():
    prov = OllamaProvider()
    assert prov._tags_models_field({}) == []
    with pytest.raises(LLMKitProviderError, match="'models' field"):
        prov._tags_models_field({"models": None})


# -- ollama converter: unmatched tool_call_id types like gemini --


def test_ollama_tool_result_unmatched_id_typed():
    msgs = [Message(
        role=Role.TOOL,
        content=[ToolResultBlock(
            tool_call_id="missing-id", content="r", is_error=False)],
    )]
    with pytest.raises(LLMKitRequestError, match="does not match any"):
        ollama_convert._messages_to_ollama(msgs)


# -- model-string parsing: the reason face surfaces the refusal --


def test_parse_provider_model_with_reason_success():
    pair, reason = parse_provider_model_with_reason("ollama/llava")
    assert pair == ("ollama", "llava")
    assert reason == ""


def test_parse_provider_model_with_reason_carries_refusal():
    pair, reason = parse_provider_model_with_reason("gpt-4")
    assert pair == ("", "")
    assert "no provider prefix" in reason


# -- /caps: the reason rides the error line; iteration stays in the try --


def test_caps_surfaces_parse_reason():
    class _Fake:
        pass

    res = _cmd_caps(_state("gpt-4", _Fake()), "")
    assert res.messages
    assert res.messages[0].startswith(
        "Error: cannot infer model from 'gpt-4' (Model 'gpt-4' has no "
        "provider prefix")


def test_caps_lazy_listing_error_stays_in_handler():
    class _LazyErr:
        def list_models_full(self, provider=None):
            def gen():
                raise LLMKitProviderError("openai", 401, "boom")
                yield
            return gen()

    res = _cmd_caps(_state("openai/m1", _LazyErr()), "")
    assert res.messages
    assert "LLMKitProviderError" in res.messages[0]
    assert "boom" in res.messages[0]


# -- consumer model-data: path-shape failures refuse typed --


def test_consumer_data_path_type_refuses_typed():
    cfg = _config(model_data_files={"p": [5]})
    with pytest.raises(LLMKitConfigurationError,
                       match="paths must be str or Path"):
        _load_consumer_data(cfg, None)


def test_consumer_data_dir_type_refuses_typed():
    cfg = _config(model_data_files={"p": ["x.json"]}, model_data_dir=5)
    with pytest.raises(LLMKitConfigurationError,
                       match="model_data_dir must be str or Path"):
        _load_consumer_data(cfg, None)


def test_confine_model_data_non_bool_refuses_typed():
    with pytest.raises(LLMKitConfigurationError,
                       match="confine_model_data must be a bool"):
        _config(confine_model_data="yes").validate()


# -- ModelInfo capabilities unchanged by the reader-side hardening --


def test_model_info_capabilities_default_fill_reads_false():
    # The constructor default-fills absent capability rows; provided
    # rows keep their own face (coercion lives at the compose layer).
    info = ModelInfo(provider="p", id="m")
    assert info.capabilities.get("pdf") is False
    assert info.capabilities.get("code_execution") is False


def test_ollama_entry_truthy_non_dict_nested_rows_read_absent():
    # The ollama twin of the anthropic capabilities guard: a truthy
    # non-dict model_info/details row reads absent instead of
    # crashing on .get() (the anthropic container face, mirrored).
    info = translate_ollama_entry(
        {"model": "m", "model_info": ["bad"], "details": "x"})
    assert info.id == "m"
    assert info.family == ""
    assert info.context_window is None


def test_resolve_out_index_bool_refused_and_names_still_resolve():
    from llmkit.errors import LLMKitConfigurationError

    class _Out:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Sess:
        def get_outputs(self) -> list[_Out]:
            return [_Out("logits"), _Out("pooled")]

    # A JSON `true` must not act as output 1 (True == 1): it falls
    # to name resolution, which refuses typed (an unknown name is a
    # configuration mistake, never a bare ValueError).
    with pytest.raises(LLMKitConfigurationError):
        resolve_out_index(_Sess(), True)
    assert resolve_out_index(_Sess(), 1) == 1
    assert resolve_out_index(_Sess(), "pooled") == 1


# -- async stream message-cap faces: eager override at the call, lazy row face --


def test_async_stream_cap_override_refuses_at_the_call(monkeypatch):
    """The async stream's explicit max_message_bytes override refuses
    AT THE CALL -- the sync twin's pre-stream error contract. The
    check needs only the client config (no I/O), so it has no reason
    to wait for first iteration."""
    from unittest.mock import Mock

    import llmkit.client_engine as engine
    from llmkit.client_engine import (
        _CompleteOp,
        _execute_complete_stream_async,
    )

    provider = Mock()
    provider.provider_key = "mock"
    client = Mock()
    client._max_message_bytes = 10
    client._resolve.return_value = (provider, "m")
    monkeypatch.setattr(engine, "_refuse_unsupported_options",
                        lambda *a, **k: None)
    op = _CompleteOp(
        model="m",
        messages=[Message(role=Role.USER, content="x" * 50)],
    )
    with pytest.raises(LLMKitRequestTooLargeError):
        _execute_complete_stream_async(client, op)


def test_async_stream_row_face_stays_lazy(monkeypatch):
    """With no override, an oversize message does NOT refuse at the
    call: the row-derived cap resolves on first iteration (its fetch
    is I/O the async call must not absorb)."""
    import asyncio
    from unittest.mock import Mock

    import llmkit.client_engine as engine
    from llmkit.client_engine import (
        _CompleteOp,
        _execute_complete_stream_async,
    )

    async def _run():
        provider = Mock()
        provider.provider_key = "mock"
        row = Mock()
        row.context_window = 1  # cap = 4 bytes: everything oversize
        client = Mock()
        client._max_message_bytes = None
        client._resolve.return_value = (provider, "m")
        client._row_for_request.return_value = row
        client._resolve_retry.return_value = (0, None, 0.0, "mock/m")
        monkeypatch.setattr(engine, "_refuse_unsupported_options",
                            lambda *a, **k: None)
        op = _CompleteOp(
            model="m",
            messages=[Message(role=Role.USER, content="x" * 50)],
        )
        gen = _execute_complete_stream_async(client, op)
        # The call itself stays clean: no override, no eager raise.
        assert gen is not None
        # The refusal rides the first iteration (the row face).
        with pytest.raises(LLMKitRequestTooLargeError):
            await gen.__anext__()

    asyncio.run(_run())
