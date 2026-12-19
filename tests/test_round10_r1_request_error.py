"""R1 -- the request-error class.

The class: LLMKitRequestError, sibling of LLMKitConfigurationError
under LLMKitError. Semantics: the INPUT for THIS call is bad -- fix
the input, do not retry. Construction/install/config failures keep
LLMKitConfigurationError. LLMKitRequestTooLargeError reparents under
it (too-big input is a request error; no catch site breaks -- nobody
catches the new parent yet).

Migration surface (per-call validation only):
messages boundary, option types, reasoning level validation,
stream preflight (L2), ToolChoice/ResponseSchema,
canonicalize_format_schema + the serializer wrap, the format-schema
walker (census-driven: same validation family), ONNX per-call
validation, parse_model. The
retry classifier refuses the class; the CLI maps it to exit 2.
"""

from __future__ import annotations

import pytest

from llmkit import LLMKitRequestError
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitRequestTooLargeError,
    LLMKitProviderError,
)


# --- the class shape -------------------------------------------------------

def test_the_class_exists_and_is_a_root_export():
    import llmkit
    from llmkit import errors

    assert errors.LLMKitRequestError is llmkit.LLMKitRequestError
    assert "LLMKitRequestError" in llmkit.__all__
    assert issubclass(LLMKitRequestError, LLMKitError)
    # A sibling, not a child: no provider is involved, and it is NOT
    # a configuration failure.
    assert not issubclass(LLMKitRequestError, LLMKitProviderError)
    assert not issubclass(LLMKitRequestError, LLMKitConfigurationError)


def test_request_too_large_reparents():
    # Too-big input is a request error; nothing caught the old class
    # as a distinct branch, so the re-parent breaks no catch site.
    assert issubclass(LLMKitRequestTooLargeError, LLMKitRequestError)


def test_errors_docstring_documents_the_split():
    from llmkit import errors

    doc = errors.__doc__ or ""
    assert "LLMKitRequestError" in doc


# --- messages boundary -----------------------------------------------------

def test_message_validation_is_a_request_error():
    from llmkit.messages import Message, Role, TextBlock, validate_messages

    with pytest.raises(LLMKitRequestError):
        validate_messages([Message("bogus-role", "hi")])
    with pytest.raises(LLMKitRequestError):
        validate_messages([Message(Role.USER, [TextBlock(text=123)])])
    with pytest.raises(LLMKitRequestError):
        validate_messages([])
    with pytest.raises(LLMKitRequestError):
        validate_messages("not a list")


# --- option types ----------------------------------------------------------

def test_option_types_are_a_request_error():
    from llmkit.option_types import validate_option_types

    with pytest.raises(LLMKitRequestError):
        validate_option_types("openai", {"temperature": "1"})
    with pytest.raises(LLMKitRequestError):
        validate_option_types("openai", {"temperature": True})
    with pytest.raises(LLMKitRequestError):
        validate_option_types("openai", {"top_k": 1.5})


# --- reasoning level validation --------------------------------------

def test_reasoning_level_validation_is_a_request_error():
    from llmkit.reasoning import resolve_reasoning

    for bad in (True, 7, "bogus", {"bogus": 1}):
        with pytest.raises(LLMKitRequestError):
            resolve_reasoning("openai", "gpt-5", bad)


def test_reasoning_budget_validation_is_a_request_error():
    from llmkit.reasoning import resolve_reasoning

    with pytest.raises(LLMKitRequestError):
        resolve_reasoning("anthropic", "claude-haiku-4-5-20251001",
                          {"budget_tokens": "not-an-int"})
    with pytest.raises(LLMKitRequestError):
        resolve_reasoning("anthropic", "claude-haiku-4-5-20251001",
                          {"budget_tokens": 0})





# --- stream preflight (L2) --------------------------------------------------

def test_stream_preflight_is_a_request_error():
    from llmkit.stream_template import _preflight

    with pytest.raises(LLMKitRequestError, match="at least one message"):
        _preflight("complete_stream", [])


# --- types.py: ToolChoice / ResponseSchema / canonicalize -------------------

def test_tool_choice_validation_is_a_request_error():
    from llmkit.types import ToolChoice

    with pytest.raises(LLMKitRequestError):
        ToolChoice(mode="requried")
    with pytest.raises(LLMKitRequestError):
        ToolChoice(mode=ToolChoice.TOOL)


def test_response_schema_validation_is_a_request_error():
    from llmkit.types import ResponseSchema

    with pytest.raises(LLMKitRequestError):
        ResponseSchema(name="", schema={})
    with pytest.raises(LLMKitRequestError):
        ResponseSchema(name="n", schema="not a dict")


def test_canonicalize_is_a_request_error():
    from llmkit.types import canonicalize_format_schema

    with pytest.raises(LLMKitRequestError):
        canonicalize_format_schema(7)
    with pytest.raises(LLMKitRequestError):
        canonicalize_format_schema({"type": object()})


def test_the_size_cap_stays_request_too_large():
    from llmkit.types import canonicalize_format_schema

    with pytest.raises(LLMKitRequestTooLargeError):
        canonicalize_format_schema({"pad": "x" * (1024 * 1024 + 64)})


# --- the format-schema walker -----------------------------------------------

def test_schema_walker_is_a_request_error():
    from llmkit.schema_utils import validate_anthropic_format_schema

    with pytest.raises(LLMKitRequestError):
        validate_anthropic_format_schema(
            {"type": "object", "properties": {"x": {"maximum": 5}}}
        )


def test_schema_depth_cap_is_a_request_error():
    # The documented depth-bound home is the injector (schema_utils:
    # "Recursion is depth-bounded (_MAX_SCHEMA_DEPTH); a deeper-or-cyclic
    # schema raises ... instead of RecursionError"). 130 levels > 100 cap.
    from llmkit.schema_utils import inject_additional_properties_false

    node: dict = {}
    deep = node
    for _ in range(130):
        deep["properties"] = {"a": {}}
        deep = deep["properties"]["a"]
    with pytest.raises(LLMKitRequestError):
        inject_additional_properties_false(node)


# --- parse_model ---------------------------------------------------------------

def test_parse_model_bad_string_is_a_request_error():
    from llmkit import parse_model

    with pytest.raises(LLMKitRequestError):
        parse_model("no-slash-here")
    # The CLI-compatible silent fallback still works (the catch
    # followed the class).
    from llmkit.cli_helpers.model_parsing import parse_provider_model

    assert parse_provider_model("no-slash-here") == ("", "")


# --- ONNX per-call validation ------------------------------------------

def test_onnx_per_call_validation_is_a_request_error(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    p = OnnxProvider(model_dir=str(tmp_path))
    with pytest.raises(LLMKitRequestError, match="escapes model_dir"):
        p._resolve_within("../escapee")
    with pytest.raises(LLMKitRequestError, match="unknown option"):
        p.transcribe("whisper-tiny", b"x", options={"temperature": 0})
    with pytest.raises(LLMKitRequestError, match="language"):
        p.transcribe("whisper-tiny", b"x", options={"language": 5})


def test_onnx_construction_is_typed_config(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    with pytest.raises(LLMKitConfigurationError, match="model_dir"):
        OnnxProvider()
    with pytest.raises(LLMKitConfigurationError, match="does not exist"):
        OnnxProvider(model_dir=str(tmp_path / "absent"))


def test_onnx_missing_data_stays_config(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    p = OnnxProvider(model_dir=str(tmp_path))
    with pytest.raises(LLMKitConfigurationError, match="io contract"):
        p._io_contract_for("nope")


# --- the retry classifier -----------------------------------------------------

def test_request_error_is_not_retryable():
    from llmkit.retry import _is_retryable

    assert _is_retryable(LLMKitRequestError("bad input")) is False


# --- the CLI exit mapping ------------------------------------------------------

def test_cli_maps_request_error_to_usage_exit(capsys):
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR, cli_handle_error

    assert cli_handle_error(LLMKitRequestError("bad")) == EXIT_USAGE_ERROR


def test_too_large_error_inherits_the_base_signature():
    # The subclass adds no behavior: construction rides the base
    # __init__, which sets .message.
    from llmkit.errors import LLMKitRequestTooLargeError

    e = LLMKitRequestTooLargeError("too big")
    assert e.message == "too big"
    assert isinstance(e, LLMKitRequestError)