"""Regression pins: the retry/log, usage-pricing, wire-builder, and
module-layout batch.

The retry debug arm reports the same attempt as the storm arm;
record_usage verifies a hand-fed usage dict is numeric on both the
sync and asyncio twins; a stop options-twin beside the named stop
argument conflicts instead of silently losing; a non-object choices
entry is a typed malformed-envelope refusal; the gemini schema
sanitizer strips the unsupported metadata keys it drops and
refuses the composition keys; the live-row
translator declares only API-declared flags (the bundled rows own
the rest at compose); /system-file answers a non-UTF-8 file with a
slash error; the usage-merge docstring names the five-key canonical
set; MECH_KEYS holds one module home.
"""

from __future__ import annotations

import asyncio
import inspect
import logging

import pytest

from llmkit.client import AsyncLLMClient, LLMClient
from llmkit.cli_slash._session import _cmd_system_file
from llmkit.cli_state import ReplState
from llmkit.errors import (
    LLMKitMalformedResponseError,
    LLMKitRequestError,
    LLMKitRequestTooLargeError,
)
from llmkit.messages import Message
from llmkit.model_resolve import compose
from llmkit.providers.anthropic.convert import _build_chat_payload
from llmkit.providers.gemini.convert import _sanitize_gemini_schema
from llmkit.providers.gemini.models import translate_gemini_entry
from llmkit.providers.openai.convert import _openai_response_to_chat
from llmkit.retry import RetryContext, _log_retry_from_ctx
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.types import CANONICAL_USAGE_KEYS


# -- M2: the retry debug arm reports the same attempt as the storm arm ---

def _retry_ctx(attempt: int, client_default_retries: int | None = None) -> RetryContext:
    return RetryContext(
        log=logging.getLogger("test.b11.retry"),
        full_model="openai/gpt-test",
        attempt=attempt,
        max_retries=3,
        wait=0.5,
        budget_remaining=9.5,
        client_default_retries=client_default_retries,
        error=ValueError("boom"),
    )


def test_retry_debug_log_reports_the_failed_attempt(caplog):
    storm = _retry_ctx(attempt=4, client_default_retries=2)
    dbg = _retry_ctx(attempt=2, client_default_retries=2)
    caplog.set_level(logging.DEBUG, logger="test.b11.retry")
    _log_retry_from_ctx(dbg)
    _log_retry_from_ctx(storm)
    debug_msg = next(
        r.getMessage() for r in caplog.records if r.getMessage().startswith("retrying")
    )
    storm_msg = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("retry storm")
    )
    # Both arms interpolate the SAME attempt: the one that failed and
    # is being retried after -- never a count one past the failure
    # record.
    assert "attempt 2/3" in debug_msg
    assert "attempt 4/3" in storm_msg


# -- M17: record_usage verifies the usage shape before pricing -------

def test_record_usage_refuses_non_numeric_shape():
    client = LLMClient(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        client.record_usage(
            "mock/helmsman", {"input_tokens": "ten", "output_tokens": 5}
        )
    with pytest.raises(LLMKitRequestError, match="usage must be a dict"):
        client.record_usage("mock/helmsman", ["nope"])  # type: ignore[arg-type]
    # A None-valued key rides (that key is simply uncounted).
    client.record_usage("mock/helmsman", {"input_tokens": None, "output_tokens": 5})
    assert client.usage.output_tokens == 5
    assert client.usage.input_tokens is None or client.usage.input_tokens == 0
    # A bool is refused: bool subclasses int, but a token count is
    # data -- True/False riding one is wire noise, not a value.
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        client.record_usage("mock/helmsman", {"input_tokens": True, "output_tokens": 3})


def test_arecord_usage_refuses_non_numeric_shape():
    client = AsyncLLMClient(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        asyncio.run(
            client.record_usage(
                "mock/helmsman", {"input_tokens": "ten", "output_tokens": 5}
            )
        )
    asyncio.run(client.record_usage("mock/helmsman", {"output_tokens": 2}))
    assert client.usage.output_tokens == 2


# -- M27: a stop options-twin beside the named argument is a conflict --

_ANTHROPIC_MSGS = [Message("user", "hi")]


def test_anthropic_stop_twin_in_options_conflicts():
    with pytest.raises(LLMKitRequestError, match="not both"):
        _build_chat_payload(
            "claude-sonnet-4-5", _ANTHROPIC_MSGS,
            stop=["x"], options={"stop": ["y"]},
        )
    with pytest.raises(LLMKitRequestError, match="not both"):
        _build_chat_payload(
            "claude-sonnet-4-5", _ANTHROPIC_MSGS,
            stop=["x"], options={"stop_sequences": ["y"]},
        )
    # stop=None with an options stop still maps to the wire key.
    payload = _build_chat_payload(
        "claude-sonnet-4-5", _ANTHROPIC_MSGS,
        stop=None, options={"stop": ["y"]}, model_info=None,
    )
    assert payload["stop_sequences"] == ["y"]


def test_anthropic_system_docstring_names_the_concat_law():
    import llmkit.providers.anthropic.convert as conv

    doc = inspect.getdoc(conv._messages_to_anthropic)
    assert doc is not None
    assert "concatenate" in doc
    assert "folded into the first user's turn" not in doc


# -- M39: a non-object choices entry is a typed refusal ----------------

def test_openai_response_non_dict_choice_typed_refusal():
    with pytest.raises(
        LLMKitMalformedResponseError, match="non-object choices entry"
    ):
        _openai_response_to_chat("openai", "m", {"choices": ["garbage"]})
    with pytest.raises(
        LLMKitMalformedResponseError, match="non-object choices entry"
    ):
        _openai_response_to_chat("openai", "m", {"choices": [7]})


# -- the schema sanitizer: metadata keys strip + log, composition keys
#    refuse typed --------------------------------------------------------

def test_gemini_schema_sanitize_logs_dropped_metadata_keys(caplog):
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string", "additionalProperties": False},
        },
    }
    caplog.set_level(logging.DEBUG, logger="llmkit.providers.gemini")
    out = _sanitize_gemini_schema(schema)
    assert out == {"type": "object", "properties": {"a": {"type": "string"}}}
    msgs = [
        r.getMessage()
        for r in caplog.records
        if r.name == "llmkit.providers.gemini"
    ]
    assert msgs and "additionalProperties" in " | ".join(msgs)


def test_gemini_schema_sanitize_refuses_composition_keys():
    composition = {
        "allOf": [{"type": "object"}],
        "anyOf": [{"type": "string"}],
        "oneOf": [{"type": "string"}, {"type": "integer"}],
        "not": {"type": "string"},
        "if": {},
        "then": {},
        "else": {},
    }
    for key, body in composition.items():
        with pytest.raises(LLMKitRequestError, match=key):
            _sanitize_gemini_schema({"type": "object", key: body})
    # A composition key nested deep in the body refuses the same way.
    with pytest.raises(LLMKitRequestError, match="anyOf"):
        _sanitize_gemini_schema(
            {"type": "object",
             "properties": {"x": {"type": "object", "anyOf": []}}}
        )


# -- H7: the translator declares only API-declared flags; the bundle
#    owns vision/structured_output at compose --------------------------

def test_gemini_live_row_leaves_undeclared_claims_to_the_bundle():
    entry = {
        "name": "models/gemini-3.6-flash",
        "displayName": "Gemini 3.6 Flash",
        "inputTokenLimit": 1048576,
        "outputTokenLimit": 65536,
        "supportedGenerationMethods": [
            "generateContent", "streamGenerateContent", "countTokens",
        ],
    }
    live = translate_gemini_entry(entry)
    assert live.api_caps == {"completion": True, "embedding": False}
    assert "vision" not in live.api_caps
    assert "structured_output" not in live.api_caps
    assert live.raw == entry
    row = compose("gemini", "gemini-3.6-flash", live)
    assert row is not None
    # The bundled exact row owns every flag the method list omits.
    assert row.capabilities["vision"] is True
    assert row.capabilities["structured_output"] is True
    assert row.capabilities["completion"] is True
    # The bare (no live row) compose still rides the bundled claims.
    bare = compose("gemini", "gemini-3.6-flash", None)
    assert bare is not None and bare.capabilities["vision"] is True


# -- M50: /system-file answers a non-UTF-8 file with a slash error ----

def _repl_state() -> ReplState:
    return ReplState(
        history=[Message("system", "be brief")],
        image_queue=[],
        model="mock/helmsman",
        show_usage=False,
        show_timing=False,
        temperature=None,
        max_tokens=None,
        stream=False,
        client=None,
        debug=False,
    )


def test_system_file_refuses_non_utf8(tmp_path):
    p = tmp_path / "system.txt"
    p.write_bytes(b"\xff\xfe not utf-8")
    result = _cmd_system_file(_repl_state(), str(p))
    assert result.handled
    assert any("not valid UTF-8" in m for m in result.messages)


# -- L49: the usage-merge docstring names the real key set ------------

def test_merge_initial_usage_doc_names_the_five_key_set():
    doc = inspect.getdoc(StreamLifecycle.merge_initial_usage)
    assert doc is not None
    assert "five-key canonical set" in doc
    assert "6-key" not in doc
    assert "CANONICAL_USAGE_KEYS" in doc
    assert len(CANONICAL_USAGE_KEYS) == 5
    lc = StreamLifecycle("openai")
    lc.mark_initial_usage({"input_tokens": 10})
    merged = lc.merge_initial_usage({"output_tokens": 5})
    for key in CANONICAL_USAGE_KEYS:
        assert key in merged
    assert merged["input_tokens"] == 10
    assert merged["output_tokens"] == 5


# -- L48: the TooLarge docstring states the contract, not its history --

def test_toolarge_docstring_names_no_reparent_history():
    assert issubclass(LLMKitRequestTooLargeError, LLMKitRequestError)
    doc = inspect.getdoc(LLMKitRequestTooLargeError)
    assert doc is not None
    assert "Reparented" not in doc
    assert "runtime content problem" in doc


# -- M6: MECH_KEYS has one home at module scope ------------------------

def test_mech_keys_single_home():
    import llmkit.density as density

    assert density.MECH_KEYS == (
        "space_run_chunk", "newline_run_chunk", "punct_run_chunk",
        "byte_fallback_cost", "rare_symbol_cost", "digit_chunk",
    )
    src = inspect.getsource(density._validate_calibration)
    assert "MECH_KEYS = (" not in src
    # The params reader is driven from the same home: the defaults map
    # iterated, no key re-listed as a reader-side literal.
    reader = inspect.getsource(density._mechanical_pass)
    assert "MECH_DEFAULTS.items()" in reader
    assert 'params.get("space_run_chunk"' not in reader
