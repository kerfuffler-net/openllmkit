"""Regression pins for JSON shape validation at
provider boundaries.

M14  _parse_json validates the top-level shape is a JSON object.
M10  Gemini stream path guards a present-but-null usageMetadata.
M11  Ollama null/non-list capabilities = "not declared" (falls to the
     ladder), not an exhaustive empty set.
M26  model_info numeric fields reject booleans (True is an int in
     Python; ``isinstance(True, int)`` is True).
M23  OpenAI SSE tool-call flush paths guard partialjson=None (no
     AttributeError crash in the truncated-chunk finally).
M22  OpenAI SSE tool-call delta with no index is logged, not silently
     dropped (diagnosability; the skip itself is the contract).
M6   _LazyPricing is a real dict subclass: the full dict protocol
     exists (setdefault/update/copy/==), not a partial hand-rolled one.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from llmkit.errors import LLMKitProviderError

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"


# --- M14: _parse_json dict guard -------------------------------------------


def test_parse_json_rejects_non_object_top_level():
    """A JSON array or scalar top-level is a protocol violation:
    LLMKitProviderError at the boundary, not a TypeError downstream."""
    from llmkit.providers.ollama.provider import OllamaProvider
    from llmkit.transport import ProviderTransport

    provider = OllamaProvider.__new__(OllamaProvider)
    provider.provider_key = "ollama"
    provider._transport = ProviderTransport(provider)

    for bad in ([1, 2, 3], "just a string", 42, None, True):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = bad
        try:
            provider._transport.parse_json(resp)
            raise AssertionError(f"expected LLMKitProviderError for top-level {bad!r}")
        except LLMKitProviderError as e:
            assert e.status == 200
            assert "JSON object" in str(e)


def test_parse_json_accepts_object_and_wraps_bad_json():
    """The normal path (dict) works; a malformed body still wraps
    JSONDecodeError in LLMKitProviderError (pre-existing contract)."""
    from llmkit.providers.ollama.provider import OllamaProvider
    from llmkit.transport import ProviderTransport

    provider = OllamaProvider.__new__(OllamaProvider)
    provider.provider_key = "ollama"
    provider._transport = ProviderTransport(provider)

    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"models": []}
    assert provider._transport.parse_json(resp) == {"models": []}

    resp2 = MagicMock()
    resp2.status_code = 200
    resp2.json.side_effect = json.JSONDecodeError("boom", "", 0)
    try:
        provider._transport.parse_json(resp2)
        raise AssertionError("expected LLMKitProviderError for malformed JSON")
    except LLMKitProviderError as e:
        assert "Invalid JSON" in str(e)


# --- M10: Gemini null usageMetadata ----------------------------------------


def test_gemini_stream_null_usage_metadata():
    """A present-but-null usageMetadata in a Gemini stream event must not
    raise AttributeError; usage stays None-ish (no counts)."""
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event

    event = {
        "candidates": [
            {"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": None,
    }
    result = _handle_gemini_sse_event(event)
    # No crash is the contract; the chunk is a clean terminal chunk.
    assert result.is_message_stop is True
    # usage must be None (no counts to report), not a dict of Nones from
    # a null object — either is acceptable, but AttributeError is not.
    assert result.chunk is not None


def test_gemini_stream_missing_usage_metadata():
    """No usageMetadata key at all: also fine (pre-existing)."""
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event

    event = {
        "candidates": [
            {"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}
        ]
    }
    result = _handle_gemini_sse_event(event)
    assert result.is_message_stop is True


# --- M11: Ollama null capabilities -----------------------------------------


def test_ollama_null_capabilities_falls_to_ladder():
    """A present-but-null capabilities array is 'not declared': the model
    resolves via the ladder, NOT as an exhaustive empty set (which would
    report a vision model as completion-only)."""
    from llmkit.model_resolve import compose
    from llmkit.models import translate_ollama_entry as _t

    def translate_ollama_entry(resp, **kw):
        live = _t(resp, **kw)
        return compose(live.provider, live.id, live)

    # llama family resolves to completion:True via the ladder.
    info = translate_ollama_entry(
        {
            "model": "llama3.2",
            "capabilities": None,  # present but null — the M11 case
            "model_info": {"general.architecture": "llama", "llama.context_length": 4096},
        },
        provider_key="ollama",
    )
    assert info.capabilities.get("completion") is True, (
        "null capabilities must fall to the ladder (completion:True for "
        f"llama), got {info.capabilities}"
    )


def test_ollama_real_capabilities_list_still_exhaustive():
    """A real capabilities list is still the whole story (mode B): a
    list without 'vision' means vision is genuinely absent."""
    from llmkit.model_resolve import compose
    from llmkit.models import translate_ollama_entry as _t

    def translate_ollama_entry(resp, **kw):
        live = _t(resp, **kw)
        return compose(live.provider, live.id, live)

    info = translate_ollama_entry(
        {
            "model": "llama3.2",
            "capabilities": ["completion"],
            "model_info": {"general.architecture": "llama", "llama.context_length": 4096},
        },
        provider_key="ollama",
    )
    assert info.capabilities.get("completion") is True
    assert info.capabilities.get("vision") is False


def test_ollama_non_list_capabilities_falls_to_ladder():
    """A non-list capabilities value (e.g. a string) is also 'not
    declared' — falls to the ladder, no crash."""
    from llmkit.model_resolve import compose
    from llmkit.models import translate_ollama_entry as _t

    def translate_ollama_entry(resp, **kw):
        live = _t(resp, **kw)
        return compose(live.provider, live.id, live)

    info = translate_ollama_entry(
        {
            "model": "llama3.2",
            "capabilities": "completion",  # malformed: string, not list
            "model_info": {"general.architecture": "llama", "llama.context_length": 4096},
        },
        provider_key="ollama",
    )
    assert info.capabilities.get("completion") is True


# --- M26: booleans rejected as numeric metadata ----------------------------


def test_model_info_rejects_boolean_numeric_fields():
    """True is an int in Python; context_window/default_max_tokens/pricing
    must reject it explicitly."""
    from llmkit.model_read import _parse_model_entry

    for field, val in (
        ("context_window", True),
        ("context_window", False),
        ("default_max_tokens", True),
    ):
        try:
            _parse_model_entry("openai", "x", {field: val})
            raise AssertionError(f"expected ValueError for {field}={val!r}")
        except ValueError:
            pass

    # Pricing booleans too.
    try:
        _parse_model_entry(
            "openai", "x", {"pricing": {"input_per_million": True}}
        )
        raise AssertionError("expected ValueError for boolean pricing")
    except ValueError:
        pass


def test_model_info_accepts_real_numbers():
    """Real ints/floats still pass (no over-correction)."""
    from llmkit.model_read import _parse_model_entry

    info = _parse_model_entry(
        "openai",
        "x",
        {"context_window": 128000, "default_max_tokens": 8192,
         "pricing": {"input_per_million": 5.0, "output_per_million": 15.0}},
    )
    assert info.context_window == 128000
    assert info.default_max_tokens == 8192


# --- M23: partialjson-None flush paths -------------------------------------


def test_flush_in_flight_tolerant_handles_none_module():
    """The tolerant flush (truncated-chunk finally) must not raise
    AttributeError when partialjson is absent — it falls back to empty
    args for any non-empty buffer."""
    from llmkit.providers.openai.sse import _flush_in_flight

    in_flight = {
        0: {"id": "call_1", "name": "get_weather",
            "arguments_buffer": '{"city": "NYC"},'},
    }
    tcs = _flush_in_flight(in_flight, None)
    assert len(tcs) == 1
    assert tcs[0].arguments == {}


def test_flush_in_flight_strict_raises_on_none_module():
    """The strict flush ([DONE] handler) raises LLMKitProviderError when
    partialjson is absent and a buffer is non-empty — fail loud."""
    from llmkit.providers.openai.sse import _flush_in_flight_strict

    in_flight = {
        0: {"id": "call_1", "name": "get_weather",
            "arguments_buffer": '{"city": "NYC"}'},
    }
    try:
        _flush_in_flight_strict(in_flight, None, "openai")
        raise AssertionError("expected LLMKitProviderError for None partialjson")
    except LLMKitProviderError as e:
        assert "partialjson" in str(e)


def test_flush_in_flight_tolerant_empty_buffer_no_module_needed():
    """An empty buffer flushes to {} even without partialjson (no
    module access at all)."""
    from llmkit.providers.openai.sse import _flush_in_flight

    in_flight = {0: {"id": "call_1", "name": "f", "arguments_buffer": ""}}
    tcs = _flush_in_flight(in_flight, None)
    assert tcs[0].arguments == {}


# --- M22: tool-call delta without index ------------------------------------


def test_tool_call_delta_missing_index_raises():
    """H12: a tool-call delta with no index raises
    LLMKitMalformedResponseError -- the index is the correlation key
    for streamed argument fragments; the old debug-level skip silently
    deleted a tool invocation from the assistant turn (M22's visible
    drop still wasn't honest)."""
    import pytest
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.providers.openai.sse import _accumulate_tool_call_delta

    in_flight: dict = {}
    with pytest.raises(LLMKitMalformedResponseError, match="no index"):
        _accumulate_tool_call_delta(
            in_flight, {"id": "call_1", "function": {"name": "f", "arguments": "{}"}}
        )
    assert in_flight == {}


def test_tool_call_delta_with_index_still_accumulates():
    """The normal path (index present) still accumulates correctly."""
    from llmkit.providers.openai.sse import _accumulate_tool_call_delta

    in_flight: dict = {}
    _accumulate_tool_call_delta(
        in_flight, {"index": 0, "id": "call_1",
                    "function": {"name": "f", "arguments": '{"a":'}}
    )
    _accumulate_tool_call_delta(
        in_flight, {"index": 0, "function": {"arguments": '1}'}}
    )
    assert in_flight[0]["name"] == "f"
    assert in_flight[0]["arguments_buffer"] == '{"a":1}'
