"""Mirrors for the review-cure rows: the mock's canned tool-call round-trip
keeps the full ToolCall contract, the usage validator refuses booleans,
the mel filterbank parses once per asset version, Tool.parameters is
typed at the door, model-entry keys refuse unusable identities, the
deprecated-sampling helper states its real failed-load face, and the
exact-tokens default routes through the shared not-supported home."""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from llmkit.client.base import _validate_usage_shape
from llmkit.cli_helpers import model_parsing
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)
from llmkit.model_info_parse import SCHEMA_VERSION
from llmkit.model_read import _parse_file
from llmkit.providers.mock.transport import _mock_parse_complete
from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.types import Tool, ToolCall


def test_mock_canned_tool_call_round_trip_keeps_full_contract():
    tc = ToolCall(
        id="1", name="search", arguments={"q": "x"},
        provider_data={"thought_signature": "abc"}, truncated=True,
    )
    wire_tc = dataclasses.asdict(tc)
    assert wire_tc["provider_data"] == {"thought_signature": "abc"}
    assert wire_tc["truncated"] is True
    resp = _mock_parse_complete("mock", "m", {
        "_mock_chat_response": True,
        "tool_calls": [wire_tc],
        "text": "ok",
    })
    got = resp.tool_calls[0]
    assert got.provider_data == {"thought_signature": "abc"}
    assert got.truncated is True
    resp2 = _mock_parse_complete("mock", "m", {
        "_mock_chat_dict": True,
        "tool_calls": [{
            "id": "2", "name": "n", "arguments": {},
            "provider_data": {"k": 1}, "truncated": True,
        }],
    })
    assert resp2.tool_calls[0].provider_data == {"k": 1}
    assert resp2.tool_calls[0].truncated is True


def test_usage_validator_refuses_bool_token_counts():
    _validate_usage_shape("mock", {"input_tokens": 5})
    _validate_usage_shape("mock", {"input_tokens": None})
    with pytest.raises(LLMKitRequestError, match="input_tokens"):
        _validate_usage_shape("mock", {"input_tokens": True})
    with pytest.raises(LLMKitRequestError, match="output_tokens"):
        _validate_usage_shape("mock", {"output_tokens": False})


def test_mel_filterbank_cached_across_calls():
    from llmkit.providers.onnx import whisper_mel

    a = whisper_mel._mel_fb(80)
    b = whisper_mel._mel_fb(80)
    assert a is b


def test_mel_filterbank_failures_never_cached(monkeypatch, tmp_path):
    from llmkit.providers.onnx import whisper_mel

    monkeypatch.setattr(
        "llmkit.providers.onnx.whisper_mel.Path",
        lambda _base="": tmp_path / "nowhere.npz",
    )
    for _ in range(2):
        with pytest.raises(LLMKitConfigurationError, match="missing"):
            whisper_mel._mel_fb(80)


def test_tool_refuses_non_dict_parameters():
    with pytest.raises(LLMKitRequestError, match="parameters must be a dict"):
        Tool(name="x", description="d", parameters="not-a-dict")


def test_parse_file_refuses_unusable_model_entry_keys():
    good = {"context_window": 128}
    with pytest.raises(ValueError, match="model entry name"):
        _parse_file(
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "mock",
                "models": {"": good},
            },
            "mock",
        )
    with pytest.raises(ValueError, match="model entry name"):
        _parse_file(
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "mock",
                "models": {7: good},
            },
            "mock",
        )


def test_temperature_deprecated_failed_load_propagates(monkeypatch):
    def _boom(_provider):
        raise LLMKitConfigurationError("boom")

    # temperature_deprecated imports get_lookup at call time, so the
    # patch seam is the source module's attribute, not this module's.
    monkeypatch.setattr("llmkit.model_info.get_lookup", _boom)
    assert model_parsing.temperature_deprecated("openai/gpt-x") is False
    with pytest.raises(LLMKitConfigurationError):
        model_parsing.temperature_deprecated("anthropic/claude-3-haiku")


def test_exact_tokens_default_routes_through_the_shared_home():
    from llmkit.providers.stub import StubProvider

    stub = StubProvider(key="x", reason="test")
    with pytest.raises(LLMKitNotSupportedError) as ei:
        stub.exact_tokens("hello")
    assert ei.value.capability == "exact_tokens"
    assert "estimate_tokens" in ei.value.hint


def test_onnx_close_bridges_the_base_lifecycle():
    src = inspect.getsource(OnnxProvider.close)
    assert "super().close()" in src
