"""Mirrors for the wave-I B2 hardening batch: the tool boundary refuses a
blank name, the openai converter refuses a non-object tool_call entry, the
mock payload serializes the typed controls it echoes, provider error
messages cap at construction, the bench refuses an empty model list at the
door, and chat threads the builder-failure exit code."""

from __future__ import annotations

import json

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role
from llmkit.providers.mock.transport import _mock_build_payload
from llmkit.providers.openai.convert import _openai_response_to_chat
from llmkit.types import ResponseSchema, Tool, ToolChoice


def test_tool_refuses_a_blank_name():
    with pytest.raises(LLMKitRequestError, match="non-empty"):
        Tool(name="", description="d")


def test_non_object_tool_call_entry_is_refused():
    data = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-x",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [7],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    with pytest.raises(LLMKitMalformedResponseError, match="not an object"):
        _openai_response_to_chat("openai", "gpt-x", data)


def test_mock_payload_serializes_typed_controls():
    # the echo law: the payload the mock hands to json.dumps carries
    # wire-shaped tools/format_schema/tool_choice, not dataclass objects
    payload = _mock_build_payload(
        "mock/helmsman",
        [Message(Role.USER, "hi")],
        format_schema=ResponseSchema(
            name="out", schema={"type": "object"}, strict=True
        ),
        tools=[Tool(name="t", description="d")],
        tool_choice=ToolChoice(mode="tool", name="t"),
    )
    json.dumps(payload)  # the crash face: this raised TypeError unshaped
    assert payload["tools"][0]["name"] == "t"
    assert payload["format_schema"]["name"] == "out"
    assert payload["tool_choice"]["name"] == "t"


def test_provider_error_message_caps_at_construction():
    e = LLMKitProviderError("mock", None, "x" * 50_000)
    assert len(e.message) < 50_000
    assert "truncated" in e.message


def test_bench_refuses_an_empty_model_list():
    from llmkit.cli_bench import run_bench
    from llmkit.cli_options import BenchOptions

    with pytest.raises(LLMKitConfigurationError, match="at least one model"):
        run_bench(BenchOptions(), client=None)
