"""The Ollama provider."""
from __future__ import annotations

import json

import httpx
import pytest
import respx

from llmkit.providers.ollama.convert import _ollama_response_to_chat
from llmkit.providers.ollama.tool_calls import _normalize_tool_arguments
from llmkit.providers.ollama.payload import _parse_stream_line
from llmkit.providers.ollama.provider import OllamaProvider


# -- M21: a 404 from /api/show is cached like a hit ---------------------------------------

@respx.mock
def test_show_404_is_cached_per_instance():
    route = respx.post("http://x:11434/api/show").mock(return_value=httpx.Response(404, json={"error": "nope"}))
    p = OllamaProvider(base_url="http://x:11434")
    assert p.fetch_model_info("ghost:1b") is None
    assert p.fetch_model_info("ghost:1b") is None
    assert route.call_count == 1


@respx.mock
def test_transport_failure_is_not_cached():
    route = respx.post("http://x:11434/api/show").mock(return_value=httpx.Response(503, json={"error": "down"}))
    p = OllamaProvider(base_url="http://x:11434")
    for _ in range(2):
        with pytest.raises(Exception):
            p.fetch_model_info("m:1b")
    assert route.call_count == 2


# -- M22 / L12: one normalizer; streaming and non-streaming agree -------------------------

CASES = [
    ({"a": 1}, {"a": 1}),
    ({}, {}),
    (None, {}),
    ("", {}),
    ("null", {}),
    ('{"a": 1}', {"a": 1}),
    ("not json", {"_raw": "not json"}),
    ("false", {"_raw": False}),
    ("0", {"_raw": 0}),
    ("[1, 2]", {"_raw": [1, 2]}),
    (0, {"_raw": 0}),
    (False, {"_raw": False}),
    ([], {"_raw": []}),
    ([1], {"_raw": [1]}),
]


@pytest.mark.parametrize("raw,expected", CASES)
def test_normalizer(raw, expected):
    assert _normalize_tool_arguments(raw) == expected


@pytest.mark.parametrize("raw,expected", CASES)
def test_streaming_and_non_streaming_agree(raw, expected):
    call = {"function": {"name": "f", "arguments": raw}}
    line = json.dumps({"message": {"content": "", "tool_calls": [call]}, "done": False})
    streamed = _parse_stream_line("ollama", line)[5][0].arguments
    whole = _ollama_response_to_chat(
        "ollama", "m", {"message": {"content": "", "tool_calls": [call]}, "done": True}
    ).tool_calls[0].arguments
    assert streamed == whole == expected
