"""Golden-trace streaming tests.

These tests record the EXACT chunk sequences the CURRENT streaming
implementation produces, per provider, sync and async, from a fixed set
of representative wire fixtures. They are the equivalence guard for the
pump extraction (W3.2-W3.6): after the refactor, every test in this
file must pass UNMODIFIED. If a golden trace ever needs to change, that
is a behavior change and requires the maintainer's sign-off (stop rule).

Serialization is chunk-by-chunk over the public StreamChunk surface:
text, finish_reason, usage, tool_calls, truncated, final, and the raw
payload (data, not identity).

Fixtures cover, per provider:
- text streaming (multi-chunk deltas + terminal chunk with usage)
- tool-call streaming (accumulation + final flush)
- truncated / early-cut stream (no terminator -> truncated marker)
Plus the OpenAI space-less ``data:{...}`` frame variant,
which must behave identically to the spaced form.

No production code is exercised beyond what a real client would use
(provider.complete_stream / acomplete_stream with a mocked HTTP
transport); this is how the current behavior is pinned.

NOTABLE BEHAVIOR PINS (the value of this file -- these are subtle and
provider-specific, and the refactor must preserve them exactly):

* Ollama emits tool_calls ONLY on the ``done:true`` snapshot chunk; the
  intermediate line that carries the tool_calls (with empty content) is
  skipped, not yielded. One chunk total.
* Gemini emits the functionCall in its OWN chunk (the part carrying it),
  and the terminal ``finishReason`` chunk carries EMPTY tool_calls.
  Two chunks total.
* The truncated marker chunk has ``usage=None`` (not a dict of Nones)
  and ``finish_reason=None`` for every provider.
* The truncated marker's ``final`` flag is uniform: ALL FOUR providers
  set ``final=True`` on their marker -- a truncation IS a
  stream-end condition, so a ``break when chunk.final`` consumer stops
  after it). Gemini's wire cannot distinguish a clean close from a
  network cut, so its marker doubles as the stream-end signal; the
  other three now behave the same so the flag is a uniform signal.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import json
from typing import Any
from unittest.mock import MagicMock

from llmkit import Message, Role, Tool
from llmkit.providers.anthropic import AnthropicProvider
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.ollama import OllamaProvider
from llmkit.providers.openai import OpenAIProvider


# -- serialization -------------------------------------------------------


def _serialize_chunks(chunks: list[Any]) -> list[dict[str, Any]]:
    """Serialize StreamChunks to a plain-data trace (the golden format)."""
    return [
        {
            "text": c.text,
            "finish_reason": c.finish_reason,
            "usage": c.usage,
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in c.tool_calls
            ],
            "truncated": c.truncated,
            "final": c.final,
            "raw": c.raw,
        }
        for c in chunks
    ]


# -- canonical usage shapes ---------------------------------------------


def _usage(inp: Any, out: Any, **extra: Any) -> dict[str, Any]:
    """Build a canonical usage dict with the 6 standard keys."""
    base = {
        "input_tokens": inp,
        "output_tokens": out,
        "cached_input_tokens": None,
        "cache_creation_input_tokens": None,
        "reasoning_tokens": None,
    }
    base.update(extra)
    return base


# The truncated marker is identical across all four providers
# (final=True).
_MARKER_BASE = {
    "text": "",
    "finish_reason": None,
    "usage": None,
    "tool_calls": [],
    "truncated": True,
    "raw": {},
}


def _marker(final: bool) -> dict[str, Any]:
    m = dict(_MARKER_BASE)
    m["final"] = final
    return m


# -- mock HTTP plumbing --------------------------------------------------


def _sync_stream_response(lines: list[str]) -> MagicMock:
    """Mock httpx client: ``.stream(...)`` -> CM yielding resp with iter_lines."""
    cm = MagicMock()
    resp = cm.__enter__.return_value
    resp.iter_lines.return_value = iter(lines)
    resp.status_code = 200
    resp.read = MagicMock()
    return cm


def _async_stream_response(lines: list[str]) -> MagicMock:
    """Mock httpx AsyncClient: ``.stream(...)`` -> async CM with aiter_lines."""
    fake_client = MagicMock()

    class _Ctx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def aiter_lines(self):
            for ln in lines:
                yield ln

        async def aclose(self):
            return None

        @property
        def status_code(self):
            return 200

        async def aread(self):
            return b""

    fake_client.stream.return_value = _Ctx()
    return fake_client


def _run_async(agen) -> list[Any]:
    async def _collect():
        out = []
        async for chunk in agen:
            out.append(chunk)
        return out

    return asyncio.run(_collect())


def _messages() -> list[Message]:
    return [Message(Role.USER, "say hi")]


def _weather_tools() -> list[Tool]:
    return [Tool(name="get_weather", description="x", parameters={})]


# -- wire fixtures -------------------------------------------------------


def _oai(obj: Any) -> tuple[str, str]:
    """OpenAI SSE frame (``data: `` + JSON) plus its blank dispatch line."""
    return "data: " + json.dumps(obj), ""


def _oai_nospace(obj: Any) -> tuple[str, str]:
    """OpenAI SSE frame with the space-less ``data:`` prefix, plus its
    blank dispatch line."""
    return "data:" + json.dumps(obj), ""


OPENAI_TEXT_LINES = [s for f in (
    _oai({"id": "cmpl-1", "choices": [{"delta": {"role": "assistant"}}]}),
    _oai({"id": "cmpl-1", "choices": [{"delta": {"content": "Hello"}}]}),
    _oai({"id": "cmpl-1", "choices": [{"delta": {"content": " world"}}]}),
    _oai({
        "id": "cmpl-1",
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }),
    ("data: [DONE]", ""),
) for s in f]

OPENAI_TOOL_LINES = [s for f in (
    _oai({"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": "call_1",
        "function": {"name": "get_weather", "arguments": ""},
    }]}}]}),
    _oai({"choices": [{"delta": {"tool_calls": [{
        "index": 0, "function": {"arguments": '{"city"'},
    }]}}]}),
    _oai({"choices": [{"delta": {"tool_calls": [{
        "index": 0, "function": {"arguments": ': "Paris"'},
    }]}}]}),
    _oai({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
    ("data: [DONE]", ""),
) for s in f]

OPENAI_TEXT_LINES_NOSPACE = [s for f in (
    _oai_nospace({"id": "cmpl-1", "choices": [{"delta": {"content": "Hello"}}]}),
    _oai_nospace({"id": "cmpl-1", "choices": [{"delta": {"content": " world"}}]}),
    _oai_nospace({
        "id": "cmpl-1",
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }),
    ("data:[DONE]", ""),
) for s in f]

OPENAI_TRUNCATED_LINES = [s for f in (
    _oai({"choices": [{"delta": {"content": "partial"}}]}),
    # No [DONE]; stream ends abruptly.
) for s in f]


def _sse(events: list[tuple[str, dict]]) -> list[str]:
    """Build Anthropic SSE wire lines from (event_type, data) pairs."""
    lines: list[str] = []
    for event_type, data in events:
        lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


ANTHROPIC_TEXT_LINES = _sse([
    ("message_start", {
        "type": "message_start",
        "message": {"id": "msg_1", "usage": {"input_tokens": 5}},
    }),
    ("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text"},
    }),
    ("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"},
    }),
    ("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": " world"},
    }),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 2},
    }),
    ("message_stop", {"type": "message_stop"}),
])

ANTHROPIC_TOOL_LINES = _sse([
    ("message_start", {
        "type": "message_start",
        "message": {"id": "msg_2", "usage": {"input_tokens": 9}},
    }),
    ("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {
            "type": "tool_use", "id": "toolu_1", "name": "get_weather",
        },
    }),
    ("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"city"'},
    }),
    ("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": ': "Paris"}'},
    }),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use"},
        "usage": {"output_tokens": 4},
    }),
    ("message_stop", {"type": "message_stop"}),
])

ANTHROPIC_TRUNCATED_LINES = _sse([
    ("message_start", {
        "type": "message_start",
        "message": {"id": "msg_3", "usage": {"input_tokens": 5}},
    }),
    ("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text"},
    }),
    ("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "partial"},
    }),
    # No message_stop; stream ends abruptly.
])


def _ndjson(objs: list[dict]) -> list[str]:
    return [json.dumps(o) for o in objs]


OLLAMA_TEXT_LINES = _ndjson([
    {"model": "qwen", "message": {"role": "assistant", "content": "Hello"}},
    {"model": "qwen", "message": {"role": "assistant", "content": " world"}},
    {"model": "qwen", "message": {"role": "assistant", "content": ""}},
    {"model": "qwen", "message": {"role": "assistant", "content": ""},
     "done": True, "done_reason": "stop",
     "prompt_eval_count": 7, "eval_count": 2},
])

OLLAMA_TOOL_LINES = _ndjson([
    {"model": "qwen", "message": {"role": "assistant", "content": ""}},
    {"model": "qwen", "message": {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }}],
    }},
    {"model": "qwen", "message": {"role": "assistant", "content": ""},
     "done": True, "done_reason": "stop",
     "prompt_eval_count": 9, "eval_count": 3},
])

OLLAMA_TRUNCATED_LINES = _ndjson([
    {"model": "qwen", "message": {"role": "assistant", "content": "partial"}},
    # No done:true snapshot; stream ends abruptly.
])


def _sse_gemini(events: list[dict]) -> list[str]:
    """Gemini streamGenerateContent SSE: data-only frames (no event:)."""
    lines: list[str] = []
    for data in events:
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


GEMINI_TEXT_LINES = _sse_gemini([
    {"candidates": [{"content": {
        "parts": [{"text": "Hello"}], "role": "model",
    }}]},
    {"candidates": [{"content": {
        "parts": [{"text": " world"}], "role": "model",
    }}]},
    {"candidates": [{"content": {
        "parts": [], "role": "model",
    }, "finishReason": "STOP"}],
     "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2}},
])

GEMINI_TOOL_LINES = _sse_gemini([
    {"candidates": [{"content": {
        "parts": [{"functionCall": {
            "name": "get_weather", "args": {"city": "Paris"},
        }}], "role": "model",
    }}]},
    {"candidates": [{"content": {
        "parts": [], "role": "model",
    }, "finishReason": "STOP"}],
     "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3}},
])

GEMINI_TRUNCATED_LINES = _sse_gemini([
    {"candidates": [{"content": {
        "parts": [{"text": "partial"}], "role": "model",
    }}]},
    # No finishReason; stream ends abruptly.
])


# -- golden traces: OpenAI ----------------------------------------------


class TestOpenAIGoldenTraces:

    def _p(self) -> OpenAIProvider:
        return OpenAIProvider(api_key="test-key")

    def test_text_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(OPENAI_TEXT_LINES)
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "Hello", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"id": "cmpl-1",
                     "choices": [{"delta": {"content": "Hello"}}]}},
            {"text": " world", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"id": "cmpl-1",
                     "choices": [{"delta": {"content": " world"}}]}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(7, 2),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"data": "[DONE]"}},
        ]

    def test_text_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OPENAI_TEXT_LINES))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_tool_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(OPENAI_TOOL_LINES)
        chunks = list(p.complete_stream(
            CompletionRequest("gpt-4o", _messages(), tools=_weather_tools())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls", "usage": None,
             "tool_calls": [{"id": "call_1", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"data": "[DONE]"}},
        ]

    def test_tool_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OPENAI_TOOL_LINES))
        chunks = _run_async(p.acomplete_stream(
            CompletionRequest("gpt-4o", _messages(), tools=_weather_tools())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls", "usage": None,
             "tool_calls": [{"id": "call_1", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"data": "[DONE]"}},
        ]

    def test_truncated_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            OPENAI_TRUNCATED_LINES)
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"choices": [{"delta": {"content": "partial"}}]}},
            _marker(final=True),
        ]

    def test_truncated_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OPENAI_TRUNCATED_LINES))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"choices": [{"delta": {"content": "partial"}}]}},
            _marker(final=True),
        ]

    def test_text_nospace_frame_trace_sync(self):
        """Space-less ``data:{...}`` frames are spec-legal
        and must produce the same trace as the spaced form."""
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            OPENAI_TEXT_LINES_NOSPACE)
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_text_nospace_frame_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OPENAI_TEXT_LINES_NOSPACE))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("gpt-4o", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def _expected_text_trace(self) -> list[dict[str, Any]]:
        return [
            {"text": "Hello", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"id": "cmpl-1",
                     "choices": [{"delta": {"content": "Hello"}}]}},
            {"text": " world", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"id": "cmpl-1",
                     "choices": [{"delta": {"content": " world"}}]}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(7, 2),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"data": "[DONE]"}},
        ]


# -- golden traces: Anthropic -------------------------------------------


class TestAnthropicGoldenTraces:

    def _p(self) -> AnthropicProvider:
        return AnthropicProvider(api_key="test-key")

    def test_text_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            ANTHROPIC_TEXT_LINES)
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_text_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(ANTHROPIC_TEXT_LINES))
        chunks = _run_async(
            p.acomplete_stream(CompletionRequest("claude-sonnet-4-5", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_tool_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            ANTHROPIC_TOOL_LINES)
        chunks = list(p.complete_stream(
            CompletionRequest("claude-sonnet-4-5", _messages(), tools=_weather_tools())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls",
             "usage": _usage(9, 4),
             "tool_calls": [{"id": "toolu_1", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"type": "message_stop"}},
        ]

    def test_tool_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(ANTHROPIC_TOOL_LINES))
        chunks = _run_async(p.acomplete_stream(
            CompletionRequest("claude-sonnet-4-5", _messages(), tools=_weather_tools())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls",
             "usage": _usage(9, 4),
             "tool_calls": [{"id": "toolu_1", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"type": "message_stop"}},
        ]

    def test_truncated_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            ANTHROPIC_TRUNCATED_LINES)
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "partial"}}},
            _marker(final=True),
        ]

    def test_truncated_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(ANTHROPIC_TRUNCATED_LINES))
        chunks = _run_async(
            p.acomplete_stream(CompletionRequest("claude-sonnet-4-5", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "partial"}}},
            _marker(final=True),
        ]

    def _expected_text_trace(self) -> list[dict[str, Any]]:
        return [
            {"text": "Hello", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "Hello"}}},
            {"text": " world", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": " world"}}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(5, 2),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"type": "message_stop"}},
        ]


# -- golden traces: Ollama ------------------------------------------------


class TestOllamaGoldenTraces:

    def _p(self) -> OllamaProvider:
        return OllamaProvider(api_key="test-key")

    def test_text_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            OLLAMA_TEXT_LINES)
        chunks = list(p.complete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_text_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OLLAMA_TEXT_LINES))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_tool_trace_sync(self):
        # Ollama pin: the tool_calls arrive on the done:true snapshot; the
        # intermediate empty-content line that carries them is skipped.
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            OLLAMA_TOOL_LINES)
        chunks = list(p.complete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls",
             "usage": _usage(9, 3),
             "tool_calls": [{"id": "", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": ""},
                     "done": True, "done_reason": "stop",
                     "prompt_eval_count": 9, "eval_count": 3}},
        ]

    def test_tool_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OLLAMA_TOOL_LINES))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": "tool_calls",
             "usage": _usage(9, 3),
             "tool_calls": [{"id": "", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": True,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": ""},
                     "done": True, "done_reason": "stop",
                     "prompt_eval_count": 9, "eval_count": 3}},
        ]

    def test_truncated_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            OLLAMA_TRUNCATED_LINES)
        chunks = list(p.complete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": "partial"}}},
            _marker(final=True),
        ]

    def test_truncated_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(OLLAMA_TRUNCATED_LINES))
        chunks = _run_async(p.acomplete_stream(CompletionRequest("qwen3:8b", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": "partial"}}},
            _marker(final=True),
        ]

    def _expected_text_trace(self) -> list[dict[str, Any]]:
        return [
            {"text": "Hello", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": "Hello"}}},
            {"text": " world", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": " world"}}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(7, 2),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"model": "qwen",
                     "message": {"role": "assistant", "content": ""},
                     "done": True, "done_reason": "stop",
                     "prompt_eval_count": 7, "eval_count": 2}},
        ]


# -- golden traces: Gemini ------------------------------------------------


class TestGeminiGoldenTraces:

    def _p(self) -> GeminiProvider:
        return GeminiProvider(api_key="test-key")

    def test_text_trace_sync(self):
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            GEMINI_TEXT_LINES)
        chunks = list(p.complete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_text_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(GEMINI_TEXT_LINES))
        chunks = _run_async(
            p.acomplete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == self._expected_text_trace()

    def test_tool_trace_sync(self):
        # Gemini pin: the functionCall emits its OWN chunk (tool_calls set,
        # final=False); the terminal finishReason chunk carries EMPTY
        # tool_calls and final=True.
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            GEMINI_TOOL_LINES)
        chunks = list(p.complete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": None, "usage": None,
             "tool_calls": [{"id": "", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"functionCall": {
                     "name": "get_weather", "args": {"city": "Paris"},
                 }}], "role": "model",
             }}]}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(9, 3),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"candidates": [{"content": {
                 "parts": [], "role": "model",
             }, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 9,
                                   "candidatesTokenCount": 3}}},
        ]

    def test_tool_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(GEMINI_TOOL_LINES))
        chunks = _run_async(
            p.acomplete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "", "finish_reason": None, "usage": None,
             "tool_calls": [{"id": "", "name": "get_weather",
                             "arguments": {"city": "Paris"}}],
             "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"functionCall": {
                     "name": "get_weather", "args": {"city": "Paris"},
                 }}], "role": "model",
             }}]}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(9, 3),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"candidates": [{"content": {
                 "parts": [], "role": "model",
             }, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 9,
                                   "candidatesTokenCount": 3}}},
        ]

    def test_truncated_trace_sync(self):
        # Gemini pin: the truncated marker carries final=True, uniform
        # with the other three providers.
        p = self._p()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _sync_stream_response(
            GEMINI_TRUNCATED_LINES)
        chunks = list(p.complete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"text": "partial"}], "role": "model",
             }}]}},
            _marker(final=True),
        ]

    def test_truncated_trace_async(self):
        p = self._p()
        p._transport.async_client = MagicMock(
            return_value=_async_stream_response(GEMINI_TRUNCATED_LINES))
        chunks = _run_async(
            p.acomplete_stream(CompletionRequest("gemini-2.0-flash", _messages())))
        assert _serialize_chunks(chunks) == [
            {"text": "partial", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"text": "partial"}], "role": "model",
             }}]}},
            _marker(final=True),
        ]

    def _expected_text_trace(self) -> list[dict[str, Any]]:
        return [
            {"text": "Hello", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"text": "Hello"}], "role": "model",
             }}]}},
            {"text": " world", "finish_reason": None, "usage": None,
             "tool_calls": [], "truncated": False, "final": False,
             "raw": {"candidates": [{"content": {
                 "parts": [{"text": " world"}], "role": "model",
             }}]}},
            {"text": "", "finish_reason": "stop",
             "usage": _usage(7, 2),
             "tool_calls": [], "truncated": False, "final": True,
             "raw": {"candidates": [{"content": {
                 "parts": [], "role": "model",
             }, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 7,
                                   "candidatesTokenCount": 2}}},
        ]
