"""Regression tests: a consumer abandoning a streaming generator early
(break / token budget / cancellation) must NOT trigger
``RuntimeError('generator ignored GeneratorExit')`` from the
truncated-chunk ``finally`` yield.

Before the 0.8.1 fix, all four providers' sync+async streaming
methods did ``yield truncated`` inside a ``finally`` block. GeneratorExit
is a BaseException that the ``except`` handlers never catch, so an early
close made the ``finally`` yield and raised RuntimeError. The fix adds
an early-close guard in each provider's finally that suppresses the
yield when GeneratorExit is in flight.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import json
from unittest.mock import MagicMock

from llmkit import Message, Role
from llmkit.providers.ollama import OllamaProvider
from llmkit.providers.openai import OpenAIProvider
from llmkit.providers.anthropic import AnthropicProvider


def _ollama_lines() -> list[str]:
    """Two partial chunks, no terminal done snapshot -> truncation path."""
    return [
        json.dumps({"model": "llava", "message": {"role": "assistant", "content": "Hel"},
                    "done": False, "done_reason": None}),
        json.dumps({"model": "llava", "message": {"role": "assistant", "content": "lo"},
                    "done": False, "done_reason": None}),
    ]


def _openai_lines() -> list[str]:
    """Two content chunks, no [DONE] terminator -> truncation path."""
    return [
        "data: " + json.dumps({"choices": [{"delta": {"content": "a"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"delta": {"content": "b"}}]}),
        "",
    ]


def _anthropic_lines() -> list[str]:
    """content_block_delta events, no message_stop -> truncation path."""
    return [
        "event: content_block_delta",
        "data: " + json.dumps({"type": "content_block_delta", "index": 0,
                                "delta": {"type": "text_delta", "text": "a"}}),
        "",
        "event: content_block_delta",
        "data: " + json.dumps({"type": "content_block_delta", "index": 0,
                                "delta": {"type": "text_delta", "text": "b"}}),
        "",
    ]


class TestEarlyCloseGeneratorExit:
    """Abandoning a stream mid-iteration must not raise RuntimeError."""

    def test_ollama_sync_early_close_no_runtimeerror(self):
        p = OllamaProvider(base_url="http://x:11434")
        lines = _ollama_lines()
        resp = MagicMock()
        resp.status_code = 200
        resp.iter_lines.return_value = iter(lines)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value.__enter__.return_value = resp
        p._transport._client.stream.return_value.__exit__.return_value = False

        gen = p.complete_stream(CompletionRequest("llava", [Message(Role.USER, "hi")]))
        next(gen)          # consume the first chunk
        gen.close()        # raises GeneratorExit inside the generator frame
        # No exception == the fix works.

    def test_openai_sync_early_close_no_runtimeerror(self):
        p = OpenAIProvider(api_key="sk-test", base_url="http://x:8080/v1",
                           allow_insecure_http=True)
        lines = _openai_lines()
        resp = MagicMock()
        resp.status_code = 200
        resp.iter_lines.return_value = iter(lines)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value.__enter__.return_value = resp
        p._transport._client.stream.return_value.__exit__.return_value = False

        gen = p.complete_stream(CompletionRequest("gpt-4", [Message(Role.USER, "hi")]))
        next(gen)
        gen.close()

    def test_anthropic_sync_early_close_no_runtimeerror(self):
        p = AnthropicProvider(api_key="sk-ant", base_url="http://x:8080",
                               allow_insecure_http=True)
        lines = _anthropic_lines()
        resp = MagicMock()
        resp.status_code = 200
        resp.iter_lines.return_value = iter(lines)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value.__enter__.return_value = resp
        p._transport._client.stream.return_value.__exit__.return_value = False

        gen = p.complete_stream(CompletionRequest("claude-3", [Message(Role.USER, "hi")]))
        try:
            next(gen)
        except StopIteration:
            pass
        gen.close()

    def test_ollama_async_early_close_no_runtimeerror(self):
        p = OllamaProvider(base_url="http://x:11434")
        lines = _ollama_lines()

        async def _aiter_lines():
            for line in lines:
                yield line

        resp = MagicMock()
        resp.status_code = 200
        resp.aiter_lines.return_value = _aiter_lines()
        resp.aread = MagicMock(return_value=b"")

        async_client = MagicMock()
        async_client.stream.return_value.__aenter__.return_value = resp
        async_client.stream.return_value.__aexit__.return_value = False
        p._transport._async_client = async_client

        async def run():
            agen = p.acomplete_stream(CompletionRequest("llava", [Message(Role.USER, "hi")]))
            await agen.__anext__()
            await agen.aclose()

        asyncio.run(run())
