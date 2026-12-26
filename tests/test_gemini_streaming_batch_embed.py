"""The Gemini streaming and batch-embed wire laws.

1. Streaming must send alt=sse. Without it Gemini streams a JSON array
   (content-type application/json, no data: lines), the SSE parser sees
   nothing, and the caller gets only the truncated-final marker.
   Proven on the raw wire: ?alt=sse gives data: frames, no param gives
   '[{ "candidates": ...'.
2. batchEmbedContents requires a per-request model ("models/<id>").
   The payload builder dropped it: HTTP 400 "model is not specified".
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from llmkit import Message, Role
from llmkit.providers.gemini import GeminiProvider


def _provider() -> GeminiProvider:
    return GeminiProvider(api_key="test-key")


def _sse_lines(events: list[dict]) -> list[str]:
    lines: list[str] = []
    for data in events:
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


_EVENTS = [
    {"candidates": [{"content": {"parts": [{"text": "391"}]}}]},
    {"candidates": [{"content": {"parts": [{"text": ""}]},
                     "finishReason": "STOP"}]},
]


def _sync_stream_cm(lines: list[str]) -> MagicMock:
    cm = MagicMock()
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


def _async_stream_cm(lines: list[str]) -> MagicMock:
    cm = MagicMock()
    cm.__aenter__.return_value.status_code = 200
    cm.__aenter__.return_value.aread = AsyncMock()

    async def _aiter():
        for line in lines:
            yield line

    cm.__aenter__.return_value.aiter_lines = MagicMock(
        side_effect=lambda: _aiter())
    return cm


def _asks_for_sse(call) -> bool:
    """True when the streamed request carries alt=sse, in the URL or params."""
    url = str(call.args[1]) if len(call.args) > 1 else ""
    params = call.kwargs.get("params") or {}
    return "alt=sse" in url or params.get("alt") == "sse"


def test_sync_stream_requests_sse_framing():
    p = _provider()
    p._transport._client = MagicMock()
    p._transport._client.stream.return_value = _sync_stream_cm(
        _sse_lines(_EVENTS))
    chunks = list(p.complete_stream(
        CompletionRequest("gemini-3.5-flash", [Message(Role.USER, "hi")])))
    assert _asks_for_sse(p._transport._client.stream.call_args)
    assert "".join(c.text for c in chunks) == "391"


def test_async_stream_requests_sse_framing():
    p = _provider()
    stream = MagicMock(return_value=_async_stream_cm(_sse_lines(_EVENTS)))
    p._transport.async_client = MagicMock(
        return_value=MagicMock(stream=stream))

    async def go():
        out = []
        async for c in p.acomplete_stream(
                CompletionRequest("gemini-3.5-flash", [Message(Role.USER, "hi")])):
            out.append(c.text)
        return out

    texts = asyncio.run(go())
    assert _asks_for_sse(stream.call_args)
    assert "".join(texts) == "391"


def _batch_payload(model: str) -> list[dict]:
    p = _provider()
    p._transport._client = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "embeddings": [{"values": [0.1]}, {"values": [0.2]}]}
    resp.text = json.dumps(resp.json.return_value)
    p._transport._client.post.return_value = resp
    p.embed(model, ["a", "b"])
    return p._transport._client.post.call_args.kwargs["json"]["requests"]


def test_batch_embed_requests_carry_the_model():
    reqs = _batch_payload("gemini-embedding-001")
    assert len(reqs) == 2
    for r in reqs:
        assert r.get("model") == "models/gemini-embedding-001"


def test_batch_embed_keeps_each_text():
    reqs = _batch_payload("gemini-embedding-001")
    assert [r["content"]["parts"][0]["text"] for r in reqs] == ["a", "b"]
