"""DP-A3 open item (a): Ollama streaming carries think deltas (spec 110).

Spec 110: when include_reasoning is True, think deltas ride a `reasoning`
field on StreamChunk (content deltas stay byte-identical); otherwise think
deltas are skipped exactly as before. Streaming default is False.
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import json

import httpx
import respx

from llmkit import Message, Role
from llmkit.providers.ollama.provider import OllamaProvider, _step_ollama_stream_line
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.types import StreamChunk

MSGS = [Message(Role.USER, "hi")]
BASE = "http://x:11434"


def _line(content="", thinking="", done=False):
    msg = {"role": "assistant", "content": content}
    if thinking:
        msg["thinking"] = thinking
    d = {"message": msg, "done": done}
    if done:
        d.update(done_reason="stop", prompt_eval_count=3, eval_count=4)
    return json.dumps(d)


NDJSON = "\n".join([
    _line(thinking="let me "),
    _line(thinking="think"),
    _line(content="39"),
    _line(content="1"),
    _line(done=True),
]) + "\n"


def _step(line, include):
    lc = StreamLifecycle("ollama")
    return list(_step_ollama_stream_line(line, "ollama", lc, [], include_reasoning=include))


def test_streamchunk_has_reasoning_field_defaulting_none():
    assert StreamChunk().reasoning is None


def test_think_delta_skipped_when_not_included():
    # Explicit False strips.
    assert _step(_line(thinking="hmm"), False) == []

def test_think_delta_preserved_when_unset():
    # None PRESERVES.
    out = _step(_line(thinking="hmm"), None)
    assert len(out) == 1 and out[0].reasoning == "hmm" and out[0].text == ""


def test_think_delta_rides_reasoning_when_included():
    out = _step(_line(thinking="hmm"), True)
    assert len(out) == 1 and out[0].reasoning == "hmm" and out[0].text == ""


def test_content_delta_is_unchanged_and_has_no_reasoning():
    out = _step(_line(content="39"), True)
    assert len(out) == 1 and out[0].text == "39" and out[0].reasoning is None


def test_final_chunk_still_final_with_usage():
    out = _step(_line(done=True), True)
    assert out[0].final is True and out[0].finish_reason == "stop"


@respx.mock
def test_sync_stream_includes_reasoning():
    respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(200, text=NDJSON))
    chunks = list(OllamaProvider(base_url=BASE).complete_stream(
        CompletionRequest("kimi", MSGS, reasoning="on", include_reasoning=True)))
    assert "".join(c.text for c in chunks) == "391"
    assert "".join(c.reasoning or "" for c in chunks) == "let me think"


@respx.mock
def test_sync_stream_false_excludes_reasoning():
    # None preserves; this pin holds the
    # explicit opt-out side (include_reasoning=False).
    respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(200, text=NDJSON))
    chunks = list(OllamaProvider(base_url=BASE).complete_stream(
        CompletionRequest("kimi", MSGS, reasoning="on", include_reasoning=False)))
    assert "".join(c.text for c in chunks) == "391"
    assert all(c.reasoning is None for c in chunks)


@respx.mock
def test_async_stream_includes_reasoning():
    respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(200, text=NDJSON))

    async def go():
        p = OllamaProvider(base_url=BASE)
        return [c async for c in p.acomplete_stream(
            CompletionRequest("kimi", MSGS, reasoning="on", include_reasoning=True))]

    chunks = asyncio.run(go())
    assert "".join(c.text for c in chunks) == "391"
    assert "".join(c.reasoning or "" for c in chunks) == "let me think"


@respx.mock
def test_async_stream_false_excludes_reasoning():
    # None preserves; this pin holds the
    # explicit opt-out side (include_reasoning=False).
    respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(200, text=NDJSON))

    async def go():
        p = OllamaProvider(base_url=BASE)
        return [c async for c in p.acomplete_stream(CompletionRequest("kimi", MSGS, reasoning="on", include_reasoning=False))]

    chunks = asyncio.run(go())
    assert all(c.reasoning is None for c in chunks)
