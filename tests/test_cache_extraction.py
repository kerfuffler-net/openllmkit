"""Cache-field extraction, all providers (the close-the-loop wiring).

Ruled: caching information is part of the response
contract -- a consumer wondering "what cache impact is my
strategy having" must be able to close the loop from TokenUsage
alone.

- Ollama CLOUD: prompt_eval_cached_count top-level (glm-5.2:cloud
  returned 28/29 then 10/29 across identical calls -- a real
  per-call signal). LOCAL: field absent (qwen3.8:27b) -> None.
- OpenAI: prompt_tokens_details.cached_tokens (automatic prompt
  cache).
- Gemini: usageMetadata.cachedContentTokenCount (explicit
  context cache).
- Anthropic: already wired (cache_read/creation_input_tokens);
  pinned here for completeness.

Pins cover non-streaming AND streaming final-snapshot paths.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
from llmkit.messages import Message

_MESSAGES = [Message(role="user", content="hi")]


def _ollama_provider():
    from llmkit.providers.ollama.provider import OllamaProvider
    return OllamaProvider(base_url="http://x:11434")


def _openai_provider():
    from llmkit.providers.openai.provider import OpenAIProvider
    return OpenAIProvider(api_key="***")


def _gemini_provider():
    from llmkit.providers.gemini import GeminiProvider
    return GeminiProvider(api_key="***")


def _anthropic_provider():
    from llmkit.providers.anthropic.provider import AnthropicProvider
    return AnthropicProvider(api_key="***")


class _FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload


def _patch_post(monkeypatch, provider, payload):
    monkeypatch.setattr(
        provider._transport, "post",
        lambda url, json=None, headers=None: _FakeResponse(payload),
    )


def test_ollama_cloud_cached_count_extracted(monkeypatch):
    """The live-verified cloud shape: prompt_eval_cached_count
    top-level lands in TokenUsage.cached_input_tokens."""
    p = _ollama_provider()
    payload = {
        "model": "glm-5.2:cloud",
        "message": {"role": "assistant", "content": "ok"},
        "done": True, "done_reason": "stop",
        "prompt_eval_count": 29, "eval_count": 462,
        "prompt_eval_cached_count": 28,
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("glm-5.2:cloud", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] == 28
    assert resp.usage["input_tokens"] == 29


def test_ollama_local_absent_field_is_none(monkeypatch):
    """The live-verified LOCAL shape: no prompt_eval_cached_count
    key at all -> honest None, never a guessed zero."""
    p = _ollama_provider()
    payload = {
        "model": "qwen3.8:27b-mtp-bf16",
        "message": {"role": "assistant", "content": "ok"},
        "done": True, "done_reason": "stop",
        "prompt_eval_count": 27, "eval_count": 300,
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("qwen3.8:27b-mtp-bf16", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] is None


def test_openai_cached_tokens_extracted(monkeypatch):
    """OpenAI's automatic cache signal, previously dropped by the
    stale 'leave as None' comment."""
    p = _openai_provider()
    payload = {
        "id": "x", "object": "chat.completion", "created": 1,
        "model": "gpt-5", "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }],
        "usage": {
            "prompt_tokens": 1000, "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 896},
        },
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("gpt-5", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] == 896


def test_openai_absent_details_is_none(monkeypatch):
    """Prompts under the cache threshold omit the field -> None."""
    p = _openai_provider()
    payload = {
        "id": "x", "object": "chat.completion", "created": 1,
        "model": "gpt-5", "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("gpt-5", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] is None


def test_gemini_cached_content_count_extracted(monkeypatch):
    """Gemini's explicit context-cache count lands in the field."""
    p = _gemini_provider()
    payload = {
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [{"text": "ok"}],
            },
            "finishReason": "STOP",
        }],
        "usageMetadata": {
            "promptTokenCount": 500,
            "candidatesTokenCount": 20,
            "cachedContentTokenCount": 400,
        },
        "modelVersion": "gemini-x",
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("gemini-x", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] == 400


def test_anthropic_cache_fields_pinned(monkeypatch):
    """Already-wired Anthropic extraction, pinned so the
    cross-provider contract can't silently regress."""
    p = _anthropic_provider()
    payload = {
        "id": "msg_x", "role": "assistant", "model": "claude-x",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 200,
            "output_tokens": 30,
            "cache_read_input_tokens": 150,
            "cache_creation_input_tokens": 50,
        },
    }
    _patch_post(monkeypatch, p, payload)
    resp = p.complete(CompletionRequest("claude-x", _MESSAGES))
    assert resp.usage is not None
    assert resp.usage["cached_input_tokens"] == 150
    assert resp.usage["cache_creation_input_tokens"] == 50


def test_openai_streaming_final_chunk_cache(monkeypatch):
    """The streaming final chunk (include_usage) carries the same
    prompt_tokens_details.cached_tokens -- streaming parity."""
    import json

    p = _openai_provider()
    events = [
        'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n',
        ("data: " + json.dumps({
            "choices": [],
            "usage": {
                "prompt_tokens": 1000, "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 950},
            },
        }) + "\n\n"),
        "data: [DONE]\n\n",
    ]
    wire = "\n".join(events)

    class _StreamResp:
        status_code = 200
        def iter_lines(self):
            return iter(wire.split("\n"))
        def read(self):
            pass

    class _Client:
        def stream(self, *a, **kw):
            import contextlib
            return contextlib.nullcontext(_StreamResp())

    monkeypatch.setattr(p._transport, "client", lambda: _Client())
    chunks = list(p.complete_stream(CompletionRequest("gpt-5", _MESSAGES)))
    finals = [c for c in chunks if c.usage]
    assert finals, "no usage chunk in the stream"
    assert finals[-1].usage["cached_input_tokens"] == 950


def test_ollama_streaming_final_snapshot_cache(monkeypatch):
    """Streaming final-snapshot parity: the done=true line with
    prompt_eval_cached_count lands in the terminal chunk's usage."""
    import json

    p = _ollama_provider()
    lines = [
        json.dumps({"model": "m", "message": {"content": "ok"}, "done": False}),
        json.dumps({
            "model": "m", "message": {"content": ""},
            "done": True, "done_reason": "stop",
            "prompt_eval_count": 29, "eval_count": 10,
            "prompt_eval_cached_count": 25,
        }),
        "",
    ]

    class _StreamResp:
        status_code = 200
        def iter_lines(self):
            return iter(lines)
        def read(self):
            pass

    class _Client:
        def stream(self, *a, **kw):
            import contextlib
            return contextlib.nullcontext(_StreamResp())

    monkeypatch.setattr(p._transport, "client", lambda: _Client())
    chunks = list(p.complete_stream(CompletionRequest("m", _MESSAGES)))
    finals = [c for c in chunks if c.usage]
    assert finals
    assert finals[-1].usage["cached_input_tokens"] == 25