"""The cap and the message-size cap come from the client's resolved-info cache.

The engine looks at the client's cache on every call. A consumer who resolved the model (live window,
live output limit, consumer data) gets those facts on the very next call; a consumer who never resolved
gets the bare bundled ladder. The library never pays a round trip for this. The cap rides as an explicit
``output_cap`` keyword, only when a resolved row exists, so bare doubles keep working.
"""
from __future__ import annotations

import inspect

import pytest

from llmkit import ClientConfig, LLMClient, LLMKitRequestTooLargeError, Message, Role
from llmkit.model_info import ModelInfo

MSGS = [Message(Role.USER, "hi")]


class _Recorder:
    """A provider double that records the kwargs it receives (no **kw is NOT used here)."""

    provider_key = "anthropic"

    def __init__(self) -> None:
        self.kw: dict = {}

    def complete(self, request):
        model = request.model
        kw = {k: getattr(request, k) for k in ['options', 'format_schema', 'tools', 'tool_choice', 'seed', 'stop', 'reasoning', 'include_reasoning', 'output_cap', 'model_info', 'structured_output'] if getattr(request, k) is not None}
        from llmkit import ChatResponse
        self.kw = kw
        return ChatResponse(text="ok", raw={}, model=model, provider="anthropic", usage=None)

    def close(self):
        pass



def _client(provider, **cfg):
    c = LLMClient(config=ClientConfig(default_provider="anthropic", default_model="anthropic/claude-zz", **cfg))
    c.swap_provider("anthropic", provider)
    return c


def _resolve_to(monkeypatch, client, info):
    import llmkit.model_resolve as _mr

    monkeypatch.setattr(_mr, "resolve", lambda p, m, **kw: info)
    client.resolve_model_info("claude-zz", provider="anthropic")


def _info(**kw):
    return ModelInfo(id="claude-zz", provider="anthropic", **kw)


def test_no_resolve_means_no_cap_kwarg():
    rec = _Recorder()
    _client(rec).complete(MSGS)
    assert "output_cap" not in rec.kw



def test_resolved_row_sets_the_cap(monkeypatch):
    rec = _Recorder()
    c = _client(rec)
    _resolve_to(monkeypatch, c, _info(context_window=1_000_000, max_output_tokens=2000))
    c.complete(MSGS)
    assert rec.kw["output_cap"] == 2000          # the live output limit clamps the calculation


def test_resolved_window_changes_the_cap(monkeypatch):
    rec = _Recorder()
    c = _client(rec)
    _resolve_to(monkeypatch, c, _info(context_window=131_072))
    c.complete(MSGS)
    assert rec.kw["output_cap"] == 13107         # 10% of the resolved window, inside the band


def test_an_honest_negative_resolve_sends_no_kwarg(monkeypatch):
    rec = _Recorder()
    c = _client(rec)
    _resolve_to(monkeypatch, c, None)
    c.complete(MSGS)
    assert "output_cap" not in rec.kw


def test_message_cap_uses_the_resolved_window(monkeypatch):
    rec = _Recorder()
    c = _client(rec)
    big = [Message(Role.USER, "x" * 5000)]
    _resolve_to(monkeypatch, c, _info())          # resolved row, no window -> no cap
    c.complete(big)
    # request time resolves once per pair; drop the resolved-row
    # state (the cache, the outage memo and the serve counter) so the
    # next call re-resolves through the ladder.
    for _d in (c._resolved_model_info, c._last_known_row,
               c._standin_serves):
        _d.clear()
    _resolve_to(monkeypatch, c, _info(context_window=1000))   # 4 bytes/token -> 4000 bytes
    with pytest.raises(LLMKitRequestTooLargeError):
        c.complete(big)


# -- the payload builders take the explicit cap -----------------------------------------------

def test_openai_builder():
    from llmkit.providers.openai.convert import _build_payload

    p = _build_payload("gpt-5.6-sol", MSGS, stream=False, output_cap=1234)
    assert p["max_completion_tokens"] == 1234
    p = _build_payload("gpt-5.6-sol", MSGS, stream=False, output_cap=1234, options={"max_tokens": 9})
    assert p["max_completion_tokens"] == 9


def test_anthropic_builder():
    from llmkit.providers.anthropic.convert import _build_chat_payload

    assert _build_chat_payload("claude-zz", MSGS, output_cap=1234)["max_tokens"] == 1234
    assert _build_chat_payload("claude-zz", MSGS, output_cap=1234, options={"max_tokens": 9})["max_tokens"] == 9


def test_gemini_builder():
    from llmkit.providers.gemini.convert import _build_chat_payload

    assert _build_chat_payload("gemini-zz", MSGS, output_cap=1234)["generationConfig"]["maxOutputTokens"] == 1234


def test_ollama_builder():
    from llmkit.providers.ollama.payload import _build_chat_payload

    assert _build_chat_payload("zz", MSGS, stream=False, output_cap=1234)["options"]["num_predict"] == 1234
    assert _build_chat_payload("zz", MSGS, stream=False, output_cap=1234,
                               options={"num_predict": 9})["options"]["num_predict"] == 9


# -- every provider method that threads reasoning also threads output_cap --------------------

def _provider_classes():
    from llmkit.provider import LLMProvider
    from llmkit.providers.anthropic.provider import AnthropicProvider
    from llmkit.providers.gemini import GeminiProvider
    from llmkit.providers.mock import MockLLMProvider
    from llmkit.providers.ollama.provider import OllamaProvider
    from llmkit.providers.openai.provider import OpenAIProvider

    return [LLMProvider, AnthropicProvider, GeminiProvider, MockLLMProvider, OllamaProvider, OpenAIProvider]


@pytest.mark.parametrize("method", ["complete", "complete_stream", "acomplete", "acomplete_stream"])
def test_every_provider_method_accepts_output_cap(method):
    for cls in _provider_classes():
        params = inspect.signature(getattr(cls, method)).parameters
        assert "request" in params, f"{cls.__name__}.{method}"
    import dataclasses
    from llmkit.request import CompletionRequest
    f = {x.name: x for x in dataclasses.fields(CompletionRequest)}
    assert f["output_cap"].default is None
