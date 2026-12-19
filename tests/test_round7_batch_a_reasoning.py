"""Batch A red pins: reasoning/include_reasoning must never be
silently dropped; each pin names the report item it covers."""
from llmkit.request import CompletionRequest
import inspect
import json

import httpx
import pytest
import respx

import llmkit
from llmkit.messages import Message
from llmkit.provider import LLMProvider
from llmkit.providers.ollama.provider import OllamaProvider
from llmkit.providers.openai.provider import OpenAIProvider

AXES = ("reasoning", "include_reasoning")


def _msgs():
    return [Message(role="user", content="hi")]


def _has_axes(fn):
    import dataclasses
    params = inspect.signature(fn).parameters
    fields = {f.name for f in dataclasses.fields(CompletionRequest)}
    if "request" not in params:
        return list(AXES)
    return [a for a in AXES if a not in fields]


# -- High 5: base async surface matches the sync surface -------------

def test_base_acomplete_declares_reasoning_axes():
    assert _has_axes(LLMProvider.acomplete) == []


def test_base_acomplete_stream_declares_reasoning_axes():
    assert _has_axes(LLMProvider.acomplete_stream) == []


# -- High 3: OpenAI streaming accepts the base-contract kwargs --------

def test_openai_complete_stream_declares_reasoning_axes():
    assert _has_axes(OpenAIProvider.complete_stream) == []


# -- Medium 35: Ollama streaming accepts the axes ---------------------

def test_ollama_complete_stream_declares_reasoning_axes():
    assert _has_axes(OllamaProvider.complete_stream) == []


def test_ollama_acomplete_stream_declares_reasoning_axes():
    assert _has_axes(OllamaProvider.acomplete_stream) == []


# -- High 1: async client refuses unsupported reasoning loud ----------

@pytest.mark.asyncio
async def test_async_client_refuses_reasoning_on_unsupported_provider():
    c = llmkit.AsyncLLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))
    with pytest.raises(Exception) as e:
        await c.acomplete(_msgs(), reasoning=True)
    assert "reasoning" in str(e.value) \
        or "NotSupported" in type(e.value).__name__


# -- High 13: Ollama async forwards reasoning and strips on request ---

_OLLAMA_REPLY = {"message": {"role": "assistant", "content": "a",
                             "thinking": "deliberate"}, "done": True}


@pytest.mark.asyncio
@respx.mock
async def test_ollama_acomplete_sends_think_top_level():
    route = respx.post("http://x:11434/api/chat").mock(
        return_value=httpx.Response(200, json=_OLLAMA_REPLY))
    p = OllamaProvider(base_url="http://x:11434")
    await p.acomplete(CompletionRequest("kimi", _msgs(), reasoning="on"))
    body = json.loads(route.calls.last.request.content)
    assert body.get("think") is True


@pytest.mark.asyncio
@respx.mock
async def test_ollama_acomplete_strips_reasoning_when_excluded():
    respx.post("http://x:11434/api/chat").mock(
        return_value=httpx.Response(200, json=_OLLAMA_REPLY))
    p = OllamaProvider(base_url="http://x:11434")
    resp = await p.acomplete(CompletionRequest("kimi", _msgs(), reasoning="on",
                             include_reasoning=False))
    assert resp.reasoning is None
