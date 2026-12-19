"""Wire the resolver into the four providers (spec 110 v2).

Builder pins: off/on/max (and the dict layer) land in each provider's wire
payload. Passthrough pins: every public path (sync/async x complete/stream)
hands `reasoning` to its payload builder -- several of these paths accepted
the kwarg and silently dropped it before this step.
"""
from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio

import pytest

from llmkit import Message, Role
from llmkit.errors import LLMKitRequestError, LLMKitNotSupportedError
from llmkit.providers.anthropic.convert import _build_chat_payload as anth_build
from llmkit.providers.openai.convert import _build_payload as oai_build
from llmkit.providers.gemini.convert import _build_chat_payload as gem_build
from llmkit.providers.ollama.payload import _build_chat_payload as oll_build
from llmkit.types import ResponseSchema

MSGS = [Message(Role.USER, "hi")]


# -- anthropic builder ------------------------------------------------------

def test_anthropic_unset_sends_nothing():
    p = anth_build("claude-opus-5", MSGS)
    assert "thinking" not in p and "output_config" not in p


def test_anthropic_opus5_on():
    p = anth_build("claude-opus-5", MSGS, reasoning="on")
    # D5: adaptive thinking asks for summarized display (else empty blocks)
    assert p["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert p["output_config"] == {"effort": "medium"}


def test_anthropic_opus5_off_and_max():
    assert anth_build("claude-opus-5", MSGS, reasoning="off")["thinking"] == {"type": "disabled"}
    assert anth_build("claude-opus-5", MSGS, reasoning="max")["output_config"] == {"effort": "max"}


def test_anthropic_fable_off_degrades_to_low_effort():
    p = anth_build("claude-fable-5", MSGS, reasoning="off")
    assert p["output_config"] == {"effort": "low"}
    assert p.get("thinking") != {"type": "disabled"}


def test_anthropic_haiku_off_sends_nothing():
    p = anth_build("claude-haiku-4-5-20251001", MSGS, reasoning="off")
    assert "thinking" not in p and "output_config" not in p


@pytest.mark.parametrize("level", ["on", "max"])
def test_anthropic_budget_always_below_max_tokens(level):
    p = anth_build("claude-haiku-4-5-20251001", MSGS, reasoning=level)
    assert p["thinking"]["type"] == "enabled"
    assert p["max_tokens"] > p["thinking"]["budget_tokens"]


def test_anthropic_caller_max_tokens_below_budget_is_refused():
    # per-call input validation.
    with pytest.raises(LLMKitRequestError):
        anth_build("claude-haiku-4-5-20251001", MSGS, reasoning={"budget_tokens": 4096},
                   options={"max_tokens": 2000})


def test_anthropic_effort_merges_with_structured_output_config():
    schema = ResponseSchema(name="x", strict=True, schema={
        "type": "object", "properties": {"a": {"type": "integer"}},
        "required": ["a"], "additionalProperties": False})
    p = anth_build("claude-opus-5", MSGS, reasoning="on", format_schema=schema)
    assert p["output_config"]["effort"] == "medium"
    assert "format" in p["output_config"]


def test_anthropic_reasoning_and_options_thinking_conflict():
    # per-call input validation.
    with pytest.raises(LLMKitRequestError):
        anth_build("claude-opus-5", MSGS, reasoning="on",
                   options={"thinking": {"type": "adaptive"}})


@pytest.mark.parametrize("bad", [True, False])
def test_anthropic_bool_refused(bad):
    with pytest.raises(LLMKitRequestError):
        anth_build("claude-opus-5", MSGS, reasoning=bad)


# -- openai builder ---------------------------------------------------------

def test_openai_unset_sends_nothing():
    assert "reasoning_effort" not in oai_build("gpt-5", MSGS, stream=False)


@pytest.mark.parametrize("model,level,expect", [
    ("gpt-5", "off", "minimal"), ("gpt-5", "on", "medium"), ("gpt-5", "max", "high"),
    ("gpt-6-sol", "off", "none"), ("gpt-6-sol", "max", "xhigh"),
])
def test_openai_levels(model, level, expect):
    assert oai_build(model, MSGS, stream=False, reasoning=level)["reasoning_effort"] == expect


def test_openai_stream_payload_carries_it_too():
    p = oai_build("gpt-5", MSGS, stream=True, reasoning="max")
    assert p["reasoning_effort"] == "high" and p["stream"] is True


def test_openai_explicit_effort():
    assert oai_build("gpt-5", MSGS, stream=False,
                     reasoning={"effort": "low"})["reasoning_effort"] == "low"
    with pytest.raises(LLMKitRequestError):
        oai_build("gpt-5", MSGS, stream=False, reasoning={"effort": "xhigh"})


def test_openai_non_reasoning_model_refuses():
    with pytest.raises(LLMKitNotSupportedError):
        oai_build("gpt-4o", MSGS, stream=False, reasoning="on")


def test_openai_bool_refused():
    with pytest.raises(LLMKitRequestError):
        oai_build("gpt-5", MSGS, stream=False, reasoning=True)


def test_prefixed_model_id_resolves_reasoning_key():
    # A client-face 'openai/gpt-5' id resolves through the openai
    # row lookup like the bare form (max_completion_tokens rides).
    payload = oai_build("openai/gpt-5", MSGS, stream=False)
    assert "max_completion_tokens" in payload
    assert "max_tokens" not in payload


def test_reasoning_model_refuses_stop_first_class():
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        oai_build("gpt-5", MSGS, stream=False,
                  reasoning="on", stop=["X"])


def test_reasoning_model_refuses_options_carried_stop():
    # The gate applies to whatever door the param arrives through.
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        oai_build("gpt-5", MSGS, stream=False,
                  reasoning="on", options={"stop": ["X"]})


# -- gemini builder ---------------------------------------------------------

def test_gemini_unset_sends_nothing():
    p = gem_build("gemini-3.8-flash", MSGS)
    assert "thinkingConfig" not in p.get("generationConfig", {})


@pytest.mark.parametrize("model,level,expect", [
    ("gemini-3.8-flash", "off", "low"), ("gemini-3.8-flash", "max", "high"),
    ("gemini-3.5-flash", "off", "minimal"), ("gemini-3.5-flash", "on", "medium"),
])
def test_gemini_levels(model, level, expect):
    p = gem_build(model, MSGS, reasoning=level)
    assert p["generationConfig"]["thinkingConfig"]["thinkingLevel"] == expect


def test_gemini_reasoning_and_options_thinkingconfig_conflict():
    # per-call input validation.
    with pytest.raises(LLMKitRequestError):
        gem_build("gemini-3.8-flash", MSGS, reasoning="on",
                  options={"thinkingConfig": {"thinkingLevel": "high"}})


def test_gemini_bool_refused():
    with pytest.raises(LLMKitRequestError):
        gem_build("gemini-3.8-flash", MSGS, reasoning=True)


# -- ollama builder ---------------------------------------------------------

def test_ollama_think_from_strings():
    assert oll_build("kimi", MSGS, stream=False, reasoning="on")["think"] is True
    assert oll_build("kimi", MSGS, stream=False, reasoning="max")["think"] is True
    assert oll_build("kimi", MSGS, stream=False, reasoning="off")["think"] is False
    assert "think" not in oll_build("kimi", MSGS, stream=False)


def test_ollama_bool_and_dict_refused():
    with pytest.raises(LLMKitRequestError):
        oll_build("kimi", MSGS, stream=False, reasoning=True)
    with pytest.raises(LLMKitRequestError):
        oll_build("kimi", MSGS, stream=False, reasoning={"effort": "low"})


# -- support flags ----------------------------------------------------------

def test_supports_reasoning_flags():
    from llmkit.providers.anthropic.provider import AnthropicProvider
    from llmkit.providers.gemini import GeminiProvider
    from llmkit.providers.ollama.provider import OllamaProvider
    from llmkit.providers.openai.provider import OpenAIProvider
    for cls in (AnthropicProvider, OpenAIProvider, GeminiProvider, OllamaProvider):
        assert cls.capabilities.reasoning is True, cls.__name__


# -- passthrough: every public path hands reasoning to its builder -----------

class _Stop(Exception):
    pass


def _spy(record):
    def spy(*a, **kw):
        record.append(kw)
        raise _Stop()
    return spy


def _drive(provider, path, model):
    kw = dict(reasoning="max")
    if path == "complete":
        provider.complete(CompletionRequest(model, MSGS, **kw))
    elif path == "complete_stream":
        list(provider.complete_stream(CompletionRequest(model, MSGS, **kw)))
    elif path == "acomplete":
        asyncio.run(provider.acomplete(CompletionRequest(model, MSGS, **kw)))
    else:
        async def go():
            async for _ in provider.acomplete_stream(CompletionRequest(model, MSGS, **kw)):
                pass
        asyncio.run(go())


PATHS = ["complete", "complete_stream", "acomplete", "acomplete_stream"]


@pytest.mark.parametrize("path", PATHS)
def test_anthropic_paths_pass_reasoning(path):
    from llmkit.providers.anthropic.provider import AnthropicProvider
    p = AnthropicProvider(api_key="k")
    rec: list = []
    p._build_payload_cached = _spy(rec)
    with pytest.raises(Exception):
        _drive(p, path, "claude-opus-5")
    assert rec and rec[0].get("reasoning") == "max", path


@pytest.mark.parametrize("path", PATHS)
def test_openai_paths_pass_reasoning(path, monkeypatch):
    import llmkit.providers.openai.provider as m
    from llmkit.providers.openai.provider import OpenAIProvider
    rec: list = []
    monkeypatch.setattr(m, "_build_complete_payload", _spy(rec))
    monkeypatch.setattr(m, "_openai_stream_prepare", _spy(rec))
    with pytest.raises(Exception):
        _drive(OpenAIProvider(api_key="k"), path, "gpt-5")
    assert rec and rec[0].get("reasoning") == "max", path


@pytest.mark.parametrize("path", PATHS)
def test_gemini_paths_pass_reasoning(path, monkeypatch):
    import llmkit.providers.gemini.provider as m
    from llmkit.providers.gemini import GeminiProvider
    rec: list = []
    monkeypatch.setattr(m, "_build_chat_payload", _spy(rec))
    with pytest.raises(Exception):
        _drive(GeminiProvider(api_key="k"), path, "gemini-3.8-flash")
    assert rec and rec[0].get("reasoning") == "max", path


@pytest.mark.parametrize("path", PATHS)
def test_ollama_paths_pass_reasoning(path, monkeypatch):
    import llmkit.providers.ollama.provider as m
    from llmkit.providers.ollama.provider import OllamaProvider
    rec: list = []
    monkeypatch.setattr(m, "_build_complete_payload", _spy(rec))
    for name in ("_build_chat_payload", "_build_stream_payload"):
        if hasattr(m, name):
            monkeypatch.setattr(m, name, _spy(rec))
    with pytest.raises(Exception):
        _drive(OllamaProvider(base_url="http://x:11434"), path, "kimi")
    assert rec and rec[0].get("reasoning") == "max", path
