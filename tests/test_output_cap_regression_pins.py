"""The default output cap is sent for Ollama and Gemini too.

Precedence: caller options > bundle value > calculated > bundle fallthrough. A cap is ALWAYS sent
(see tests/test_output_cap_policy.py for the policy and formula pins).
"""
from __future__ import annotations

from llmkit import Message, Role
from llmkit.output_cap import default_output_cap
from llmkit.providers.gemini.convert import _build_chat_payload as gemini_payload
from llmkit.providers.ollama.payload import _build_chat_payload as ollama_payload

MSGS = [Message(Role.USER, "hi")]


def _ollama(model: str, **kw):
    return ollama_payload(model, MSGS, stream=False, **kw)


def test_ollama_always_sends_the_resolved_cap():
    for model in ("qwen3.8", "qwen3.8:27b", "glm-5.2:cloud", "unknown-model-x"):
        assert _ollama(model)["options"]["num_predict"] == default_output_cap("ollama", model).tokens


def test_ollama_family_tag_resolves_like_the_base_name():
    assert _ollama("qwen3.8:27b")["options"]["num_predict"] == _ollama("qwen3.8")["options"]["num_predict"]


def test_ollama_caller_cap_wins():
    assert _ollama("qwen3.8", options={"num_predict": 100})["options"]["num_predict"] == 100


def test_ollama_max_tokens_option_maps_to_num_predict():
    opts = _ollama("qwen3.8", options={"max_tokens": 77})["options"]
    assert opts["num_predict"] == 77 and "max_tokens" not in opts


def test_ollama_other_options_survive_next_to_the_default():
    opts = _ollama("qwen3.8", options={"temperature": 0.2})["options"]
    assert opts == {"temperature": 0.2, "num_predict": default_output_cap("ollama", "qwen3.8").tokens}


def _gen(model: str, **kw):
    return gemini_payload(model, MSGS, **kw).get("generationConfig", {})


def test_gemini_always_sends_the_resolved_cap():
    for model in ("gemini-3.5-flash", "gemini-3.5-flash-001", "gemini-unknown-zz"):
        assert _gen(model)["maxOutputTokens"] == default_output_cap("gemini", model).tokens


def test_gemini_caller_cap_wins():
    assert _gen("gemini-3.5-flash", options={"max_tokens": 50})["maxOutputTokens"] == 50


def test_gemini_default_cap_rides_beside_other_options():
    gc = _gen("gemini-3.5-flash", options={"temperature": 0.3})
    assert gc["temperature"] == 0.3 and gc["maxOutputTokens"] == default_output_cap("gemini", "gemini-3.5-flash").tokens


def test_gemini_translate_stamps_no_placeholder_cap():
    from llmkit.providers.gemini.models import translate_gemini_entry

    info = translate_gemini_entry({"name": "models/gemini-3.5-flash"}, provider_key="gemini")
    assert info.default_max_tokens is None   # the bundle holds no uniform placeholder any more
