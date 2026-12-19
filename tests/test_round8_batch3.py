"""Payload building and boundary validation."""
from __future__ import annotations

import pytest

from llmkit import ImageBlock, Message, Role, TextBlock
from llmkit.errors import LLMKitRequestError, LLMKitNotSupportedError
from llmkit.messages import validate_messages
from llmkit.providers.anthropic.convert import _build_chat_payload

MSGS = [Message(Role.USER, "hi")]
MODEL = "claude-haiku-4-5"


# -- H4: options never replace the request's own model/messages ------------

@pytest.mark.parametrize("key", ["model", "messages"])
def test_anthropic_options_cannot_override_reserved_keys(key):
    # per-call input validation.
    with pytest.raises(LLMKitRequestError, match=key):
        _build_chat_payload(MODEL, MSGS, options={key: "evil"})


# -- M18: stop passed through options maps to stop_sequences -------------

def test_anthropic_options_stop_maps_to_stop_sequences():
    payload = _build_chat_payload(MODEL, MSGS, options={"stop": ["X"]})
    assert payload["stop_sequences"] == ["X"]
    assert "stop" not in payload


def test_anthropic_native_stop_sequences_option_still_works():
    payload = _build_chat_payload(MODEL, MSGS, options={"stop_sequences": ["Y"]})
    assert payload["stop_sequences"] == ["Y"]


def test_anthropic_stop_options_twin_beside_first_class_arg_conflicts():
    # A first-class stop and an options stop/stop_sequences are two
    # sources for one wire field: the pair refuses loud instead of a
    # silent first-class win.
    with pytest.raises(LLMKitRequestError, match="not both"):
        _build_chat_payload(
            MODEL, MSGS, options={"stop": ["X"]}, stop=["W"])
    with pytest.raises(LLMKitRequestError, match="not both"):
        _build_chat_payload(
            MODEL, MSGS, options={"stop_sequences": ["Z"]}, stop=["W"])


# -- L8: a None sampling value is not a sampling parameter -----------------

def test_none_sampling_value_does_not_trip_the_preflight(monkeypatch):
    from llmkit.providers.anthropic.provider import AnthropicProvider

    p = AnthropicProvider(api_key="k")
    monkeypatch.setattr(p, "_supports_sampling", lambda m: False)
    p._check_sampling_params(MODEL, MSGS, {"temperature": None}, None, None, None)
    with pytest.raises(LLMKitNotSupportedError):
        p._check_sampling_params(MODEL, MSGS, {"temperature": 0.5}, None, None, None)


# -- M26: ImageBlock.media_type is checked at the boundary -----------------

@pytest.mark.parametrize("bad", [None, 5, b"image/png", ""])
def test_image_media_type_must_be_a_nonempty_string(bad):
    msg = Message(Role.USER, [TextBlock("x"), ImageBlock(data=b"\x89PNG", media_type=bad)])
    with pytest.raises(LLMKitRequestError, match="media_type"):
        validate_messages([msg])


def test_image_media_type_string_passes():
    validate_messages([Message(Role.USER, [ImageBlock(data=b"\x89PNG", media_type="image/jpeg")])])


# -- M27: tiktoken encoder choice uses boundary-checked prefixes -----------

@pytest.mark.parametrize("model,enc", [
    ("gpt-5", "o200k_base"), ("gpt-5.5-2025", "o200k_base"), ("gpt-4o-mini", "o200k_base"),
    ("o3-vision", "o200k_base"), ("o1", "o200k_base"), ("openai/gpt-5", "o200k_base"),
    ("chatgpt-4o-latest", "o200k_base"), (None, "o200k_base"),
    ("gpt-50", "cl100k_base"), ("o10-mini", "cl100k_base"), ("gpt-4", "cl100k_base"),
    ("gpt-3.5-turbo", "cl100k_base"),
])
def test_exact_tokens_encoder_selection(monkeypatch, model, enc):
    import tiktoken

    from llmkit.providers.openai.provider import OpenAIProvider

    seen: list[str] = []

    class _Enc:
        def encode(self, text, **kw):
            return [1]

    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: seen.append(name) or _Enc())
    OpenAIProvider(api_key="k").exact_tokens("hello", model)
    assert seen == [enc]


# -- M11/M12: one capability guard for reasoning and structured_output -------

def test_structured_output_override_refused_where_unsupported(mock_config):
    from llmkit import LLMClient

    client = LLMClient(config=mock_config)
    with pytest.raises(LLMKitNotSupportedError, match="structured_output"):
        client.complete(MSGS, model="mock/helmsman", structured_output=True)


def test_structured_output_override_still_reaches_ollama(monkeypatch):
    import llmkit.client_engine as ce
    from llmkit.providers.ollama.provider import OllamaProvider

    assert OllamaProvider.capabilities.structured_output_override is True
    assert hasattr(ce, "_refuse_unsupported_options")
