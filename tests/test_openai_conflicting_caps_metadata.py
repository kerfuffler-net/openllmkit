"""Two OpenAI wire faces: the conflicting-caps refusal and the
complete metadata translation.

The caps face: max_tokens and max_completion_tokens both map to one
wire key, so a caller passing both got whichever came later, silently.
Both at once is a caller mistake and is refused.
The metadata face: translate_openai_entry dropped the bundled
max_output_tokens and display_name, so list_models_full reported
incomplete metadata for OpenAI.
"""
from __future__ import annotations

import pytest

from llmkit import LLMKitRequestError, Message, Role
from llmkit.models import translate_openai_entry
from llmkit.providers.openai.convert import _build_payload

M = [Message(Role.USER, "hi")]


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-5-mini"])
def test_both_cap_keys_at_once_are_refused(model):
    with pytest.raises(LLMKitRequestError, match="max_tokens.*max_completion_tokens"):
        _build_payload(model, M, stream=False, options={"max_tokens": 50, "max_completion_tokens": 900})


@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
def test_either_cap_key_alone_still_works(key):
    p = _build_payload("gpt-4o-mini", M, stream=False, options={key: 77})
    assert p["max_tokens"] == 77


def test_translate_carries_the_bundled_output_limit_and_display_name():
    from llmkit.model_resolve import compose
    info = compose("openai", "gpt-4o", translate_openai_entry({"id": "gpt-4o"}))
    assert info.max_output_tokens == 16384
    assert info.display_name == "GPT-4o"


def test_translate_of_an_unknown_model_falls_back_to_the_id():
    from llmkit.model_resolve import compose
    info = compose("openai", "gpt-zz-unknown", translate_openai_entry({"id": "gpt-zz-unknown"}))
    assert info.max_output_tokens is None
    assert info.display_name == "gpt-zz-unknown"


@pytest.mark.parametrize("cap", [0, -1])
def test_non_positive_output_cap_is_refused(cap):
    with pytest.raises(LLMKitRequestError, match="positive"):
        _build_payload("gpt-4o-mini", M, stream=False, output_cap=cap)


@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
def test_non_positive_options_cap_is_refused(key):
    with pytest.raises(LLMKitRequestError, match="invalid"):
        _build_payload("gpt-4o-mini", M, stream=False, options={key: 0})
