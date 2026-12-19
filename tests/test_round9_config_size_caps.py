"""ClientConfig refuses a negative or None max_audio_bytes and a
negative max_message_bytes at construction with LLMKitConfigurationError: a negative cap rejects every non-empty
input; None breaks the len() comparison with a TypeError at call time."""
from __future__ import annotations

import pytest

from llmkit import ClientConfig, LLMKitConfigurationError

BASE = dict(default_provider="mock", default_model="mock/helmsman")


@pytest.mark.parametrize("kw", [
    {"max_audio_bytes": -1}, {"max_audio_bytes": 0}, {"max_audio_bytes": None}, {"max_audio_bytes": True},
    {"max_audio_bytes": "10"}, {"max_message_bytes": -5}, {"max_message_bytes": 0}, {"max_message_bytes": False},
    {"max_message_bytes": "10"},
])
def test_bad_size_caps_are_refused(kw):
    with pytest.raises(LLMKitConfigurationError, match=next(iter(kw))):
        ClientConfig(**BASE, **kw).validate()


@pytest.mark.parametrize("kw", [{"max_audio_bytes": 10}, {"max_message_bytes": 10}, {"max_message_bytes": None}, {}])
def test_good_size_caps_pass(kw):
    ClientConfig(**BASE, **kw).validate()


def test_the_client_constructor_refuses_a_bad_cap():
    from llmkit import LLMClient
    with pytest.raises(LLMKitConfigurationError, match="max_audio_bytes"):
        LLMClient(config=ClientConfig(**BASE), max_audio_bytes=-1)
