"""Small core fixes."""
from __future__ import annotations

import pytest

from llmkit import ClientConfig, LLMClient, Message, Role, estimate_tokens


# -- M10: the estimate's bounds always bracket its point value ------------------------------

@pytest.mark.parametrize("text", ["a", " ", "ok", "hi there", "x" * 7, "\n", "12", "é"])
def test_estimate_bounds_bracket_the_point_for_short_text(text):
    for model in (None, "claude-haiku-4-5", "acme-unknown"):
        est = estimate_tokens(text, model)
        assert 1 <= est.low <= est.tokens <= est.high, (text, model, est)


# -- M13: density.__all__ pins the whole surface the package re-exports ----------------------

def test_density_all_lists_every_public_function():
    import llmkit.density as d

    expected = {"TokenEstimate", "estimate_tokens", "bundled_scale", "learned_scale",
                "record_actual", "reset_learning", "seed_scale", "set_learning"}
    assert expected <= set(d.__all__)
    for name in d.__all__:
        assert hasattr(d, name)


# -- M1: a bytearray is one audio buffer, not a batch of integers ---------------------------

def test_onnx_transcribe_treats_a_single_bytearray_as_one_buffer(monkeypatch):
    from llmkit.providers.onnx.provider import OnnxProvider

    seen: list[bytes] = []

    class _Engine:
        def transcribe(self, data, language=None):
            seen.append(data)
            return ("text", "en", 1.0, None)

    p = OnnxProvider.__new__(OnnxProvider)
    monkeypatch.setattr(OnnxProvider, "_transcriber_for", lambda self, model: _Engine())
    out = p.transcribe("whisper-tiny", bytearray(b"RIFFdata"))
    assert seen == [b"RIFFdata"]
    assert not isinstance(out, list)


# -- M14 / D6: oversize content is its own error, not a configuration error ------------------

def test_request_too_large_error_is_not_a_configuration_error():
    from llmkit import LLMKitConfigurationError, LLMKitError, LLMKitRequestTooLargeError

    assert issubclass(LLMKitRequestTooLargeError, LLMKitError)
    assert not issubclass(LLMKitRequestTooLargeError, LLMKitConfigurationError)


def test_oversize_message_raises_request_too_large(mock_config):
    from llmkit import LLMKitRequestTooLargeError

    client = LLMClient(config=ClientConfig(default_provider="mock", default_model="mock/x",
                                           max_message_bytes=10))
    with pytest.raises(LLMKitRequestTooLargeError, match=r"messages\[0\]"):
        client.complete([Message(Role.USER, "x" * 50)])


def test_oversize_audio_raises_request_too_large():
    from llmkit import LLMKitRequestTooLargeError

    client = LLMClient(config=ClientConfig(default_provider="mock", default_model="mock/x",
                                           max_audio_bytes=10))
    with pytest.raises(LLMKitRequestTooLargeError, match="audio"):
        client.transcribe(b"x" * 50, model="mock/x")
