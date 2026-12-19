"""The capability check's documented fail-open must
cover a provider error raised while the model list is being CONSUMED (a lazy generator), and an empty model
list must not pass silently (a visible warning, like every other fail-open)."""
from __future__ import annotations

import logging

from llmkit import COMPLETE_CAPABILITY, LLMKitProviderError
from llmkit.cli_helpers.capability import check_model_capability


class _Lazy:
    def __init__(self, exc):
        self.exc = exc

    def list_models_full(self, provider=None):
        def gen():
            yield from ()
            raise self.exc
        return gen()


class _Empty:
    def list_models_full(self, provider=None):
        return []


def test_a_provider_error_mid_generator_fails_open(caplog):
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        r = check_model_capability("openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Lazy(LLMKitProviderError("openai", 503, "boom")))
    assert r == (True, "")
    assert any("fail-open" in rec.getMessage() for rec in caplog.records)


def test_an_oserror_mid_generator_fails_open():
    assert check_model_capability("openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Lazy(OSError("reset"))) == (True, "")


def test_a_programming_error_mid_generator_still_surfaces():
    import pytest
    with pytest.raises(KeyError):
        check_model_capability("openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Lazy(KeyError("bug")))


def test_an_empty_model_list_passes_but_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        r = check_model_capability("openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Empty())
    assert r == (True, "")
    assert any("empty" in rec.getMessage() for rec in caplog.records)


def test_an_announced_unsupported_provider_fails_open(caplog):
    """A provider without a capabilities API announces the absence
    typed at call time (onnx serves local model files): the check
    degrades visibly -- the same skip face as every other fail-open
    -- and the model rides unverified. A broken provider still
    surfaces (the programming-error arm above)."""
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        r = check_model_capability(
            "onnx/whisper-base-en",
            COMPLETE_CAPABILITY,
            _Announcing(),
        )
    assert r == (True, "")
    assert any("unsupported" in rec.getMessage() for rec in caplog.records)


class _Announcing:
    """The onnx face: list_models_full is unsupported BY DESIGN,
    raising typed at CALL time (not mid-generator consumption)."""

    @staticmethod
    def list_models_full(provider=None):
        from llmkit import LLMKitNotSupportedError

        raise LLMKitNotSupportedError(
            "onnx", "model info",
            hint="list_models() carries the model ids")
