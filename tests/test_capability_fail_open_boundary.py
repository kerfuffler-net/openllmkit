"""The capability check's fail-open face -- the explicit ``inherit``
opt-out (the default is fail-closed) -- must cover a provider error
raised while the model list is being CONSUMED (a lazy generator), and
an empty model list must not pass silently (a visible warning, like
every other fail-open)."""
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
        r = check_model_capability(
            "openai/gpt-4o-mini", COMPLETE_CAPABILITY,
            _Lazy(LLMKitProviderError("openai", 503, "boom")),
            policy="inherit")
    assert r == (True, "")
    assert any("fail-open" in rec.getMessage() for rec in caplog.records)


def test_an_oserror_mid_generator_fails_open():
    assert check_model_capability(
        "openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Lazy(OSError("reset")),
        policy="inherit") == (True, "")


def test_a_programming_error_mid_generator_still_surfaces():
    import pytest
    with pytest.raises(KeyError):
        check_model_capability("openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Lazy(KeyError("bug")))


def test_an_empty_model_list_passes_but_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        r = check_model_capability(
            "openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Empty(),
            policy="inherit")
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
            policy="inherit",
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


class _ImageModel:
    """A provider listing carrying one image-capable model entry.

    The entry's id rides the BARE form: the check compares against
    the model string's post-'/' half."""

    def list_models_full(self, provider=None):
        from types import SimpleNamespace

        return [SimpleNamespace(
            id="image-model", capabilities={"image_output": True})]


class _IntIds:
    """A broken provider whose entries carry non-string ids."""

    def list_models_full(self, provider=None):
        from types import SimpleNamespace

        return [
            SimpleNamespace(id=1, capabilities={}),
            SimpleNamespace(id=2, capabilities={}),
        ]


class _BoomList:
    """Refuses if the checker ever reaches the listing call."""

    def list_models_full(self, provider=None):
        raise AssertionError("listing ran for a malformed model string")


def test_image_generation_capability_is_checkable():
    """The exported IMAGE_GENERATION_CAPABILITY answers through the
    pre-flight like every other capability (its caps key rides the
    spellings table)."""
    from llmkit import IMAGE_GENERATION_CAPABILITY

    assert check_model_capability(
        "openai/image-model", IMAGE_GENERATION_CAPABILITY, _ImageModel(),
    ) == (True, "")


def test_malformed_model_string_refuses_typed():
    """A half-empty model string ('provider/', '/model') is a caller
    mistake, refused typed before any listing I/O."""
    import pytest
    from llmkit import LLMKitRequestError

    for bad in ("openai/", "/openai"):
        with pytest.raises(
            LLMKitRequestError, match="malformed model string"
        ):
            check_model_capability(bad, COMPLETE_CAPABILITY, _BoomList())


def test_non_string_model_id_degrades_visibly(caplog):
    """Non-string ids from a broken provider degrade visibly instead
    of raising inside the fuzzy matcher."""
    with caplog.at_level(logging.WARNING, logger="llmkit"):
        r = check_model_capability(
            "openai/gpt-4o-mini", COMPLETE_CAPABILITY, _IntIds(),
            policy="inherit")
    assert r == (True, "")
    assert any("non-string" in rec.getMessage() for rec in caplog.records)
