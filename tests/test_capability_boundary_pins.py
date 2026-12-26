"""Capability-boundary pins: the pre-flight's caller-input law, its
malformed-capabilities face, the typed capability faces, and the
declaration-extension law.
"""

import dataclasses
from types import SimpleNamespace

import pytest

from llmkit.capabilities import ProviderCapabilities
from llmkit.cli_helpers.capability import check_model_capability
from llmkit.constants import EMBED_CAPABILITY
from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)


class _Client:
    """The pre-flight's one I/O face: list_models_full."""

    def __init__(self, entries):
        self._entries = entries
        self.calls = 0

    def list_models_full(self, provider):
        self.calls += 1
        return [
            SimpleNamespace(id=i, capabilities=c)
            for i, c in self._entries
        ]


def test_bare_string_validates_the_capability_name_before_any_io():
    # The name look-up is a caller-input face: it runs before the
    # model-string and policy short-circuits, so a bare string under
    # ``off`` cannot slip an unknown name past validation.
    client = _Client([])
    with pytest.raises(LLMKitRequestError, match="unknown capability"):
        check_model_capability(
            "local-model", "definitely-not-a-capability", client, policy="off")
    assert client.calls == 0


def test_prefixed_model_validates_the_name_before_the_listing_io():
    client = _Client([])
    with pytest.raises(LLMKitRequestError, match="unknown capability"):
        check_model_capability(
            "openai/m1", "definitely-not-a-capability", client)
    assert client.calls == 0


def test_bare_string_with_a_known_name_keeps_the_off_and_on_faces():
    client = _Client([])
    ok, _ = check_model_capability(
        "local-model", EMBED_CAPABILITY, client, policy="off")
    assert ok is True
    assert client.calls == 0
    ok, reason = check_model_capability(
        "local-model", EMBED_CAPABILITY, client, policy="on")
    assert ok is False
    assert "no provider prefix" in reason


def test_a_malformed_capabilities_row_reads_unverifiable():
    # A dict-LIKE or falsy non-dict capabilities face must never be
    # graded by the raw read: the reader refuses it visibly, at any
    # truthiness.
    from collections import UserDict

    ok, _ = check_model_capability(
        "openai/target", "embedding",
        _Client([("target", UserDict(embedding=False))]),
        policy="inherit")
    assert ok is True  # the visible skip face under inherit

    ok, reason = check_model_capability(
        "openai/target", "embedding",
        _Client([("target", [])]), policy="on")
    assert ok is False  # a falsy shape refuses too (no `or {}` grade)
    assert "malformed capabilities shape" in reason

    # A well-formed dict grades normally (the verdict face, not the guard).
    ok, _ = check_model_capability(
        "openai/target", "embedding",
        _Client([("target", {"embedding": True})]), policy="on")
    assert ok is True


def test_anthropic_structured_output_gap_refuses_not_supported():
    from llmkit.providers.anthropic.convert import (
        _check_structured_output_support,
    )

    class _Row:
        capabilities = {"structured_output": False}

    with pytest.raises(LLMKitNotSupportedError) as ei:
        _check_structured_output_support("claude-opus-4-1", _Row())
    assert "structured output" in ei.value.capability
    assert "claude-opus-4-1" in ei.value.hint

    class _Ok:
        capabilities = {"structured_output": True}

    assert _check_structured_output_support("claude-x/any", _Ok()) is None


def test_default_embed_refusal_uses_the_capability_constant():
    from llmkit.provider import LLMProvider

    class Minimal(LLMProvider):
        provider_key = "x"

        def complete(self, request):
            # Abstract on the ABC; embed()'s refusal is the face under test.
            raise AssertionError("complete() must not run here")

    with pytest.raises(LLMKitNotSupportedError) as ei:
        Minimal().embed("m", ["hello"])
    assert ei.value.capability == EMBED_CAPABILITY
    # The constant's vocabulary membership is the shared seam: the
    # pre-flight refuses unknown names from the same set.
    from llmkit.cli_helpers.capability import _CAPABILITY_KEYS
    assert EMBED_CAPABILITY in _CAPABILITY_KEYS


def test_gemini_listing_refuses_a_non_string_display_name():
    from llmkit.providers.gemini.models import translate_gemini_entry

    with pytest.raises(LLMKitProviderError, match="displayName"):
        translate_gemini_entry({
            "name": "models/gemini-x",
            "displayName": {"rogue": True},
            "supportedGenerationMethods": ["generateContent"],
        })


def test_onnx_composition_owns_the_declaration():
    from llmkit.providers.onnx.embedding_api import OnnxEmbeddingApi
    from llmkit.providers.onnx.provider import OnnxProvider

    assert OnnxProvider.capabilities == ProviderCapabilities(
        supports_embed_input_type=True)
    assert not hasattr(OnnxEmbeddingApi, "capabilities")


def test_responses_declaration_extends_the_parent_flagwise():
    from llmkit.providers.openai.provider import OpenAIProvider
    from llmkit.providers.openai_responses.provider import (
        OpenAIResponsesProvider,
    )

    parent = OpenAIProvider.capabilities
    sub = OpenAIResponsesProvider.capabilities
    assert sub.reasoning_text is True
    diff = [
        f.name
        for f in dataclasses.fields(parent)
        if getattr(parent, f.name) != getattr(sub, f.name)
    ]
    assert diff == ["reasoning_text"]
