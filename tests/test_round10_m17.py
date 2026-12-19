"""ONE capability-declaration surface.

ProviderCapabilities carries EVERY provider-declared flag; the three class-level booleans (api_capabilities_exhaustive, supports_embed_input_type, supports_model_info_fetch) are DELETED -- one place to declare, one place to read. No convenience properties: the names die entirely (the no-shims law); every read goes through the object.
"""

from __future__ import annotations

from llmkit.provider import LLMProvider
from llmkit.capabilities import ProviderCapabilities, capabilities_of


def test_the_object_carries_every_flag() -> None:
    caps = ProviderCapabilities()
    # The three consolidated fields, conservative defaults.
    assert caps.api_capabilities_exhaustive is False
    assert caps.supports_embed_input_type is False
    assert caps.supports_model_info_fetch is False


def test_the_class_booleans_are_gone() -> None:
    # No flag outside the object. Both the ABC and
    # every provider subclass declare through ProviderCapabilities.
    assert not hasattr(LLMProvider, "api_capabilities_exhaustive")
    assert not hasattr(LLMProvider, "supports_embed_input_type")
    assert not hasattr(LLMProvider, "supports_model_info_fetch")


def test_ollama_declares_mode_b_and_live_fetch() -> None:
    from llmkit.providers.ollama import OllamaProvider

    caps = capabilities_of(OllamaProvider)
    assert caps.api_capabilities_exhaustive is True
    assert caps.supports_model_info_fetch is True
    assert caps.reasoning is True
    assert caps.structured_output_override is True


def test_the_fetch_providers_declare_through_the_object() -> None:
    from llmkit.providers.anthropic import AnthropicProvider
    from llmkit.providers.gemini import GeminiProvider

    assert capabilities_of(AnthropicProvider).supports_model_info_fetch is True
    assert capabilities_of(GeminiProvider).supports_model_info_fetch is True


def test_onnx_declares_embed_input_type() -> None:
    from llmkit.providers.onnx import OnnxProvider

    assert capabilities_of(OnnxProvider).supports_embed_input_type is True


def test_reads_go_through_the_object() -> None:
    # No convenience properties (the no-shims law): the names are
    # gone from the ABC AND from every subclass; every read goes
    # through the declaration object.
    from llmkit.providers.ollama import OllamaProvider

    p = OllamaProvider()
    assert not hasattr(p, "api_capabilities_exhaustive")
    assert not hasattr(p, "supports_model_info_fetch")
    assert not hasattr(LLMProvider, "api_capabilities_exhaustive")
    assert "api_capabilities_exhaustive" not in OllamaProvider.__dict__
    assert p.capabilities.api_capabilities_exhaustive is True
    assert p.capabilities.supports_model_info_fetch is True


def test_embed_input_type_refusal_reads_the_object() -> None:
    # The engine's refusal seam reads the declaration object; a
    # provider that never declared it still refuses loudly.
    from llmkit.client_engine import _require_input_type_support

    class _Undeclared:
        capabilities = ProviderCapabilities()

    class _Declared:
        capabilities = ProviderCapabilities(supports_embed_input_type=True)

    _require_input_type_support(_Declared(), "query")  # no raise
    try:
        _require_input_type_support(_Undeclared(), "query")
    except Exception as e:
        assert "input_type" in str(e)
    else:
        raise AssertionError("refusal missing: undeclared provider accepted")