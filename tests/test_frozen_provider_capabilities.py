"""One frozen ProviderCapabilities declaration per provider.

The loose class flags (SUPPORTS_REASONING, SUPPORTS_STRUCTURED_OUTPUT_OVERRIDE, trust_unknown_models,
is_stub) are gone; the client reads one object. A provider (or bare double) with no declaration reads as
the conservative default (everything off) and is refused for knobs it never declared.
"""
from __future__ import annotations

import dataclasses

import pytest

from llmkit import LLMClient, Message, LLMKitNotSupportedError, ClientConfig, Role
from llmkit.provider import LLMProvider
from llmkit.capabilities import ProviderCapabilities, capabilities_of

MSGS = [Message(Role.USER, "hi")]
OLD_FLAGS = ("SUPPORTS_REASONING", "SUPPORTS_STRUCTURED_OUTPUT_OVERRIDE", "trust_unknown_models", "is_stub")


def test_the_declaration_is_frozen_and_conservative_by_default():
    c = ProviderCapabilities()
    assert (c.reasoning, c.structured_output_override, c.trusts_unknown_models, c.stub) == (False,) * 4
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.reasoning = True  # type: ignore[misc]


def test_base_class_declares_the_conservative_default():
    assert LLMProvider.capabilities == ProviderCapabilities()


def _cls(key):
    from llmkit.providers import PROVIDER_REGISTRY, _populate_registry
    if not PROVIDER_REGISTRY:
        _populate_registry()
    return PROVIDER_REGISTRY[key]


@pytest.mark.parametrize("key,expected", [
    # spec 040: the cached list call is
    # the ladder's live-list source -- declared on
    # openai/vllm/gemini/ollama/anthropic (the live-listing faces).
    ("openai", dict(reasoning=True, supports_model_list=True)),
    # Every provider-declared flag rides the object;
    # live-fetch and mode-B are declared fields, not class booleans.
    # reasoning_text: the transport
    # can RETURN thinking text (the capability the honest
    # degrade reads -- anthropic/gemini yes, openai chat
    # completions no; openai's row needs nothing: default False)
    ("anthropic", dict(reasoning=True, supports_model_info_fetch=True,
                       reasoning_text=True, supports_model_list=True)),
    ("gemini", dict(reasoning=True, supports_model_info_fetch=True,
                    reasoning_text=True, supports_model_list=True)),
    ("vllm", dict(reasoning=True, reasoning_text=True,
                  supports_model_list=True)),
    ("ollama", dict(reasoning=True, structured_output_override=True,
                    api_capabilities_exhaustive=True,
                    supports_model_info_fetch=True,
                    reasoning_text=True, supports_model_list=True)),
    ("mock", dict(trusts_unknown_models=True)),
])
def test_each_provider_declares_exactly_its_knobs(key, expected):
    assert _cls(key).capabilities == ProviderCapabilities(**expected)


def test_stub_providers_declare_stub():
    from llmkit.providers.stub import StubProvider
    assert StubProvider.capabilities == ProviderCapabilities(stub=True)


def test_old_flag_names_are_gone():
    from llmkit.providers.stub import StubProvider
    for cls in (LLMProvider, _cls("openai"), _cls("anthropic"), _cls("gemini"), _cls("ollama"), _cls("mock"), StubProvider):
        for flag in OLD_FLAGS:
            assert not hasattr(cls, flag), f"{cls.__name__}.{flag}"


def test_list_providers_keeps_its_entry_keys():
    from llmkit.providers import list_providers
    entries = {e["key"]: e for e in list_providers()}
    assert set(entries["mock"]) == {"key", "is_stub", "reason"}
    assert entries["mock"]["is_stub"] is False


def test_capabilities_of_bare_defaults_and_a_wrong_shape_refuses():
    class Bare:
        provider_key = "x"
    assert capabilities_of(Bare()) == ProviderCapabilities()

    class Odd:
        capabilities = "not a declaration"
    # A bare double with no attribute reads as everything-off; a
    # wrong-SHAPE declaration refuses typed at the reader, never a
    # silent degrade with no diagnostic.
    from llmkit.errors import LLMKitConfigurationError

    with pytest.raises(LLMKitConfigurationError, match="declares"):
        capabilities_of(Odd())


def test_a_bare_double_is_legal_but_refused_for_reasoning_and_structured_output():
    class Bare:
        provider_key = "anthropic"

        def complete(self, request):
            raise AssertionError("must be refused before the call")

        def close(self):
            pass

    c = LLMClient(config=ClientConfig(default_provider="anthropic", default_model="anthropic/claude-zz"))
    c.swap_provider("anthropic", Bare())
    with pytest.raises(LLMKitNotSupportedError):
        c.complete(MSGS, reasoning="on")
    with pytest.raises(LLMKitNotSupportedError):
        c.complete(MSGS, structured_output=True)


def test_a_declared_double_passes_the_guard():
    from llmkit import ChatResponse

    class Declared:
        provider_key = "anthropic"
        capabilities = ProviderCapabilities(reasoning=True)
        seen: dict = {}

        def complete(self, request):
            model = request.model
            kw = {k: getattr(request, k) for k in ['options', 'format_schema', 'tools', 'tool_choice', 'seed', 'stop', 'reasoning', 'include_reasoning', 'output_cap', 'model_info', 'structured_output'] if getattr(request, k) is not None}
            Declared.seen = kw
            return ChatResponse(text="ok", raw={}, model=model, provider="anthropic", usage=None)

        def close(self):
            pass

    c = LLMClient(config=ClientConfig(default_provider="anthropic", default_model="anthropic/claude-zz"))
    c.swap_provider("anthropic", Declared())
    assert c.complete(MSGS, reasoning="on").text == "ok"
    assert Declared.seen["reasoning"] == "on"


def test_not_supported_error_sets_message():
    # The base-class contract: every direct subclass exposes
    # .message -- a caller catching LLMKitError can always read it
    # without an AttributeError on this branch of the hierarchy.
    from llmkit.errors import LLMKitError, LLMKitNotSupportedError

    e = LLMKitNotSupportedError("anthropic", "embeddings", hint="try openai")
    assert e.message == "[anthropic] does not support embeddings -- try openai"
    assert isinstance(e, LLMKitError)


def test_declaration_flags_must_be_bool():
    # bool is an int subclass: a truthy 1 or "true" would ride every
    # capability check as True until one touched its identity -- the
    # constructor gate refuses non-bool flags typed.
    from llmkit.errors import LLMKitConfigurationError

    with pytest.raises(LLMKitConfigurationError, match="must be bool"):
        ProviderCapabilities(reasoning=1)
    with pytest.raises(LLMKitConfigurationError, match="must be bool"):
        ProviderCapabilities(reasoning="yes")
