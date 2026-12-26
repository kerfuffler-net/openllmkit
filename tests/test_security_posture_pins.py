"""The B3 security-posture cures, pinned: the client-seam transport
audit default-on at both build doors with its explicit opt-out (#04),
the gemini base_url allowlist with its confession knob (#45), and the
typed refusal of a completeness declaration that arrives without its
verdict frame (#50)."""
from __future__ import annotations

import logging

import pytest

from llmkit import ClientConfig, LLMClient, LLMKitConfigurationError
from llmkit.model_info import ModelInfo
from llmkit.model_resolve import compose
from llmkit.security import audit_provider_transport


class _Stub:
    """A minimal provider stand-in carrying the audit's read set."""

    def __init__(self, base_url="https://api.example.com", api_key="k",
                 allow_insecure_http=False):
        self.base_url = base_url
        self.api_key = api_key
        self.allow_insecure_http = allow_insecure_http

    def close(self):
        pass


def test_audit_refuses_cleartext_built_instance():
    with pytest.raises(LLMKitConfigurationError, match="allow_insecure_http"):
        audit_provider_transport(_Stub(base_url="http://api.example.com"))


def test_audit_rides_the_provider_knob():
    # The provider's own confession drives the verdict: an explicitly
    # knobbed cleartext endpoint was its constructor's choice.
    audit_provider_transport(
        _Stub(base_url="http://api.example.com", allow_insecure_http=True))


def test_audit_refuses_a_credentialed_endpointless_provider():
    # The checked contract: a credentialed provider whose endpoint is
    # not on the recognized attribute is refused typed at the audit --
    # api_key present, base_url absent; the credential must not ride an
    # endpoint the guard cannot read.
    class _CredentialedNoEndpoint:
        api_key = "sk-secret"

    with pytest.raises(LLMKitConfigurationError, match="api_key"):
        audit_provider_transport(_CredentialedNoEndpoint())


def test_audit_passes_a_credentialless_double():
    # A provider with no api_key carries no credential -- the guard
    # owes no verdict. A bare lifecycle double passes. A MagicMock
    # auto-vivifies api_key as a non-string, so it carries no
    # recognized credential either -- the isinstance(api_key, str)
    # check is what keeps registry and lifecycle doubles out of the
    # refusal arm.
    audit_provider_transport(object())

    from unittest.mock import MagicMock
    audit_provider_transport(MagicMock())


def test_construction_face_refuses_a_credentialed_endpointless_provider():
    # The same checked contract at the construction face: a concrete
    # provider that sets api_key but resolves no base_url refuses typed
    # when _init_client runs, before any transport is allocated.
    from llmkit.provider import LLMProvider
    from llmkit.types import ChatResponse

    class _CredentialedNoEndpoint(LLMProvider):
        provider_key = "credless"

        def __init__(self):
            super().__init__()
            self.api_key = "sk-test"

        def complete(self, request):
            return ChatResponse(
                text="ok", model=request.model, provider="credless")

    p = _CredentialedNoEndpoint()
    with pytest.raises(LLMKitConfigurationError, match="api_key"):
        p._init_client()


class _Guardless:
    """A registry entry whose constructor applies no transport guard."""

    def __init__(self):
        self.base_url = "http://remote.api"
        self.api_key = "k"
        self.allow_insecure_http = False

    def close(self):
        pass


def _register_guardless():
    from llmkit.providers import PROVIDER_REGISTRY

    saved = dict(PROVIDER_REGISTRY)
    PROVIDER_REGISTRY["guardless"] = _Guardless
    return saved


def _restore_registry(saved):
    from llmkit.providers import PROVIDER_REGISTRY

    PROVIDER_REGISTRY.clear()
    PROVIDER_REGISTRY.update(saved)


def test_build_door_audits_a_guardless_provider():
    saved = _register_guardless()
    try:
        client = LLMClient(
            provider_configs={"guardless": {"type": "guardless"}})
        with pytest.raises(LLMKitConfigurationError, match="cleartext"):
            client.get_provider("guardless")
    finally:
        _restore_registry(saved)


def test_the_knob_opts_out_of_the_seam_audit():
    saved = _register_guardless()
    try:
        client = LLMClient(
            provider_configs={"guardless": {"type": "guardless"}},
            enforce_transport_audit=False,
        )
        assert client.get_provider("guardless") is not None
    finally:
        _restore_registry(saved)


def test_client_ctor_kwarg_overrides_config():
    cfg = ClientConfig(enforce_transport_audit=True)
    client = LLMClient(config=cfg, enforce_transport_audit=False)
    assert client._enforce_transport_audit is False


def test_enforce_transport_audit_validates_bool():
    with pytest.raises(
        LLMKitConfigurationError, match="enforce_transport_audit",
    ):
        ClientConfig(enforce_transport_audit="yes").validate()


def test_enforce_transport_audit_defaults_on():
    assert ClientConfig().enforce_transport_audit is True


def test_swap_door_refuses_a_mutated_instance():
    from llmkit.providers.openai.provider import OpenAIProvider

    p = OpenAIProvider(api_key="sk-test",
                       base_url="https://api.openai.com")
    # Post-construction mutation: the ctor face saw https; the seam
    # audit sees what the cache would hold.
    p.base_url = "http://api.openai.com"
    client = LLMClient()
    with pytest.raises(LLMKitConfigurationError, match="cleartext"):
        client.swap_provider("openai", p)


def test_mock_builds_through_the_seam_audit():
    client = LLMClient(provider_configs={"mock": {"type": "mock"}})
    prov = client.get_provider("mock")
    assert prov is client.get_provider("mock")


# -- #45: the gemini base_url allowlist -----------------------------------

def test_gemini_custom_host_refused_by_default():
    from llmkit.providers.gemini.provider import GeminiProvider

    with pytest.raises(
        LLMKitConfigurationError, match="allow_custom_base_url",
    ):
        GeminiProvider(api_key="k",
                       base_url="https://gemini-proxy.example.com")


def test_gemini_official_host_passes():
    from llmkit.providers.gemini.provider import GeminiProvider

    p = GeminiProvider(
        api_key="k",
        base_url="https://generativelanguage.googleapis.com")
    assert p.base_url.endswith("googleapis.com")


def test_gemini_suffix_lookalike_refused():
    from llmkit.providers.gemini.provider import GeminiProvider

    with pytest.raises(
        LLMKitConfigurationError, match="allow_custom_base_url",
    ):
        GeminiProvider(api_key="k", base_url="https://evilgoogleapis.com")


def test_gemini_loopback_passes():
    from llmkit.providers.gemini.provider import GeminiProvider

    p = GeminiProvider(api_key="k", base_url="http://localhost:8000")
    assert p.base_url == "http://localhost:8000"
    # Loopback admission is by parsed IP, not string spelling.
    p2 = GeminiProvider(api_key="k", base_url="http://127.0.0.5:8000")
    assert p2.base_url == "http://127.0.0.5:8000"


def test_gemini_the_knob_confesses_with_warning(caplog):
    from llmkit.providers.gemini.provider import GeminiProvider

    with caplog.at_level(logging.WARNING, logger="llmkit.providers.gemini"):
        p = GeminiProvider(api_key="k",
                           base_url="https://gemini-proxy.example.com",
                           allow_custom_base_url=True)
    assert p.base_url == "https://gemini-proxy.example.com"
    assert any(
        "allow_custom_base_url" in r.getMessage()
        for r in caplog.records
        if r.name == "llmkit.providers.gemini"
    )


# -- #50: the exhaustive-without-frame refusal ----------------------------

def test_compose_refuses_exhaustive_without_frame():
    live = ModelInfo(id="m1", provider="openai",
                     api_caps=None, api_caps_exhaustive=True)
    with pytest.raises(LLMKitConfigurationError, match="api_caps"):
        compose("openai", "m1", live)


def test_compose_empty_exhaustive_verdict_still_wins():
    from llmkit.model_info import get_lookup

    lk = get_lookup("openai")
    mid = next(
        m.id for m in lk.iter_models()
        if m.context_window is not None
        and any(v is True
                for v in (m.raw or {}).get("capabilities", {}).values())
    )
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={}, api_caps_exhaustive=True)
    got = compose("openai", mid, live)
    # The verdict holds (no bundled True re-attaches) and the framed
    # path rides mode B -- the refusal arm above never fires on it.
    assert not any(v is True for v in got.capabilities.values())
    assert got.field_sources["capabilities"] == "live"


def test_compose_refuses_malformed_non_dict_frame():
    live = ModelInfo(id="m1", provider="openai",
                     api_caps=["completion"], api_caps_exhaustive=True)
    with pytest.raises(LLMKitConfigurationError, match="api_caps"):
        compose("openai", "m1", live)


def test_compose_non_exhaustive_ladder_ride_unchanged():
    live = ModelInfo(id="m1", provider="ollama",
                     api_caps={"vision": True}, api_caps_exhaustive=False)
    got = compose("ollama", "m1", live)
    assert got.capabilities["vision"] is True


def test_compose_refuses_non_dict_frame_non_exhaustive():
    # The malformed-frame refusal covers both modes: a hand-built
    # non-dict verdict never reaches the overlay arm.
    live = ModelInfo(id="m1", provider="openai",
                     api_caps=["completion"], api_caps_exhaustive=False)
    with pytest.raises(LLMKitConfigurationError, match="api_caps"):
        compose("openai", "m1", live)


def test_security_guard_refuses_malformed_url_typed():
    """urlparse raises ValueError on a malformed authority (an
    unbalanced IPv6 bracket form); the security guard converts it to
    the typed refusal every bad base_url gets -- never a bare
    ValueError from the guard itself."""
    from llmkit.security import _refuse_cleartext

    with pytest.raises(LLMKitConfigurationError, match="does not parse"):
        _refuse_cleartext("http://[::1", "k", allow_insecure_http=False)
