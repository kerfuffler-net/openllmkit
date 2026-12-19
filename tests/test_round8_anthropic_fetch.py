"""Anthropic single-model fetch.

GET /v1/models/{id} returns one model's full
metadata and resolves aliases (claude-haiku-4-5 -> claude-haiku-4-5-20251001).
The 050 ladder's live step must apply to the primary provider:
- declared via supports_model_info_fetch
- absent model (404) -> None (honest negative, the ladder continues)
- transport / HTTP failure -> RAISE (the ladder degrades loudly)
- per-id instance cache (resolve-once law)
"""
import httpx
import pytest
import respx

from llmkit.errors import LLMKitError
from llmkit.model_resolve import resolve
from llmkit.capabilities import capabilities_of
from llmkit.providers.anthropic.provider import AnthropicProvider

BASE = "http://anthropic.test"

_ENTRY = {
    "type": "model",
    "id": "claude-haiku-4-5-20251001",
    "display_name": "Claude Haiku 4.5",
    "max_input_tokens": 200000,
    "max_tokens": 64000,
    "capabilities": {
        "image_input": {"supported": True},
        "pdf_input": {"supported": True},
    },
}


def _p() -> AnthropicProvider:
    return AnthropicProvider(
        api_key="k", base_url=BASE, allow_insecure_http=True
    )


def test_fetch_is_declared():
    # The flag is a field on the declaration object.
    assert capabilities_of(AnthropicProvider).supports_model_info_fetch is True


@respx.mock
def test_fetch_returns_live_metadata_and_resolves_alias():
    route = respx.get(f"{BASE}/v1/models/claude-haiku-4-5").mock(
        return_value=httpx.Response(200, json=_ENTRY))
    info = _p().fetch_model_info("claude-haiku-4-5")
    assert route.called
    assert info is not None
    assert info.id == "claude-haiku-4-5-20251001"
    assert info.context_window == 200000
    assert info.max_output_tokens == 64000
    # fetch returns the PARTIAL live row; the declared flags ride
    # the api_caps field and raw stays the provider payload verbatim.
    assert info.api_caps is not None and info.api_caps["vision"] is True
    assert info.raw == _ENTRY


@respx.mock
def test_absent_model_is_an_honest_none():
    respx.get(f"{BASE}/v1/models/nope").mock(
        return_value=httpx.Response(404, json={
            "type": "error",
            "error": {"type": "not_found_error", "message": "model: nope"}}))
    assert _p().fetch_model_info("nope") is None


@respx.mock
def test_server_error_raises_never_masquerades_as_absent():
    respx.get(f"{BASE}/v1/models/boom").mock(
        return_value=httpx.Response(500, json={
            "type": "error",
            "error": {"type": "api_error", "message": "boom"}}))
    with pytest.raises(LLMKitError):
        _p().fetch_model_info("boom")


@respx.mock
def test_transport_failure_raises_typed_error():
    respx.get(f"{BASE}/v1/models/down").mock(
        side_effect=httpx.ConnectError("refused"))
    with pytest.raises(LLMKitError):
        _p().fetch_model_info("down")


@respx.mock
def test_second_fetch_is_a_cache_hit():
    route = respx.get(f"{BASE}/v1/models/claude-haiku-4-5").mock(
        return_value=httpx.Response(200, json=_ENTRY))
    p = _p()
    p.fetch_model_info("claude-haiku-4-5")
    p.fetch_model_info("claude-haiku-4-5")
    assert route.call_count == 1


@respx.mock
def test_ladder_live_step_wins_for_anthropic():
    respx.get(f"{BASE}/v1/models/claude-haiku-4-5").mock(
        return_value=httpx.Response(200, json=_ENTRY))
    r = resolve("anthropic", "claude-haiku-4-5",
                fetch_hook=_p().fetch_model_info)
    assert r is not None and r.source == "live"
    assert r.id == "claude-haiku-4-5-20251001"


@respx.mock
def test_fetch_info_hands_out_private_copies():
    route = respx.get(f"{BASE}/v1/models/claude-haiku-4-5").mock(
        return_value=httpx.Response(200, json=_ENTRY))
    p = _p()
    a = p.fetch_model_info("claude-haiku-4-5")
    b = p.fetch_model_info("claude-haiku-4-5")
    # The private-copy law: value-equal on the cache hit, each
    # caller owns its rows -- the cache never leaks its instances.
    assert a == b
    assert a is not b
    assert a.capabilities is not b.capabilities
    cached = p._fetch_info_cache["claude-haiku-4-5"]
    assert a is not cached
    a.capabilities["poison"] = True
    c = p.fetch_model_info("claude-haiku-4-5")
    assert "poison" not in c.capabilities
    assert route.call_count == 1


@respx.mock
def test_negative_404_is_not_memoized():
    """The honest negative is NOT cached: a repeated 404 re-checks
    the server every time (the spec-111 law -- a model that appears
    mid-session must resolve without a client restart). A positive
    hit afterwards still pays the round trip it needs."""
    route = respx.get(f"{BASE}/v1/models/nope").mock(
        return_value=httpx.Response(404, json={
            "type": "error",
            "error": {"type": "not_found_error", "message": "model: nope"}}))
    p = _p()
    assert p.fetch_model_info("nope") is None
    assert p.fetch_model_info("nope") is None
    assert route.call_count == 2
    # No stored sentinel: the cache is value-cache only.
    assert "nope" not in p._fetch_info_cache
    # The model appears: the next call resolves it live.
    respx.get(f"{BASE}/v1/models/nope").mock(
        return_value=httpx.Response(200, json=dict(
            _ENTRY, id="nope")))
    info = p.fetch_model_info("nope")
    assert info is not None and info.id == "nope"
    # A hit is value-cached as always: the second read pays none.
    assert p.fetch_model_info("nope") is not None
    assert route.call_count == 3
