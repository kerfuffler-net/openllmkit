"""The provider config boundary types its timeout knobs."""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.provider import LLMProvider


class _P(LLMProvider):
    provider_key = "timeout-probe"

    def complete(self, request):
        raise NotImplementedError

    def embed(self, model, texts):
        raise NotImplementedError


def test_zero_timeout_refuses():
    with pytest.raises(LLMKitConfigurationError, match="timeout"):
        _P(timeout=0)


def test_stream_timeout_refuses():
    with pytest.raises(LLMKitConfigurationError, match="stream_timeout"):
        _P(stream_timeout=-5)


def test_bool_timeout_refuses():
    with pytest.raises(LLMKitConfigurationError, match="timeout"):
        _P(timeout=True)


def test_nan_and_inf_refuse():
    with pytest.raises(LLMKitConfigurationError):
        _P(timeout=float("nan"))
    with pytest.raises(LLMKitConfigurationError):
        _P(stream_connect_timeout=float("inf"))


def test_none_knobs_construct_as_unset():
    p = _P(timeout=None, stream_timeout=None, stream_connect_timeout=None)
    assert isinstance(p, _P)


def test_stream_connect_refuses():
    with pytest.raises(LLMKitConfigurationError, match="stream_connect_timeout"):
        _P(stream_connect_timeout=-1)


def test_non_numeric_timeout_refuses():
    with pytest.raises(LLMKitConfigurationError, match="timeout"):
        _P(timeout="300")


def test_none_timeout_builds_clients_at_the_documented_default():
    """A timeout=None provider constructs clients at the transport
    default the docstring documents, never httpx's Timeout(None)
    (which disables connect/read/write/pool timeouts entirely)."""
    import httpx

    p = _P(timeout=None)
    p._transport.init_client()
    assert p._transport.client().timeout == httpx.Timeout(300.0)


def test_none_timeout_async_face_resolves_too():
    """The lazy AsyncClient is the second construction face: its
    timeout resolves to the same documented default."""
    import httpx

    p = _P(timeout=None)
    ac = p._transport.async_client()
    assert ac.timeout == httpx.Timeout(300.0)


def test_set_timeout_builds_clients_at_the_confessed_value():
    import httpx

    p = _P(timeout=42.5)
    p._transport.init_client()
    assert p._transport.client().timeout == httpx.Timeout(42.5)
