"""The provider DECLARES its async resources.

One explicit provider-contract method returns the async resources the provider currently holds; the client stops sniffing private implementation shapes (``_transport._async_client`` and the bare ``_async_client`` fallback). The predicate consumes the contract; the liveness judgment (an ``is_closed`` False shape) stays in the one leak-check predicate.
"""

from __future__ import annotations

from llmkit.client.base import provider_has_live_async_client as live
from llmkit.provider import LLMProvider


class _Open:
    """The shape of an open httpx.AsyncClient (the liveness marker)."""

    is_closed = False


class _Closed:
    is_closed = True


def test_the_contract_declares_from_the_transport() -> None:
    from llmkit.providers.ollama import OllamaProvider

    assert hasattr(LLMProvider, "held_async_resources")
    p = OllamaProvider()
    # Sync-only usage holds nothing.
    assert p.held_async_resources() == []
    # A created async client is declared by the base contract.
    p._transport._async_client = _Open()  # type: ignore[assignment]
    assert p.held_async_resources() == [p._transport._async_client]


def test_held_async_client_is_non_allocating() -> None:
    from llmkit.providers.ollama import OllamaProvider

    p = OllamaProvider()
    assert p._transport.held_async_client() is None
    # Reading state must NOT create it (unlike the lazy property).
    assert p._transport._async_client is None


def test_the_predicate_consumes_the_contract() -> None:
    class _Declares:
        def __init__(self, held):
            self._held = held

        def held_async_resources(self):
            return list(self._held)

    assert live(_Declares([_Open()])) is True
    assert live(_Declares([_Closed()])) is False
    assert live(_Declares([])) is False
    # A declared resource without the is_closed shape is not known-live.
    assert live(_Declares([object()])) is False


def test_the_predicate_stops_sniffing_private_shapes() -> None:
    # THE M5 pin: a double with a bare _async_client attribute and NO
    # contract method is not sniffed -- no declaration, nothing to leak.
    class _Sniffable:
        def __init__(self):
            self._async_client = _Open()

    assert live(_Sniffable()) is False


def test_a_bare_double_reads_as_nothing_to_leak() -> None:
    # The conservative default for objects outside the ABC (same
    # doctrine as capabilities_of): no contract method, no leak claim.
    assert live(object()) is False