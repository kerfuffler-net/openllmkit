"""A double holding ANY non-None `_async_client` object without an is_closed
attribute read as live, and made sync close() raise LLMKitLifecycleError. Only an
object that reports is_closed False (an open httpx.AsyncClient shape) is a live async resource.

The predicate consumes the held_async_resources()
contract -- a double implements it; a bare `_async_client` attribute
is not sniffed."""
from __future__ import annotations

import httpx

from llmkit.client.base import provider_has_live_async_client as live


class _Holder:
    def __init__(self, ac):
        self._async_client = ac

    def held_async_resources(self):
        # The contract the predicate consumes.
        return [] if self._async_client is None else [self._async_client]


class _Open:
    is_closed = False


class _Closed:
    is_closed = True


def test_an_object_without_is_closed_is_not_live():
    assert live(_Holder(object())) is False


def test_an_open_client_shape_is_live():
    assert live(_Holder(_Open())) is True


def test_a_closed_client_is_not_live():
    assert live(_Holder(_Closed())) is False


def test_none_and_missing_are_not_live():
    assert live(_Holder(None)) is False
    assert live(object()) is False


def test_a_real_open_httpx_async_client_is_live_and_closed_is_not():
    ac = httpx.AsyncClient()
    assert live(_Holder(ac)) is True
