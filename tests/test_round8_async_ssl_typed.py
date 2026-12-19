"""A raw ssl.SSLError on the ASYNC httpx path must become a typed, retryable LLMKitProviderError.

Downstream finding: a downstream consumer uses AsyncLLMClient.
A TLS record failure mid-read on the async httpx client escapes as a raw ssl.SSLError -- it is NOT an
httpx.HTTPError (httpx/httpcore map it on the sync path and on handshake errors, not on an async
mid-read failure) -- so llmkit's transport catch (httpx.HTTPError) missed it, the retry classifier never
saw it, and the harness reported 'model seam failed: SSLError'. Reproduced locally with a TLS server
that sends a corrupt record on a kept-alive connection. The damaged connection IS dropped from the pool
(request 3 opened a fresh connection and succeeded), so a retry recovers.
"""
from __future__ import annotations

import asyncio
import ssl

import httpx
import pytest

from llmkit.errors import LLMKitProviderError
from llmkit.providers.openai.provider import OpenAIProvider
from llmkit.retry import _is_retryable
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_template import astream_template, stream_template


def _bad_mac() -> ssl.SSLError:
    return ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac (_ssl.c:2713)")


def _provider_with_handler(handler) -> OpenAIProvider:
    p = OpenAIProvider(api_key="k")
    p._transport._async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return p


def test_apost_types_a_raw_ssl_error_as_a_retryable_provider_error():
    def handler(request):
        raise _bad_mac()

    p = _provider_with_handler(handler)

    async def go():
        await p._transport.apost("https://example.test/x", json={})

    with pytest.raises(LLMKitProviderError) as ei:
        asyncio.run(go())
    assert ei.value.status is None
    assert "transport error" in str(ei.value)
    assert "BAD_RECORD_MAC" in str(ei.value)
    assert isinstance(ei.value.__cause__, ssl.SSLError)
    assert _is_retryable(ei.value) is True


def test_apost_still_maps_httpx_errors_as_before():
    def handler(request):
        raise httpx.ConnectError("boom")

    p = _provider_with_handler(handler)

    async def go():
        await p._transport.apost("https://example.test/x", json={})

    with pytest.raises(LLMKitProviderError):
        asyncio.run(go())


def test_apost_does_not_swallow_unrelated_errors():
    def handler(request):
        raise KeyError("not a transport error")

    p = _provider_with_handler(handler)

    async def go():
        await p._transport.apost("https://example.test/x", json={})

    with pytest.raises(KeyError):
        asyncio.run(go())


class _RaisesOnEnter:
    def __init__(self, exc):
        self._exc = exc

    async def __aenter__(self):
        raise self._exc

    async def __aexit__(self, *a):
        return False


class _SyncRaisesOnEnter:
    def __init__(self, exc):
        self._exc = exc

    def __enter__(self):
        raise self._exc

    def __exit__(self, *a):
        return False


def _kw(open_stream):
    from llmkit.stream_template import StreamHooks

    return dict(
        provider_key="openai",
        method="complete_stream",
        messages=[{"role": "user", "content": "hi"}],
        hooks=StreamHooks(
            open_stream=open_stream,
            http_error=lambda resp: RuntimeError("http"),
            events=lambda resp: iter(()),
            step_fn=lambda e: [],
            stop_after=lambda: False,
            lifecycle=StreamLifecycle("openai"),
            final_chunk_fn=lambda: None,
        ),
    )


def test_async_stream_types_a_raw_ssl_error():
    from llmkit.messages import Message, Role

    kw = _kw(lambda: _RaisesOnEnter(_bad_mac()))
    kw["messages"] = [Message(Role.USER, "hi")]

    async def go():
        async for _ in astream_template(**kw):
            pass

    with pytest.raises(LLMKitProviderError) as ei:
        asyncio.run(go())
    assert ei.value.status is None
    assert "BAD_RECORD_MAC" in str(ei.value)
    assert isinstance(ei.value.__cause__, ssl.SSLError)


def test_sync_stream_control_still_types_a_raw_ssl_error():
    """Sync httpx wraps SSL errors itself, but a raw one reaching the template must be typed too."""
    from llmkit.messages import Message, Role

    kw = _kw(lambda: _SyncRaisesOnEnter(_bad_mac()))
    kw["messages"] = [Message(Role.USER, "hi")]
    with pytest.raises(LLMKitProviderError) as ei:
        list(stream_template(**kw))
    assert ei.value.status is None
    assert "BAD_RECORD_MAC" in str(ei.value)
