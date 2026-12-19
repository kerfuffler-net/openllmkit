"""End-to-end: one injected bad-record-MAC failure through AsyncLLMClient.acomplete is retried.

Downstream finding: a raw ssl.SSLError on the async httpx
path killed the turn. This drives the REAL stack (AsyncLLMClient -> retry loop -> OpenAIProvider ->
transport -> httpx) with a transport that raises the error once, then answers. The retry must succeed
on the second attempt. A control proves a non-retryable error is still not retried.
"""
from __future__ import annotations

import ssl

import httpx
import pytest

from llmkit import COMPLETE_CAPABILITY, AsyncLLMClient, Message, Role
from llmkit.errors import LLMKitProviderError

pytestmark = pytest.mark.usefixtures("_mock_env")

OK_BODY = {
    "id": "x", "object": "chat.completion", "model": "gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "recovered"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


def _bad_mac() -> ssl.SSLError:
    return ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac (_ssl.c:2713)")


def _client(monkeypatch, handler, **kw):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    client = AsyncLLMClient(default_provider="openai", default_retries=kw.get("retries", 3),
                            retry_backoff=0.01, retry_budget=1.0)
    provider, _ = client._resolve("openai/gpt-4o-mini", capability=COMPLETE_CAPABILITY)
    provider._transport._async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_one_bad_mac_is_retried_and_the_second_attempt_succeeds(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise _bad_mac()
        return httpx.Response(200, json=OK_BODY)

    client = _client(monkeypatch, handler)
    resp = await client.acomplete([Message(Role.USER, "hi")], model="openai/gpt-4o-mini")
    assert resp.text == "recovered"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_persistent_bad_mac_exhausts_retries_as_a_typed_error(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        raise _bad_mac()

    client = _client(monkeypatch, handler, retries=2)
    with pytest.raises(LLMKitProviderError) as ei:
        await client.acomplete([Message(Role.USER, "hi")], model="openai/gpt-4o-mini")
    assert "BAD_RECORD_MAC" in str(ei.value)
    assert len(calls) == 3          # first try + 2 retries, then it gives up typed


@pytest.mark.asyncio
async def test_a_401_is_still_not_retried(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    client = _client(monkeypatch, handler)
    with pytest.raises(Exception):
        await client.acomplete([Message(Role.USER, "hi")], model="openai/gpt-4o-mini")
    assert len(calls) == 1
