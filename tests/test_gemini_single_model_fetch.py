"""Gemini: single-model metadata fetch.

GET /v1beta/models/{id} returns the one model's entry
(inputTokenLimit, outputTokenLimit, thinking, supportedGenerationMethods); an
unknown id is HTTP 404. Gemini declares supports_model_info_fetch so the 050
ladder's live step applies (the bundled rows alone were stale and carried no
max_output_tokens).
"""
from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock

import pytest

from llmkit.errors import LLMKitProviderError
from llmkit.capabilities import capabilities_of
from llmkit.providers.gemini import GeminiProvider

ENTRY = {
    "name": "models/gemini-3.8-flash",
    "displayName": "Gemini 3.8 Flash",
    "inputTokenLimit": 1048576,
    "outputTokenLimit": 65536,
    "thinking": True,
    "supportedGenerationMethods": ["generateContent", "countTokens"],
}


def _resp(status: int, payload: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload
    r.text = json.dumps(payload)
    return r


def _provider(resp: MagicMock) -> GeminiProvider:
    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.get.return_value = resp
    return p


def test_declares_single_model_fetch():
    # The flag is a field on the declaration object.
    assert capabilities_of(GeminiProvider).supports_model_info_fetch is True


def test_fetch_one_model_is_one_targeted_get():
    p = _provider(_resp(200, ENTRY))
    info = p.fetch_model_info("gemini-3.8-flash")
    assert info is not None
    assert info.id == "gemini-3.8-flash"
    assert info.max_output_tokens == 65536
    assert info.context_window == 1048576
    calls = p._transport._client.get.call_args_list
    assert len(calls) == 1
    assert str(calls[0].args[0]).endswith("/v1beta/models/gemini-3.8-flash")


def test_unknown_model_is_an_honest_none():
    p = _provider(_resp(404, {"error": {"status": "NOT_FOUND"}}))
    assert p.fetch_model_info("not-a-model") is None


def test_server_error_raises_not_none():
    p = _provider(_resp(500, {"error": {"message": "boom"}}))
    with pytest.raises(LLMKitProviderError):
        p.fetch_model_info("gemini-3.8-flash")


def test_second_call_is_cached():
    p = _provider(_resp(200, ENTRY))
    a = p.fetch_model_info("gemini-3.8-flash")
    b = p.fetch_model_info("gemini-3.8-flash")
    # The private-copy law: value-equal on the cache hit, but each
    # caller owns its rows -- never the cache's instances.
    assert a == b
    assert a is not b
    assert a.capabilities is not b.capabilities
    cached = p._fetch_info_cache["gemini-3.8-flash"]
    assert a is not cached and a.capabilities is not cached.capabilities
    assert p._transport._client.get.call_count == 1


def test_negative_result_is_not_cached_as_a_hit():
    p = _provider(_resp(404, {}))
    assert p.fetch_model_info("nope") is None
    p._transport._client.get.return_value = _resp(200, dict(ENTRY, name="models/nope"))
    assert p.fetch_model_info("nope") is not None


def test_list_models_full_hands_out_private_copies():
    # A caller mutating the returned rows must not poison the
    # provider's live cache (the private-copy law).
    p = _provider(_resp(200, {"models": [ENTRY]}))
    models = p.list_models_full()
    assert models[0].id == "gemini-3.8-flash"
    models[0].capabilities["vision"] = True
    models[0].raw["poison"] = True
    again = p.list_models_full()
    assert again[0].capabilities.get("vision") is False
    assert "poison" not in (again[0].raw or {})
    # The single-model GET returns the ENTRY body (the listing
    # container above is the listing endpoint's face, never this
    # GET's) -- a name-less body refuses typed under the id law.
    p._transport._client.get.return_value = _resp(200, ENTRY)
    fresh = p.fetch_model_info("gemini-3.8-flash")
    assert fresh.capabilities.get("vision") is False


def test_concurrent_first_fetch_pays_one_round_trip():
    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    calls = {"n": 0}
    lk = threading.Lock()

    def slow_get(url, **kw):
        with lk:
            calls["n"] += 1
        time.sleep(1.0)
        return _resp(200, ENTRY)

    p._transport._client.get.side_effect = slow_get
    begin = threading.Event()
    results = []

    def worker():
        begin.wait()
        results.append(p.fetch_model_info("gemini-3.8-flash"))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.15)  # the workers reach the flight gate together
    begin.set()
    for t in threads:
        t.join()
    # One GET total: the first caller pays it, the waiters take the
    # in-flight re-check (a waiter must not re-pay after the store).
    assert calls["n"] == 1, "concurrent first fetches must share one round trip"
    assert all(r is not None and r.id == "gemini-3.8-flash" for r in results)


def test_fetch_model_info_flight_lock_survives_a_failed_fetch():
    """The per-id flight lock is LONG-LIVED (the metadata seam's
    law): the holder never pops it in its finally -- a failed fetch
    leaves the lock registered and the NEXT call retries through
    the same lock."""
    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.get.side_effect = RuntimeError("no server")
    with pytest.raises(RuntimeError):
        p.fetch_model_info("gemini-3.8-flash")
    first_lock = p._fetch_inflight["gemini-3.8-flash"]
    with pytest.raises(RuntimeError):
        p.fetch_model_info("gemini-3.8-flash")
    assert p._fetch_inflight["gemini-3.8-flash"] is first_lock
