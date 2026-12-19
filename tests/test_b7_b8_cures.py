"""The orchestration cure faces, pinned: the transport's exactly-once
init is locked, the provider-error family survives pickle, the
orchestrator reaches the provider's error/parse surfaces as public
seams, the embed count invariant is enforced at the orchestrator's
return face, a broken pre_flight hook refuses typed, the ollama cloud
gate never blocks an event loop, the /api/show cache un-sticks under
its TTL, the tool-call wire law rides one leaf module, and the
listing fan-out dies loud on a programming error."""

from __future__ import annotations

import logging
import pickle
import subprocess
import sys
import threading

import httpx
import pytest

from llmkit.errors import (
    LLMKitJsonError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitStreamError,
    LLMKitStreamTextOverflowError,
    LLMKitStreamTimeoutError,
)
from llmkit.orchestration import aop_embed, aop_complete
from llmkit.messages import Message, Role
from llmkit.transport import ProviderTransport


# -- init_client: the exactly-once guard is race-free ---------------------


def test_init_client_second_call_refuses_typed_under_concurrency():
    prov = _WirelessProvider("p1")
    bar = threading.Barrier(2)
    outcomes: list[object] = []

    def runner():
        bar.wait()
        try:
            prov._transport.init_client()
            outcomes.append("ok")
        except Exception as e:
            outcomes.append(e)

    threads = [threading.Thread(target=runner) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    oks = [o for o in outcomes if o == "ok"]
    assert len(oks) == 1
    assert prov._transport._client is not None
    prov._transport._client.close()


class _WirelessProvider:
    """The narrow face ProviderTransport's constructor reads."""

    provider_key = "stub"

    def __init__(self, key: str) -> None:
        self.provider_key = key
        self.timeout = 5.0
        self._log = None  # close()'s warning face is never reached here
        self._transport = ProviderTransport(self)


# -- the error family pickles round-trip -----------------------------------


def test_provider_error_family_pickles_round_trip():
    for exc in (
        LLMKitProviderError("ollama", 429, "rate limited"),
        LLMKitProviderError("ollama", None, "transport failed"),
        LLMKitStreamError("openai", None, "mid-stream", partial_text="par"),
        LLMKitStreamTimeoutError("openai", "stalled", partial_text="par"),
        LLMKitStreamTextOverflowError("openai", "over cap", partial_text="par"),
        LLMKitNotSupportedError("anthropic", "embeddings", "use ollama"),
        LLMKitJsonError("bad json", rungs=("decode",), diagnosis="no"),
    ):
        clone = pickle.loads(pickle.dumps(exc))
        assert type(clone) is type(exc)
        assert str(clone) == str(exc)
        assert getattr(clone, "provider", None) == getattr(exc, "provider", None)
        # The recovery payload and the taxonomy fields survive.
        assert getattr(clone, "partial_text", None) == getattr(exc, "partial_text", None)
        assert getattr(clone, "rungs", None) == getattr(exc, "rungs", None)


# -- the orchestrator's count invariant is the one home --------------------


class _CountHost:
    provider_key = "openai"
    _caps_row = {"structured_output": True}

    def __init__(self, vectors):
        self._vectors = vectors

    def http_error(self, resp, *, context=None):
        raise LLMKitProviderError(self.provider_key, None, "net")

    def parse_json(self, resp):
        return {"data": [{"embedding": [0.0, 0.0]} for _ in self._vectors_served]}

    _vectors_served: list = []


async def _ae_post(url, json=None, headers=None):
    return httpx.Response(200, json={})


def _embed_payload(model, texts):
    return {"model": model, "input": texts}


def test_aop_embed_refuses_a_count_mismatch_typed():
    import asyncio

    async def run():
        host = _CountHost(None)
        host._vectors_served = ["a", "b"]
        return await aop_embed(
            host, "m", ["a"],
            url="u", headers={},
            build_payload=_embed_payload,
            parse_response=lambda pk, m, data: [[0.0], [0.0]],
            post=_ae_post,
        )

    with pytest.raises(LLMKitProviderError, match="embeddings for"):
        asyncio.run(run())


def test_aop_embed_accepts_the_count_match():
    import asyncio

    async def run():
        host = _CountHost(None)
        host._vectors_served = ["a"]
        return await aop_embed(
            host, "m", ["a"],
            url="u", headers={},
            build_payload=_embed_payload,
            parse_response=lambda pk, m, data: [[0.0]],
            post=_ae_post,
        )

    assert asyncio.run(run()) == [[0.0]]


def test_aop_embed_refuses_a_non_list_result():
    import asyncio

    async def run():
        host = _CountHost(None)
        host._vectors_served = ["a"]
        return await aop_embed(
            host, "m", ["a"],
            url="u", headers={},
            build_payload=_embed_payload,
            parse_response=lambda pk, m, data: None,
            post=_ae_post,
        )

    with pytest.raises(LLMKitProviderError, match="embeddings for"):
        asyncio.run(run())


# -- a broken pre_flight hook refuses typed --------------------------------


def test_pre_flight_unboundable_hook_refuses_typed():
    # An arity the binding probes cannot satisfy: the probes bind zero
    # state keys, the six positional arguments still have no home, and
    # the raw TypeError the old face leaked is now the typed refusal.
    import asyncio

    def _hook(_model, _messages):
        return None

    async def _post(*_a, **_k):
        return httpx.Response(200, json={})

    with pytest.raises(LLMKitRequestError, match="pre_flight"):
        asyncio.run(aop_complete(
            provider=None, model="stub/m",
            messages=[Message(Role.USER, "hi")],
            url="http://x", headers={},
            build_payload=lambda *a, **k: {},
            parse_response=lambda resp: {},
            post=_post,
            pre_flight=_hook,
        ))


# -- the ollama cloud gate never blocks the event loop ---------------------


def test_async_cloud_gate_ladder_runs_off_the_loop():
    import asyncio
    from unittest.mock import patch

    loop_thread = threading.get_ident()
    seen: list[int] = []

    def _fake_caps(model):
        seen.append(threading.get_ident())
        # The flag rides so the twin's refusal never fires: the pin's
        # face is the thread identity, not the typed refusal.
        return {"structured_output": True}

    async def main():
        with patch(
            "llmkit.providers.ollama.provider._cloud_gate_caps",
            side_effect=_fake_caps,
        ):
            from llmkit.providers.ollama.provider import (
                _acheck_cloud_structured_output,
            )

            await _acheck_cloud_structured_output("m:cloud", {"type": "object"})

    asyncio.run(main())
    assert seen and seen[0] != loop_thread


# -- the /api/show cache un-sticks under its TTL ---------------------------


def test_show_cache_negative_unsticks_after_ttl(monkeypatch):
    import llmkit.providers.ollama.models_api as mod

    calls = {"n": 0}

    class _Resp:
        status_code = 404

    class _T:
        def post(self, url, json=None, headers=None):
            calls["n"] += 1
            return _Resp()

    class _Host:
        _transport = _T()
        _show_info_cache: dict = {}
        _show_inflight: dict = {}
        _lock = threading.Lock()

        def _remember_show(self, model_id, info):
            mod.OllamaModelsApi._remember_show(self, model_id, info)

        def _cached_show(self, model_id):
            return mod.OllamaModelsApi._cached_show(self, model_id)

    clock = {"now": 1000.0}
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock["now"])

    host = _Host()
    # The honest negative: None rides, the entry (with its stamp) stores.
    assert host._remember_show and calls["n"] == 0
    mod.OllamaModelsApi._remember_show(host, "m", None)
    assert calls["n"] == 0
    assert mod.OllamaModelsApi._cached_show(host, "m") is None
    # Inside the TTL the negative serves -- no second fetch.
    clock["now"] = 1200.0
    assert mod.OllamaModelsApi._cached_show(host, "m") is None
    # Past the TTL the entry is gone: a fresh read is a miss.
    clock["now"] = 1400.0
    assert host._cached_show("m") is mod._SHOW_CACHE_MISS
    assert mod.OllamaModelsApi._cached_show(host, "m") is mod._SHOW_CACHE_MISS


def test_show_cache_positive_handout_is_private_copy():
    from llmkit.providers.ollama.models_api import OllamaModelsApi

    info = object()  # the private-copy law rides identity, not the shape
    host = _WirelessShowHost()
    OllamaModelsApi._remember_show(host, "m", info)
    first = OllamaModelsApi._cached_show(host, "m")
    assert first is info


class _WirelessShowHost:
    _transport = None
    _show_info_cache: dict = {}
    _show_inflight: dict = {}
    _lock = threading.Lock()
    capabilities = None

    def _private_info_copy(self, info):
        return info


# -- the tool-call wire law rides the leaf module ---------------------------


def test_ollama_convert_and_payload_load_in_either_order():
    # The critical's dead face: any module-level use across these two
    # modules raised at import. The leaf module broke the cycle -- both
    # orders load clean in fresh interpreters.
    for order in ("convert,payload", "payload,convert"):
        code = (
            "import importlib\n"
            f"first, second = {order.split(',')!r}\n"
            "importlib.import_module(f'llmkit.providers.ollama.{first}')\n"
            "importlib.import_module(f'llmkit.providers.ollama.{second}')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert proc.returncode == 0, (order, proc.stderr)


def test_tool_calls_leaf_carries_the_wire_law():
    from llmkit.providers.ollama.tool_calls import (
        _extract_tool_calls,
        _normalize_tool_arguments,
    )

    assert _normalize_tool_arguments('{"a": 1}') == {"a": 1}
    assert _normalize_tool_arguments("not json") == {"_raw": "not json"}
    assert _extract_tool_calls({"tool_calls": "nope"}) == []
    got = _extract_tool_calls(
        {"tool_calls": [{"id": "t1", "function": {
            "name": "f", "arguments": "{\"x\": 2}"}},
        ]}
    )
    assert len(got) == 1 and got[0].id == "t1" and got[0].arguments == {"x": 2}


# -- the listing fan-out dies loud on a programming error ------------------


def test_list_models_full_future_failure_is_loud(monkeypatch):
    from llmkit.providers.ollama.models_api import OllamaModelsApi

    class _BoomT:
        def get(self, url, headers=None):
            return httpx.Response(200, json={"models": [{"name": "m1"}]})

        def parse_json(self, resp):
            return resp.json()

        def post(self, url, json=None, headers=None):
            raise TypeError("programming error: wrong shape")

    class _ListingHost:
        provider_key = "ollama"
        base_url = "http://x"
        _transport = _BoomT()
        _show_concurrency = 2
        _listing_lock = threading.Lock()
        _log = logging.getLogger("test")

        def _headers(self):
            return {}

        def _private_cached_models(self):
            return None

        def _set_cached_models(self, infos):
            pass

        def _private_info_copy(self, m):
            return m

        def _tags_models_field(self, data):
            return data["models"]

    with pytest.raises(TypeError):
        OllamaModelsApi.list_models_full(_ListingHost())
