"""Pins for the iteration-2 review-cure faces: the schema-door key
walk, the provider envelope gates (listing survival, the usage fold,
tool_use nulls, the gemini embedding taxonomy), the stream retry
empty-stream typed faces, the final-chunk masking law, and the onnx
module-state hygiene."""
import asyncio
import logging
import threading
from types import SimpleNamespace

import httpx
import pytest

from llmkit.errors import (
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role
from llmkit.types import StreamChunk


# -- types.py: the schema-door key walk --------------------------------

def test_schema_body_refuses_non_string_keys():
    from llmkit.types import canonicalize_format_schema
    for body in (
        {"type": "object", 7: "x"},
        {"type": "object", "properties": {"a": {"deep": {8: 9}}}},
    ):
        with pytest.raises(LLMKitRequestError, match="non-string key"):
            canonicalize_format_schema(body)


# -- ollama: the listing survives a raw transport error on one model ----

class _PP:
    def parse(self, raw):
        return {}


def _listing_host(transport):
    """The listing-walk host the omit/loud faces pin on: the transport
    is the injected face."""

    class _Host:
        provider_key = "ollama"
        base_url = "http://mock-tags"
        _log = logging.getLogger("pin")
        _listing_lock = threading.Lock()
        _show_concurrency = 2
        _transport = transport

        def _private_cached_models(self):
            return None

        def _set_cached_models(self, infos):
            # The listing's cache-write face: a no-op stub keeps the
            # pin on the fetch-omit law.
            pass

        def _headers(self):
            return {}

        def _tags_models_field(self, data):
            return data.get("models") or []

    return _Host()


class _OmitShowT:
    """The transport family's faces: the typed provider error and the
    httpx family both ride the omission tuple."""

    def get(self, url, headers=None):
        return SimpleNamespace(status_code=200)

    def parse_json(self, resp):
        return {"models": [{"name": "a"}, {"name": "b"}]}

    def post(self, url, json=None, headers=None):
        raise LLMKitProviderError("ollama", None, "/api/show failed")


class _ConnectShowT(_OmitShowT):
    def post(self, url, json=None, headers=None):
        raise httpx.ConnectError("boom")


class _RawShowT(_OmitShowT):
    def post(self, url, json=None, headers=None):
        raise RuntimeError("connection reset")


def test_ollama_listing_omits_typed_errors_loud_on_raw():
    from llmkit.providers.ollama.models_api import OllamaModelsApi

    # One model's transport/typed fetch failure omits that model and
    # logs; the listing itself never dies on a single bad endpoint.
    assert OllamaModelsApi.list_models_full(_listing_host(_OmitShowT())) == []
    assert OllamaModelsApi.list_models_full(_listing_host(_ConnectShowT())) == []
    # A raw programming error kills the listing LOUD: a regression can
    # never masquerade as 'fewer models'.
    with pytest.raises(RuntimeError, match="connection reset"):
        OllamaModelsApi.list_models_full(_listing_host(_RawShowT()))


# -- anthropic: the usage fold + the tool_use null gates ----------------

def test_anthropic_fold_validates_cache_parts_before_the_early_return():
    from llmkit.providers.anthropic.convert import _fold_input_tokens
    with pytest.raises(LLMKitMalformedResponseError, match="cache_read"):
        _fold_input_tokens({"cache_read_input_tokens": "junk"})
    # Absent-input honesty preserved; present-input folds.
    assert _fold_input_tokens({}) is None
    assert _fold_input_tokens({"cache_read_input_tokens": 5}) is None
    assert _fold_input_tokens(
        {"input_tokens": 3, "cache_read_input_tokens": 4}) == 7


def test_anthropic_tool_use_refuses_null_id_or_name():
    from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
    with pytest.raises(LLMKitMalformedResponseError):
        _anthropic_response_to_chat(
            "anthropic", "m",
            {"content": [{"type": "tool_use", "id": None,
                          "name": "t", "input": {}}]})
    with pytest.raises(LLMKitMalformedResponseError):
        _anthropic_response_to_chat(
            "anthropic", "m",
            {"content": [{"type": "tool_use", "id": "x",
                          "name": None, "input": {}}]})


def test_anthropic_sse_flush_refuses_null_id_or_name():
    from llmkit.providers.anthropic.sse import _flush_tool_call
    # A null buffer rides the absent-arguments arm (no parser
    # touched); the null id/name gate fires on the same call.
    with pytest.raises(LLMKitMalformedResponseError):
        _flush_tool_call(
            {"partial_json_buffer": None, "id": None, "name": "t"},
            None, "anthropic")


# -- gemini: both embedding parse surfaces ride the envelope law --------

def test_gemini_batch_embed_values_refuse_typed():
    from llmkit.providers.gemini.parse import _parse_embed_response
    with pytest.raises(LLMKitProviderError):
        _parse_embed_response("gemini", "m", {"embeddings": [7]})
    with pytest.raises(LLMKitProviderError):
        _parse_embed_response("gemini", "m", {"embeddings": [{"values": "junk"}]})


def test_gemini_single_embed_values_refuse_malformed_envelope():
    from llmkit.providers.gemini.provider import _parse_embed_content
    with pytest.raises(LLMKitProviderError) as excinfo:
        _parse_embed_content("gemini", {"embedding": {"values": 4}})
    # Exact family (Malformed subclasses ProviderError).
    assert excinfo.type is LLMKitProviderError
    with pytest.raises(LLMKitProviderError, match="non-numeric") as excinfo:
        _parse_embed_content("gemini", {"embedding": {"values": ["a"]}})
    assert excinfo.type is LLMKitProviderError


# -- retry: the empty-first-chunk faces are typed ----------------------

def _sync_empty():
    def gen():
        return
        yield
    return gen()


def test_retry_sync_empty_first_chunk_refuses_typed():
    from llmkit.retry import _retry_first_chunk_sync
    with pytest.raises(LLMKitProviderError, match="no chunks"):
        _retry_first_chunk_sync(
            logging.getLogger("pin"), "mock/a", 0.01, 5, 2, _sync_empty)


def test_retry_async_empty_first_chunk_refuses_typed():
    from llmkit.retry import _retry_first_chunk_async

    def open_stream():
        async def agen():
            return
            yield
        return agen()

    with pytest.raises(LLMKitProviderError, match="no chunks"):
        asyncio.run(_retry_first_chunk_async(
            logging.getLogger("pin"), "mock/a", 0.01, 5, 2, open_stream))


# -- stream_template: the final-chunk closure never masks ---------------

def test_template_final_fn_failure_does_not_mask_in_flight_error(caplog):
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import StreamHooks, stream_template

    class _Resp():
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _events(resp):
        yield "e1"
        raise LLMKitProviderError("mock", None, "mid-stream boom")

    gen = stream_template(
        provider_key="mock", method="complete_stream",
        messages=[Message(Role.USER, "hi")],
        hooks=StreamHooks(
            open_stream=lambda: _Resp(),
            http_error=lambda resp: LLMKitProviderError("mock", 500, "x"),
            events=_events,
            step_fn=lambda evt: [StreamChunk(text="x")],
            stop_after=lambda: False,
            lifecycle=StreamLifecycle("mock"),
            final_chunk_fn=lambda: (_ for _ in ()).throw(
                RuntimeError("marker bug")),
        ),
    )
    with pytest.raises(LLMKitProviderError) as ei:
        list(gen)
    # The law under pin: the in-flight error keeps its own face --
    # the marker-build failure never replaces it -- and the failure
    # is logged, not swallowed.
    assert "mid-stream boom" in str(ei.value)
    assert "marker bug" not in str(ei.value)
    assert any(
        "final_chunk_fn failed" in rec.getMessage()
        for rec in caplog.records)


# -- onnx: module-state hygiene ---------------------------------------

def test_ort_dtype_names_is_module_state():
    from llmkit.providers.onnx import embedding_api
    assert embedding_api._ORT_DTYPE_NAMES == {
        "float32": "float", "float64": "double"}


def test_kv_cache_update_refuses_non_array_output():
    pytest.importorskip("numpy")
    import numpy as np
    from llmkit.providers.onnx.whisper_kv_cache import WhisperKVCache

    cache = WhisperKVCache.__new__(WhisperKVCache)
    cache._present_outputs = {(0, "self", "k"): "out.k"}
    cache._past = {0: {"self": {"k": np.zeros((1, 1), dtype=np.float32)}}}
    from llmkit.errors import LLMKitConfigurationError
    with pytest.raises(LLMKitConfigurationError, match="not an array"):
        cache.update_from_outputs({"out.k": SimpleNamespace()})


def test_template_final_fn_bug_raises_on_clean_stream():
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import StreamHooks, stream_template

    class _Resp():
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    gen = stream_template(
        provider_key="mock", method="complete_stream",
        messages=[Message(Role.USER, "hi")],
        hooks=StreamHooks(
            open_stream=lambda: _Resp(),
            http_error=lambda resp: LLMKitProviderError("mock", 500, "x"),
            events=lambda resp: iter(["e1", "e2"]),
            step_fn=lambda evt: [StreamChunk(text=evt)],
            stop_after=lambda: False,
            lifecycle=StreamLifecycle("mock"),
            final_chunk_fn=lambda: (_ for _ in ()).throw(
                RuntimeError("clean marker bug")),
        ),
    )
    # On a successful stream the final chunk is real output: a
    # marker bug keeps its own raise instead of a log-and-swallow
    # (the lifecycle's clean_exit face, no marks set).
    with pytest.raises(RuntimeError, match="clean marker bug"):
        list(gen)
