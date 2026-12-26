"""Pins for the iteration-3 review-cure faces: the SSE payload-cap
entry bound, the pricing memo's write atomicity, the human-table key
split, the tool-call arguments dict gates (convert + flush), the openai
listing container gate, the ollama tags-entry survival skip, and the
anthropic SSE slot-type gates."""
import threading
from types import SimpleNamespace

import pytest

from llmkit.errors import LLMKitMalformedResponseError


# -- stream_pump: the SSE entry bound rides beside the char cap --------

def test_sse_real_payload_frames_byte_identical():
    from llmkit.stream_pump import SSEState, _process_sse_line

    def run(lines, provider_key="openai"):
        state = SSEState()
        events = []
        for raw in lines:
            # _process_sse_line is a generator: consume it, or its
            # body (and the cap gate) never runs.
            events.extend(list(_process_sse_line(state, raw, provider_key)))
        return state, events

    state, events = run([
        'data: {"a": 1}', '',
        'data: {"b": 2}', '',
    ])
    # One data line per event: each blank line dispatches and resets.
    assert [e.data for e in events] == [{"a": 1}, {"b": 2}]
    assert state.data_buf == []
    assert state.data_buf_chars == 0
    assert state.data_buf_entries == 0

    # Spec-legal multi-line JSON: data lines inside ONE event join
    # into one payload (the entry count rides the line count, the
    # cap never fires for real frames).
    state2, events2 = run(['data: {"a":', 'data: 1}', ''])
    assert events2[0].data == {"a": 1}
    assert state2.data_buf_entries == 0


def test_sse_empty_line_flood_refuses_typed():
    from llmkit.stream_pump import SSEState, _MAX_SSE_PAYLOAD_LINES, _process_sse_line
    state = SSEState()
    with pytest.raises(LLMKitMalformedResponseError, match="entries"):
        for i in range(_MAX_SSE_PAYLOAD_LINES + 1):
            # Consume the generator: only the consumed body enters
            # the data line, counts the entry, and fires the gate.
            list(_process_sse_line(state, "data:", "openai"))


# -- cli_bench: the pricing memo's write is race-clean ------------------

class _CountingClient:
    def __init__(self):
        self.resolves = 0

    def resolve_model_info(self, model, provider=None):
        self.resolves += 1
        return SimpleNamespace(pricing={"input": 1.0})


def test_pricing_memo_write_is_race_clean():
    from llmkit.cli_bench import _pricing_of

    # The memo contract: a memoized model is never re-resolved, and
    # the caller reads back exactly the stored row.
    client = _CountingClient()
    prices = {}
    assert _pricing_of(client, "prov/m", prices) == {"input": 1.0}
    assert _pricing_of(client, "prov/m", prices) == {"input": 1.0}
    assert client.resolves == 1

    # Concurrent first-resolves stay consistent under the write lock:
    # the fetch stays outside the lock, so racing workers may resolve
    # redundantly (the documented bounded face); the memo itself lands
    # one entry per model and every reader sees a full value.
    client2 = _CountingClient()
    prices2 = {}
    barrier = threading.Barrier(8)
    errors = []

    def worker():
        barrier.wait()
        try:
            _pricing_of(client2, "prov/m", prices2)
        except Exception as e:  # pragma: no cover - defensive
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert list(prices2) == ["prov/m"]
    assert prices2["prov/m"] == {"input": 1.0}


# -- cli_bench: the human table splits the cell key on the LAST separator

def test_print_human_model_ids_with_pipes():
    from llmkit.cli_bench import _print_human

    def _agg():
        return {
            "runs": 1, "unpriced_calls": 0,
            "cache_hit_ratio": 0.5, "latency_s": None,
            "end_to_end_tokens_per_s": None, "ttft_s": None,
            "failures": 0, "cost_usd": 0.0,
            "implied_density_scale": None,
        }

    report = {
        "config": {"models": ["m"], "runs": 1, "parallel": 0,
                   "effective_parallel": 1, "stream": 0, "warmup": 0},
        "prompt_estimates": [],
        "cells": {("m|od|el", 0): _agg()},
        "models": {},
    }
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _print_human(report)
    # A model id carrying a literal "|" keeps its name in the table.
    assert "m|od|el" in buf.getvalue()


# -- anthropic: tool_use arguments stay dict-shaped at both faces -------

def test_anthropic_convert_refuses_non_object_arguments():
    from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
    with pytest.raises(LLMKitMalformedResponseError, match="not an object"):
        _anthropic_response_to_chat(
            "anthropic", "m",
            {"content": [{"type": "tool_use", "id": "x",
                          "name": "t", "input": [1, 2]}]})


def test_anthropic_sse_flush_refuses_non_object_arguments():
    pytest.importorskip("partialjson")
    import partialjson
    from llmkit.providers.anthropic.sse import _flush_tool_call
    with pytest.raises(LLMKitMalformedResponseError, match="not an object"):
        _flush_tool_call(
            {"partial_json_buffer": "[1,2]", "id": "x", "name": "t"},
            partialjson, "anthropic")


# -- openai/vllm: the listing container gate ----------------------------

class _Transport:
    def __init__(self, payload):
        self._payload = payload

    def get(self, url, headers=None):
        return SimpleNamespace(status_code=200)

    def parse_json(self, resp):
        return self._payload

    def _transport_headers(self):
        return {}


def _openai_stub_provider(payload):
    from llmkit.providers.openai.provider import OpenAIProvider
    p = OpenAIProvider.__new__(OpenAIProvider)
    p.provider_key = "openai"
    p.base_url = "http://mock"
    p._transport = _Transport(payload)
    p._headers = lambda: {}
    p._private_cached_models = lambda: None
    p._listing_lock = threading.Lock()
    return p


def test_openai_listing_refuses_non_list_container():
    from llmkit.errors import LLMKitProviderError
    with pytest.raises(LLMKitProviderError, match="not a list"):
        _openai_stub_provider({"data": {"junk": 1}}).list_models_full()


def test_vllm_listing_refuses_non_list_container():
    from llmkit.errors import LLMKitProviderError
    from llmkit.providers.vllm.provider import VllmProvider
    p = VllmProvider.__new__(VllmProvider)
    p.provider_key = "vllm"
    p.base_url = "http://mock"
    p._transport = _Transport({"data": "junk"})
    p._headers = lambda: {}
    p._private_cached_models = lambda: None
    p._listing_lock = threading.Lock()
    with pytest.raises(LLMKitProviderError, match="not a list"):
        p.list_models_full()


# -- ollama: one junk tags entry never kills the name list --------------

def test_ollama_tags_skip_survives_junk_entry(caplog):
    import logging
    from llmkit.providers.ollama.models_api import OllamaModelsApi

    class _Host:
        provider_key = "ollama"
        base_url = "http://mock-tags"
        _log = logging.getLogger("pin")
        _listing_lock = threading.Lock()
        _show_concurrency = 2
        capabilities = SimpleNamespace(api_capabilities_exhaustive=True)

        def _private_cached_models(self):
            return None

        def _set_cached_models(self, infos):
            pass

        def _headers(self):
            return {}

        def _tags_models_field(self, data):
            return data.get("models") or []

        def _private_info_copy(self, info):
            # The base's private-copy law: a row handed to a caller
            # shares nothing mutable with the cache. The pin never
            # mutates rows, so the identity copy suffices.
            return info

        class _T():
            def get(self, url, headers=None):
                return SimpleNamespace(status_code=200)

            def parse_json(self, resp):
                return {"models": [
                    {"name": "a"}, "junk-string", {"name": "b"},
                ]}

            def post(self, url, json=None, headers=None):
                # /api/show succeeds for every good name: the
                # survival face is only proven when the good rows
                # actually live past the junk skip.
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"model": json["name"],
                                  "capabilities": ["completion"]},
                )

        _transport = _T()

    infos = OllamaModelsApi.list_models_full(_Host())
    # The junk entry is skipped with its warning; the good entries
    # survive as rows beside it (not the all-entries-lost face).
    assert sorted(i.id for i in infos) == ["a", "b"]
    assert any("entry omitted" in rec.getMessage() for rec in caplog.records)


# -- anthropic SSE: the text/thinking slot-type gates -------------------

def test_anthropic_sse_text_delta_refuses_non_string():
    from llmkit.providers.anthropic.sse import _handle_content_block_delta
    with pytest.raises(LLMKitMalformedResponseError, match="not a string"):
        _handle_content_block_delta(
            {"index": 0, "delta": {"type": "text_delta", "text": 7}},
            {0: {"type": "text"}}, None, "anthropic")


def test_anthropic_sse_thinking_delta_refuses_non_string():
    from llmkit.providers.anthropic.sse import _handle_content_block_delta
    with pytest.raises(LLMKitMalformedResponseError, match="not a string"):
        _handle_content_block_delta(
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": 7}},
            {0: {"type": "thinking"}}, None, "anthropic")
