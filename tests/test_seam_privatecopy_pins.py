"""Pins for the gates, type-shapes, record stamps, private-copy
and seam contracts beside their existing suites.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
)
from llmkit.model_info import ModelInfoLookup
from llmkit.model_info_parse import SOURCE_LIVE
from llmkit.orchestration import aop_embed
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.types import CANONICAL_USAGE_KEYS, TokenUsage, empty_usage


# -- the embed input_type seam ----------------------------------------------


def test_aop_embed_refuses_caller_input_type():
    import asyncio

    async def run():
        await aop_embed(
            SimpleNamespace(provider_key="p"), "m", ["a"],
            url="http://x/", headers={}, build_payload=lambda m, t: {},
            parse_response=lambda k, m, d: [],
            post=lambda **kw: None,
            input_type="search_query",
        )

    with pytest.raises(LLMKitNotSupportedError, match="no template embed rider"):
        asyncio.run(run())


def test_openai_embed_threads_input_type(monkeypatch):
    from llmkit.providers.openai.provider import OpenAIProvider

    seen: dict[str, object] = {}

    def fake_do_embed(self, model, texts, **kw):
        seen["input_type"] = kw.get("input_type")
        return [[0.0, 1.0]]

    monkeypatch.setattr(OpenAIProvider, "_do_embed", fake_do_embed)
    p = OpenAIProvider(api_key="k", base_url="http://127.0.0.1:9/")
    p.embed("oai", ["a"], input_type="search_query")
    assert seen["input_type"] == "search_query"


def test_mock_embed_threads_input_type(monkeypatch):
    seen: dict[str, object] = {}

    def fake_do_embed(self, model, texts, **kw):
        seen["input_type"] = kw.get("input_type")
        return [[0.0]]

    monkeypatch.setattr(MockLLMProvider, "_do_embed", fake_do_embed)
    mock = MockLLMProvider()
    mock.embed("helmsman", ["a"], input_type="search_query")
    assert seen["input_type"] == "search_query"


# -- the onnx typed faces ----------------------------------------------------


def test_resolve_out_index_miss_raises_typed():
    import llmkit.providers.onnx.embed_io as embed_io

    class _O:
        name = "only"

    class _Sess:
        def get_outputs(self):
            return [_O()]

    with pytest.raises(LLMKitConfigurationError, match="no output named"):
        embed_io.resolve_out_index(_Sess(), "nosuchout")


# -- the openai listing stamps ------------------ -----------------------------


def test_openai_listing_rows_stamp_provenance(monkeypatch):
    from llmkit.providers.openai.provider import OpenAIProvider

    class _Resp:
        status_code = 200
        content = json.dumps({"data": [{"id": "oai/m1"}]}).encode()

    class _Transport:
        def get(self, url, headers=None):
            return _Resp()

        def parse_json(self, resp):
            return json.loads(resp.content)

    p = OpenAIProvider(api_key="k", base_url="http://127.0.0.1:9/")
    monkeypatch.setattr(p, "_transport", _Transport())
    infos = p.list_models_full()
    assert len(infos) == 1
    assert infos[0].source == SOURCE_LIVE
    assert infos[0].fetched_at is not None


# -- the openai usage shape gate ---------------------------------------------


def test_usage_shape_gate_refuses_non_integer():
    from llmkit.providers.openai.convert import _require_usage_shape

    _require_usage_shape({"prompt_tokens": 3}, "openai")  # good face
    with pytest.raises(LLMKitMalformedResponseError, match="integer token"):
        _require_usage_shape(
            {"prompt_tokens": "many", "completion_tokens": 2}, "openai",
        )


def test_openai_response_usage_string_refuses_malformed():
    from llmkit.providers.openai.convert import _openai_response_to_chat

    data = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"prompt_tokens": "many", "completion_tokens": 2},
    }
    with pytest.raises(LLMKitMalformedResponseError, match="integer token"):
        _openai_response_to_chat("openai", "m", data)


# -- the rate-steps patch law -------------------------------------------------


def test_rate_steps_partial_rows_parse(monkeypatch):
    data = json.dumps({
        "schema_version": 4,
        "provider": "openai",
        "models": {"m": {"pricing": {
            "input_per_million": 2.0,
            "output_per_million": 10.0,
            "rate_steps": [
                {"effective_from": "2024-01-01",
                 "cached_input_per_million": 0.5},
                {"effective_from": "2099-01-01",
                 "input_per_million": 5.0},
            ],
        }}},
        "defaults": {},
    })
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": data,
    )
    pricing = ModelInfoLookup("openai").lookup("m").pricing
    assert pricing.rate_steps is not None and len(pricing.rate_steps) == 2
    assert pricing.rate_steps[0].cached_input_per_million == 0.5
    assert pricing.rate_steps[1].input_per_million == 5.0
    # The base block still answers whole (the step dates not yet arrived;
    # compute_cost's walk owns the dated selection).
    assert pricing.input_per_million == 2.0


# -- the copy-on-write faces --------------------------------------------------


def test_accumulated_totals_round_together():
    u = TokenUsage()
    u3 = u.accumulated("a", {"input_tokens": 3}, 0.1)
    u3 = u3.accumulated("a", {"input_tokens": 2}, 0.2)
    assert u3.cost_usd == 0.3


def test_consumer_malformed_path_typed():
    from llmkit.model_resolve import ConsumerModelData

    with pytest.raises(LLMKitConfigurationError, match="cannot load"):
        ConsumerModelData("openai", None)


def test_provider_configs_nesting_isolated():
    from llmkit import LLMClient
    from llmkit.client_config import ClientConfig

    cfg = ClientConfig(provider_configs={"anthropic": {"api_key": "test"}})
    client = LLMClient(config=cfg)
    cfg.provider_configs["anthropic"]["api_key"] = "rotated"
    assert client._provider_configs["anthropic"]["api_key"] == "test"


def test_lookup_context_window_reads_direct(monkeypatch):
    calls: list[int] = []
    real = ModelInfoLookup._private_copy

    def counting(info):
        calls.append(1)
        return real(info)

    monkeypatch.setattr(ModelInfoLookup, "_private_copy", staticmethod(counting))
    lk = ModelInfoLookup("openai")
    window = lk.lookup_context_window("gpt-4o-mini")
    assert window is not None
    # The scalar read builds no private copy (the deep-copy seam stays
    # cold for the int face).
    assert calls == []


# -- the doc-rider faces -------------------------------------------------------


def test_empty_usage_shape_and_doc():
    u = empty_usage()
    assert set(u) == set(CANONICAL_USAGE_KEYS)
    assert all(v is None for v in u.values())
    assert "mutated" in empty_usage.__doc__



# -- the seam-composition + null-slot faces --------


def test_mock_embed_input_type_refuses_at_the_seam():
    from llmkit.errors import LLMKitNotSupportedError

    # The composition face: the rider call reaches the orchestrator's
    # refusal through the real delegation chain -- no seam blind spot
    # between the fragments (no monkeypatch crossings).
    with pytest.raises(
        LLMKitNotSupportedError, match="no template embed rider"
    ):
        MockLLMProvider().embed("helmsman", ["a"], input_type="query")


def test_openai_usage_non_dict_details_read_absent():
    from llmkit.providers.openai.convert import _openai_response_to_chat

    data = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "completion_tokens_details": "oops",
        },
    }
    resp = _openai_response_to_chat("openai", "m", data)
    # The truthy non-dict details slot reads absent (the null-slot
    # law), not a bare AttributeError.
    assert resp.usage["reasoning_tokens"] is None
    assert resp.usage["input_tokens"] == 1


def test_sse_usage_slot_and_details_degrade_to_null_faces():
    from llmkit.providers.openai.sse import _extract_usage

    # A truthy non-dict usage slot rides the all-None face (parity
    # with the non-streaming extractor), never a crash inside the
    # shape gate.
    usage = _extract_usage({"usage": "oops"}, provider_key="openai")
    assert usage is not None
    assert set(usage) == set(CANONICAL_USAGE_KEYS)
    assert all(v is None for v in usage.values())
    # A non-dict details slot inside a valid dict reads absent.
    usage2 = _extract_usage(
        {"usage": {"prompt_tokens": 1,
                   "completion_tokens_details": "oops"}},
        provider_key="openai",
    )
    assert usage2["input_tokens"] == 1
    assert usage2["reasoning_tokens"] is None


def test_rate_steps_partial_rows_bill_through(monkeypatch):
    from datetime import date

    from llmkit import pricing as pricing_mod

    data = json.dumps({
        "schema_version": 4,
        "provider": "openai",
        "models": {"m": {"pricing": {
            "input_per_million": 2.0,
            "output_per_million": 10.0,
            "rate_steps": [
                {"effective_from": "2024-01-01",
                 "cached_input_per_million": 0.5},
                {"effective_from": "2099-01-01",
                 "input_per_million": 5.0},
            ],
        }}},
        "defaults": {},
    })
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": data,
    )
    p = ModelInfoLookup("openai").lookup("m").pricing
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000}
    # After the dated step: the step's 5.0 prices input, the absent
    # output rate inherits the base 10.0 -- the None-fallback walk is
    # live through the full billing face.
    after = pricing_mod.compute_cost(p, usage, now=date(2099, 6, 1))
    assert after == pytest.approx(5.0 + 5.0)
    # Before any step: the base block answers whole.
    base = pricing_mod.compute_cost(p, usage, now=date(2023, 1, 1))
    assert base == pytest.approx(7.0)
