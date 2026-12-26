"""The B5 cure faces, pinned: the bench's cost face resolves
outside the measurement (a pricing-resolver error is never a call
failure -- the aggregation's unpriced_calls is the witness) and the
private-info copy's deep copy walks plain payloads cheaply with the
isolation law intact."""
from __future__ import annotations

import copy as copy_mod
from dataclasses import replace
from types import SimpleNamespace

from llmkit.bench.reports import BenchOutcome, BenchRecord, _aggregate
from llmkit.bench.runs import _one_call
from llmkit.model_info_parse import (
    ModelInfo,
    _deep_copy_plain,
    private_info_copy,
)


# -- bench: the cost face rides outside the measurement --------------------


class _AnsweringClient:
    def complete(self, messages, model=None, seed=None):
        return SimpleNamespace(
            usage={"input_tokens": 5, "output_tokens": 2})

    def resolve_model_info(self, model, provider):
        raise RuntimeError("pricing desk died")


class _StreamingClient:
    def complete_stream(self, messages, model, seed=None):
        yield SimpleNamespace(
            usage={"input_tokens": 5, "output_tokens": 2})

    def resolve_model_info(self, model, provider):
        raise RuntimeError("pricing desk died")


def _answered_usage_record(usage):
    return BenchRecord(
        model="m", prompt_chars=1, estimated_prompt_tokens=3,
        estimate_confidence="low", outcome=BenchOutcome.ANSWERED,
        error=None, latency_s=0.1, ttft_s=None, usage=usage,
        cost_usd=None,
    )


def test_pricing_resolver_error_keeps_the_call_answered():
    rec = _one_call(_AnsweringClient(), "mock/a", "hi",
                    stream=False, seed=None)
    assert rec.outcome is BenchOutcome.ANSWERED
    assert rec.error is None
    assert rec.usage == {"input_tokens": 5, "output_tokens": 2}
    assert rec.latency_s is not None
    assert rec.cost_usd is None


def test_stream_pricing_resolver_error_keeps_ttft_and_usage():
    rec = _one_call(_StreamingClient(), "mock/a", "hi",
                    stream=True, seed=None)
    assert rec.outcome is BenchOutcome.ANSWERED
    assert rec.error is None
    assert rec.usage == {"input_tokens": 5, "output_tokens": 2}
    assert rec.ttft_s is not None
    assert rec.cost_usd is None


def test_the_unpriced_witness_counts_a_resolver_error_not_a_failure():
    report = _aggregate(
        [_answered_usage_record(
            {"input_tokens": 5, "output_tokens": 2})],
        client=_AnsweringClient(), prices={},
    )
    assert report["failures"] == 0
    assert report["unpriced_calls"] == 1
    assert report["cost_usd"] == 0.0
    assert report["naive_cost_usd"] is None


def test_a_resolver_error_rate_skips_only_its_model():
    from llmkit.pricing import ModelPricing

    class _Mixed:
        def resolve_model_info(self, model, provider):
            if provider == "mock":
                raise RuntimeError("desk died")
            return SimpleNamespace(pricing=ModelPricing(
                input_per_million=1.0, output_per_million=2.0))

    dead = _answered_usage_record(
        {"input_tokens": 10, "output_tokens": 5})
    dead = replace(dead, model="mock/a")
    alive = replace(dead, model="openai/b")
    report = _aggregate([dead, alive], client=_Mixed(), prices={})
    assert report["failures"] == 0
    # The priced model's rate still computes; the unresolvable row
    # is skipped, never a guessed zero.
    assert report["naive_cost_usd"] is not None
    assert report["unpriced_calls"] == 2


# -- the private-info copy: the cheap plain walker --------------------------


def test_the_plain_walker_copies_json_shaped_payloads():
    src = {"a": {"deep": [1, {"leaf": "x"}], "tup": (1, (2,))}, "s": 3}
    got = _deep_copy_plain(src)
    assert got == copy_mod.deepcopy(src)
    assert got["a"] is not src["a"]
    assert got["a"]["deep"][1] is not src["a"]["deep"][1]
    assert isinstance(got["a"]["tup"], tuple)


def test_the_plain_walker_rides_deepcopy_for_exotic_leaves():
    obj = SimpleNamespace(k=1)
    got = _deep_copy_plain({"leaf": obj})
    assert got["leaf"] is not obj
    assert got["leaf"].k == 1


def test_private_copy_rows_share_nothing_nested_across_copies():
    row = ModelInfo(
        id="x", provider="p", family="p", display_name="X",
        context_window=1, max_output_tokens=1,
        capabilities={}, raw={"deep": {"leaf": [1]}},
    )
    c1 = private_info_copy(row)
    c2 = private_info_copy(row)
    assert c1.raw is not row.raw and c2.raw is not row.raw
    assert c1.raw is not c2.raw
    assert c1.raw["deep"] is not c2.raw["deep"]


def test_a_poisoned_pricing_row_skips_its_model_not_the_report(
    monkeypatch,
):
    import llmkit.bench.reports as reports_mod
    from llmkit.pricing import ModelPricing

    class _Priced:
        def resolve_model_info(self, model, provider):
            return SimpleNamespace(pricing=ModelPricing(
                input_per_million=1.0, output_per_million=2.0))

    def boom(_row, _usage):
        raise ValueError("poisonous row")

    # resolve SUCCEEDS; the row's rates kill compute_cost itself --
    # the F1 face: a resolved-but-poisonous row dies inside the
    # rates guard, never at the report edge.
    monkeypatch.setattr(reports_mod, "compute_cost", boom)
    report = _aggregate(
        [_answered_usage_record(
            {"input_tokens": 5, "output_tokens": 2})],
        client=_Priced(), prices={},
    )
    assert report["failures"] == 0
    assert report["unpriced_calls"] == 1
    assert report["naive_cost_usd"] is None


def test_a_fully_unpriced_cell_renders_dash_not_zero(capsys):
    from llmkit.bench.reports import _print_human

    agg = {
        "runs": 2, "failures": 0,
        "latency_s": {"median": 0.1, "p10": 0.1, "p90": 0.1,
                      "mean": 0.1},
        "ttft_s": None,
        "end_to_end_tokens_per_s": {
            "median": 1.0, "p10": 1.0, "p90": 1.0, "mean": 1.0},
        "prompt_tokens": 5, "output_tokens": 2,
        "cached_input_tokens": None, "cache_hit_ratio": None,
        "cost_usd": 0.0, "unpriced_calls": 2, "naive_cost_usd": None,
        "implied_density_scale": None,
    }
    priced = dict(agg, unpriced_calls=0, cost_usd=0.0123)
    _print_human({
        "config": {"models": ["m"], "runs": 2, "parallel": 1,
                   "effective_parallel": 1, "stream": False,
                   "warmup": True},
        "prompt_estimates": [],
        "cells": {("m", 0): agg},
        "models": {"m": priced},
    })
    out = capsys.readouterr().out
    # The unpriced cell's cost column is an honest dash, never a
    # guessed zero; the priced rollup renders its real cost.
    assert "$0.0000" not in out
    assert "$0.0123" in out
