"""Tests for the pricing module: compute_cost is pure (ModelPricing + usage)."""

from __future__ import annotations

import pytest

from llmkit import pricing
from llmkit.errors import LLMKitConfigurationError
from llmkit.pricing import ModelPricing, coerce_pricing, compute_cost


def _mp(i: float, o: float, c: float | None = None) -> ModelPricing:
    return ModelPricing(
        input_per_million=i, output_per_million=o, cached_input_per_million=c
    )


def test_module_holds_no_table_or_lookup():
    for gone in ("DEFAULT_PRICING", "_LazyPricing", "lookup"):
        assert not hasattr(pricing, gone)


def test_compute_cost_basic():
    cost = compute_cost(
        _mp(0.15, 0.60), {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    )
    assert abs(cost - 0.75) < 1e-9


def test_compute_cost_no_pricing_returns_none():
    assert compute_cost(None, {"input_tokens": 100, "output_tokens": 100}) is None


def test_compute_cost_incomplete_pricing_returns_none():
    assert compute_cost(ModelPricing(), {"input_tokens": 1, "output_tokens": 1}) is None


def test_compute_cost_no_usage_returns_none():
    assert compute_cost(_mp(1.0, 2.0), None) is None


def test_compute_cost_zero_tokens_is_zero():
    assert compute_cost(_mp(1.0, 2.0), {"input_tokens": 0, "output_tokens": 0}) == 0.0


def test_compute_cost_bills_cached_input_at_cache_rate():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cached_input_tokens": 1_000_000,
    }
    # cached subset carves out: 0 x 4.00 + 1M x 0.40 + 20.00 out
    assert abs(compute_cost(_mp(4.0, 20.0, 0.40), usage) - 20.40) < 1e-9


def test_compute_cost_cached_none_falls_back_to_input_rate():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cached_input_tokens": 1_000_000,
    }
    assert abs(compute_cost(_mp(4.0, 20.0), usage) - 24.0) < 1e-9


def test_compute_cost_no_cached_key_is_unaffected():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert abs(compute_cost(_mp(4.0, 20.0, 0.40), usage) - 24.0) < 1e-9


def test_coerce_pricing_passes_modelpricing_through():
    p = _mp(1.0, 2.0)
    assert coerce_pricing("m", p) is p


def test_coerce_pricing_tuples():
    p2 = coerce_pricing("m", (4.0, 20.0))
    assert (p2.input_per_million, p2.output_per_million) == (4.0, 20.0)
    assert p2.cached_input_per_million is None
    p3 = coerce_pricing("m", (4.0, 20.0, 0.4))
    assert p3.cached_input_per_million == 0.4


def test_coerce_pricing_rejects_other_shapes():
    with pytest.raises(
        LLMKitConfigurationError, match="is str; expected ModelPricing"
    ):
        coerce_pricing("m", "nope")  # type: ignore[arg-type]


def test_coerce_pricing_rejects_non_numeric_rates():
    for bad in (("cheap", 3.0), (3.0, object()), (True, 3.0)):
        with pytest.raises(
            LLMKitConfigurationError, match="carries non-numeric"
        ):
            coerce_pricing("m", bad)


    # The cached slot keeps its None-is-legal face; non-numeric refused.
    assert coerce_pricing("m", (3.0, 5.0, None)).cached_input_per_million is None
    with pytest.raises(LLMKitConfigurationError):
        coerce_pricing("m", (3.0, 5.0, "n"))
