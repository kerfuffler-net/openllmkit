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


def _tier(over: int) -> object:
    from llmkit.pricing import PricingTier

    return PricingTier(
        over_prompt_tokens=over,
        input_per_million=4.0,
        output_per_million=8.0,
    )


def test_coerce_pricing_rejects_zero_threshold_tier():
    """The cliff is strict: every non-empty prompt package exceeds
    threshold 0, so a zero tier would re-price everything."""
    from llmkit.pricing import ModelPricing

    with pytest.raises(LLMKitConfigurationError, match="positive"):
        coerce_pricing("m", ModelPricing(1.0, 2.0, tiers=(_tier(0),)))


def test_compute_cost_refuses_unsorted_tiers():
    """compute_cost is public and takes hand-constructed rows: the
    last-matching-entry selection laws require the ascent, enforced
    at this boundary too."""
    from llmkit.errors import LLMKitRequestError
    from llmkit.pricing import ModelPricing

    pricing = ModelPricing(
        input_per_million=1.0,
        output_per_million=2.0,
        tiers=(_tier(200_000), _tier(100_000)),
    )
    with pytest.raises(LLMKitRequestError, match="ascend strictly"):
        compute_cost(pricing, {"input_tokens": 400_000, "output_tokens": 1})


def test_compute_cost_refuses_unsorted_rate_steps():
    from llmkit.errors import LLMKitRequestError
    from llmkit.pricing import ModelPricing, PricingStep

    pricing = ModelPricing(
        input_per_million=1.0,
        output_per_million=2.0,
        rate_steps=(
            PricingStep(effective_from="2026-06-01",
                        input_per_million=2.0, output_per_million=3.0),
            PricingStep(effective_from="2025-01-01",
                        input_per_million=2.5, output_per_million=3.5),
        ),
    )
    with pytest.raises(LLMKitRequestError, match="effective_from"):
        compute_cost(pricing, {"input_tokens": 10, "output_tokens": 1})


def test_pricing_shape_gates_are_one_home_for_both_doors():
    # A hand-constructed row with a duplicated tier threshold
    # refuses typed on BOTH doors: the shape gates are one home
    # (each door wraps its own error class), so a one-sided edit
    # can never bypass a gate on one door.
    from llmkit.errors import LLMKitRequestError
    from llmkit.pricing import PricingTier

    row = ModelPricing(
        input_per_million=1.0, output_per_million=2.0,
        tiers=(
            PricingTier(over_prompt_tokens=100_000,
                        input_per_million=2.0, output_per_million=3.0),
            PricingTier(over_prompt_tokens=100_000,
                        input_per_million=2.5, output_per_million=3.5),
        ),
    )
    with pytest.raises(LLMKitConfigurationError, match="ascend strictly"):
        coerce_pricing("m", row)
    with pytest.raises(LLMKitRequestError, match="ascend strictly"):
        compute_cost(row, {"input_tokens": 400_000, "output_tokens": 1})
