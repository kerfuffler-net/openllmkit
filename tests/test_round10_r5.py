"""R5 -- the unpriced_calls field.

cost_usd
stays the KNOWN-cost total; unpriced_calls counts the accumulated
calls whose usage was recorded but whose cost was never resolved to a
number (no pricing row / cost tracking off). Zero = the total is
complete; nonzero = under-reported by exactly N calls.
"""

from __future__ import annotations

import pytest

from llmkit.types import TokenUsage


def _u(i=1, o=1):
    return {"input_tokens": i, "output_tokens": o}


def test_the_field_exists_and_defaults_zero():
    assert TokenUsage().unpriced_calls == 0


def test_unpriced_call_counts_and_cost_stays_none():
    """Red today: the aggregate cannot say 'usage happened, price
    unknown' -- the call's tokens ride into by_model while cost_usd
    reads as a complete total."""
    tu = TokenUsage().accumulated("mystery-model", _u(), None)
    assert tu.cost_usd is None, "cost_usd stays the known-cost total"
    assert tu.unpriced_calls == 1
    assert tu.by_model["mystery-model"] == (1, 1, None)


def test_priced_call_does_not_count():
    tu = TokenUsage().accumulated("m", _u(), 0.01)
    assert tu.unpriced_calls == 0
    assert tu.cost_usd == 0.01


def test_tracked_zero_is_priced_not_unpriced():
    """The M1 distinction rides: 0.0 is a KNOWN price, never
    unknown-pricing."""
    tu = TokenUsage().accumulated("m", _u(), 0.0)
    assert tu.unpriced_calls == 0
    assert tu.by_model["m"] == (1, 1, 0.0)

def test_mixed_fleet_under_reports_by_exactly_n():
    """The M64 story: a priced model plus an unpriced model. The
    total shows the known cost; the count names the N calls it
    does not include."""
    tu = (
        TokenUsage()
        .accumulated("priced", _u(100, 50), 0.02)
        .accumulated("unpriced", _u(100, 50), None)
        .accumulated("unpriced", _u(100, 50), None)
    )
    assert tu.cost_usd == 0.02
    assert tu.unpriced_calls == 2
    assert tu.by_model["unpriced"] == (200, 100, None)


def test_empty_usage_returns_self_unchanged():
    base = TokenUsage(unpriced_calls=3)
    assert base.accumulated("m", None, None) is base


def test_the_field_is_frozen():
    tu = TokenUsage()
    with pytest.raises(AttributeError):
        tu.unpriced_calls = 1  # type: ignore[misc]
