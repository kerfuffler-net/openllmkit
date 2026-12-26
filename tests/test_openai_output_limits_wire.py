"""OpenAI rows carry the live per-model output limit (probed with an oversize cap; the API
names its limit in the 400 message). Only rows the chat endpoint answered for were filled."""
from __future__ import annotations

import pytest

from llmkit.model_info import get_lookup
from llmkit.model_resolve import resolve
from llmkit.output_cap import calc_output_cap


@pytest.mark.parametrize("model,limit", [
    ("gpt-5-mini", 128000), ("gpt-4.1", 32768), ("gpt-4o", 16384),
])
def test_rows_carry_the_live_output_limit(model, limit):
    assert resolve("openai", model).max_output_tokens == limit


def test_small_limits_clamp_the_default_cap():
    assert calc_output_cap(1_047_576, max_output=32768) == 32768
    assert calc_output_cap(128_000, max_output=4096) == 4096


def test_filled_limits_are_positive_ints():
    rows = [i for i in get_lookup("openai").iter_models() if i.max_output_tokens is not None]
    assert len(rows) >= 20
    assert all(isinstance(i.max_output_tokens, int) and i.max_output_tokens > 1000 for i in rows)
