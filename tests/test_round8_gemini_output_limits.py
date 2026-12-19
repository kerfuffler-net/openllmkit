"""Gemini rows carry the live outputTokenLimit (/v1beta/models) as max_output_tokens.

Only completion rows with a context window and a reported limit were filled; the limit clamps the
calculated default cap (it never raises it).
"""
from __future__ import annotations

import pytest

from llmkit.model_resolve import resolve
from llmkit.output_cap import calc_output_cap


@pytest.mark.parametrize("model,limit", [
    ("gemini-3.5-flash", 65536), ("gemini-3.1-pro-preview", 65536),
])
def test_text_rows_carry_the_live_output_limit(model, limit):
    assert resolve("gemini", model).max_output_tokens == limit


def test_the_limit_clamps_but_never_raises_the_cap():
    assert calc_output_cap(1_048_576, max_output=65536) == 32768
    assert calc_output_cap(1_048_576, max_output=8192) == 8192


def test_filled_limits_are_positive_ints():
    from llmkit.model_info import get_lookup
    rows = [i for i in get_lookup("gemini").iter_models() if i.max_output_tokens is not None]
    assert len(rows) >= 15
    assert all(isinstance(i.max_output_tokens, int) and i.max_output_tokens > 1000 for i in rows)
