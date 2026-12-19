"""Anthropic extended thinking: budget + cap must never exceed the model's output limit.

The receipt (/v1/models): max_tokens is 128000 on the 1M-window rows and 64000 on the
200K rows. The API refuses an oversize max_tokens (HTTP 400), so the builder clamps budget + default
cap to the row's max_output_tokens and refuses a budget that leaves no room for an answer.
"""
from __future__ import annotations

import pytest

from llmkit import LLMKitConfigurationError, Message, Role
from llmkit.output_cap import default_output_cap
from llmkit.providers.anthropic.convert import _build_chat_payload

MSGS = [Message(Role.USER, "hi")]


def _p(model, reasoning, **kw):
    return _build_chat_payload(model, MSGS, reasoning=reasoning, **kw)


@pytest.mark.parametrize("model,limit", [
    ("claude-opus-4-6", 128000), ("claude-haiku-5-5", 128000),
    ("claude-opus-4-5-20251101", 64000),
])
def test_bundle_carries_the_live_output_limit(model, limit):
    from llmkit.model_resolve import resolve
    assert resolve("anthropic", model).max_output_tokens == limit


def test_budget_plus_cap_inside_the_limit_is_unchanged():
    assert _p("claude-opus-4-6", {"budget_tokens": 50000})["max_tokens"] == 50000 + 32768


def test_budget_plus_cap_is_clamped_to_the_model_limit():
    p = _p("claude-sonnet-4-6", {"budget_tokens": 100000})
    assert p["max_tokens"] == 128000 and p["thinking"]["budget_tokens"] == 100000


def test_budget_at_or_above_the_limit_is_refused():
    with pytest.raises(LLMKitConfigurationError, match="output limit"):
        _p("claude-opus-4-6", {"budget_tokens": 130000})
    with pytest.raises(LLMKitConfigurationError, match="output limit"):
        _p("claude-sonnet-4-6", {"budget_tokens": 128000})


def test_row_without_a_limit_is_not_clamped(monkeypatch):
    # The no-clamping law: a row with no max_output_tokens resolves its cap
    # through the normal ladder, never a provider hard-coded default. Every
    # bundled anthropic row documents a limit today, so a synthetic row
    # carries the case.
    import llmkit.model_resolve as model_resolve
    import llmkit.output_cap as output_cap
    from llmkit.model_info import ModelInfo

    row = ModelInfo(
        id="claude-synthetic", provider="anthropic",
        context_window=131_072, reasoning_profile="claude-fable-5",
    )
    monkeypatch.setattr(model_resolve, "resolve", lambda p, mid, **kw: row)
    monkeypatch.setattr(output_cap, "resolve", lambda p, mid, **kw: row)
    assert _p("claude-synthetic", "max")["max_tokens"] == default_output_cap("anthropic", "claude-synthetic").tokens


def test_passed_model_info_row_carries_the_limit(monkeypatch):
    # The passed row's limit clamps the lifted cap; the bundle resolves
    # only when the passed row carries no limit. The passed row must
    # name a bundled profile that offers budget, so the pin reads the
    # live thinking row's profile name.
    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import resolve as _resolve
    import llmkit.model_resolve as model_resolve
    import llmkit.output_cap as output_cap

    profile_name = _resolve("anthropic", "claude-opus-4-6").reasoning_profile
    row = ModelInfo(
        id="claude-passed", provider="anthropic",
        context_window=131_072, max_output_tokens=2000,
        reasoning_profile=profile_name,
    )
    bundle_row = ModelInfo(
        id="claude-passed", provider="anthropic",
        context_window=131_072, max_output_tokens=64000,
        reasoning_profile=profile_name,
    )
    monkeypatch.setattr(model_resolve, "resolve", lambda *a, **kw: bundle_row)
    monkeypatch.setattr(output_cap, "resolve", lambda p, mid, **kw: row)
    p = _p("claude-passed", {"budget_tokens": 1024}, model_info=row)
    # budget + the default cap clamps to the PASSED row's 2000, never
    # the bundle's 64000.
    assert p["max_tokens"] == 2000


def test_resolved_output_cap_is_clamped_with_the_budget_too():
    p = _p("claude-sonnet-4-6", {"budget_tokens": 100000}, output_cap=30000)
    assert p["max_tokens"] == 128000
