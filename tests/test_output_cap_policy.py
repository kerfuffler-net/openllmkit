"""Output-cap policy: every provider always sends a max-output cap.

Order: bundle value (highest) > calculated > provider fallthrough. The ladder always ends in an
int. Calculated = min(known output limit, max(floor, min(ceiling, 10% of context))), with a
higher floor for thinking models (thinking tokens count against the cap), never above half the
window. Caller options override everything.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmkit import Message, Role
from llmkit.model_info import ModelInfo
from llmkit.output_cap import (
    CEILING_TOKENS,
    FLOOR_TOKENS,
    THINKING_FLOOR_TOKENS,
    calc_output_cap,
    default_output_cap,
    output_cap_for,
)

DATA = Path(__file__).resolve().parent.parent / "src" / "llmkit" / "data"
MSGS = [Message(Role.USER, "hi")]


def test_constants():
    assert (FLOOR_TOKENS, CEILING_TOKENS) == (4096, 32768)
    assert THINKING_FLOOR_TOKENS > FLOOR_TOKENS


@pytest.mark.parametrize("ctx,thinking,max_out,expected", [
    (1_048_576, False, None, 32768),     # 10% = 104857 -> ceiling
    (131_072, False, None, 13107),       # 10% inside the band
    (32_768, False, None, 4096),         # 10% = 3276 -> floor
    (8_192, False, None, 4096),          # floor, exactly half the window
    (2_048, False, None, 1024),          # never above half the window
    (65_536, True, None, 16384),         # thinking floor beats 10% = 6553
    (32_768, True, None, 16384),         # thinking floor, exactly half the window
    (1_048_576, True, None, 32768),      # ceiling still caps
    (1_048_576, False, 8192, 8192),      # a known output limit clamps
    (1_048_576, False, 2000, 2000),
])
def test_calc_output_cap(ctx, thinking, max_out, expected):
    assert calc_output_cap(ctx, thinking=thinking, max_output=max_out) == expected


def test_calc_needs_a_window():
    assert calc_output_cap(None) is None


def _info(**kw):
    return ModelInfo(id="m", provider="openai", **kw)


def test_bundle_value_has_highest_precedence():
    cap = output_cap_for("openai", _info(context_window=1_048_576, default_max_tokens=1234))
    assert (cap.tokens, cap.source) == (1234, "bundle")


def test_calculated_when_the_bundle_is_silent():
    cap = output_cap_for("openai", _info(context_window=1_048_576))
    assert (cap.tokens, cap.source) == (32768, "calculated")


def test_thinking_rows_use_the_thinking_floor():
    cap = output_cap_for("openai", _info(context_window=65_536, capabilities={"thinking": True}))
    assert (cap.tokens, cap.source) == (16384, "calculated")


def test_known_output_limit_clamps_the_calculation():
    cap = output_cap_for("openai", _info(context_window=1_048_576, max_output_tokens=8192))
    assert cap.tokens == 8192


@pytest.mark.parametrize("info", [None, _info()])
def test_fallthrough_when_nothing_better(info):
    cap = output_cap_for("openai", info)
    assert (cap.tokens, cap.source) == (8192, "fallthrough")


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
def test_every_bundle_declares_a_fallthrough(provider):
    data = json.loads((DATA / f"{provider}_models.json").read_text(encoding="utf-8"))
    assert isinstance(data["fallthrough_max_tokens"], int) and data["fallthrough_max_tokens"] > 0


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama"])
def test_no_uniform_placeholder_rows_remain(provider):
    """Every explicit bundle number must be a decision, not the old uniform 8192/16384 house value."""
    models = json.loads((DATA / f"{provider}_models.json").read_text(encoding="utf-8"))["models"]
    bad = [k for k, v in models.items() if isinstance(v, dict) and "default_max_tokens" in v]
    assert bad == []


def test_default_output_cap_resolves_families():
    assert default_output_cap("ollama", "qwen3.8:27b").tokens == default_output_cap("ollama", "qwen3.8").tokens
    assert default_output_cap("openai", "totally-unknown-model-xyz").source == "fallthrough"


# -- the wire: every provider sends a cap, caller overrides win ---------------------------

def test_openai_wire():
    from llmkit.providers.openai.convert import _build_payload

    assert _build_payload("gpt-5.6-sol", MSGS, stream=False)["max_completion_tokens"] == 32768
    assert _build_payload("totally-unknown-model-xyz", MSGS, stream=False)["max_tokens"] == 8192
    p = _build_payload("gpt-5.6-sol", MSGS, stream=False, options={"max_tokens": 100})
    assert p["max_completion_tokens"] == 100


def test_anthropic_wire():
    from llmkit.providers.anthropic.convert import _build_chat_payload

    assert _build_chat_payload("no-such-model", MSGS)["max_tokens"] == 8192
    assert _build_chat_payload("claude-haiku-4-5", MSGS)["max_tokens"] >= 4096
    assert _build_chat_payload("claude-haiku-4-5", MSGS, options={"max_tokens": 55})["max_tokens"] == 55


def test_gemini_wire():
    from llmkit.providers.gemini.convert import _build_chat_payload

    def gen(model, **kw):
        return _build_chat_payload(model, MSGS, **kw)["generationConfig"]

    assert gen("gemini-3.5-flash")["maxOutputTokens"] == 32768
    assert gen("gemini-unknown-zz")["maxOutputTokens"] == 8192
    assert gen("gemini-3.5-flash", options={"max_tokens": 50})["maxOutputTokens"] == 50


def test_ollama_wire():
    from llmkit.providers.ollama.payload import _build_chat_payload

    def opts(model, **kw):
        return _build_chat_payload(model, MSGS, stream=False, **kw)["options"]

    assert opts("unknown-model-x")["num_predict"] == 8192
    assert opts("qwen3.8:27b")["num_predict"] == default_output_cap("ollama", "qwen3.8:27b").tokens
    assert opts("qwen3.8", options={"num_predict": 100})["num_predict"] == 100
    assert opts("qwen3.8", options={"max_tokens": 77})["num_predict"] == 77


# -- the auto faces clamp to a row's known output limit --------------------

def test_bundle_value_clamps_to_known_output_limit():
    cap = output_cap_for("openai", _info(
        context_window=1_048_576, default_max_tokens=1234,
        max_output_tokens=1000))
    assert (cap.tokens, cap.source) == (1000, "bundle")


def test_fallthrough_clamps_to_known_output_limit():
    cap = output_cap_for("openai", _info(max_output_tokens=2000))
    assert (cap.tokens, cap.source) == (2000, "fallthrough")


def test_minimax_row_rides_its_live_proven_limit():
    from llmkit.model_resolve import resolve
    assert resolve("ollama", "minimax-m3:cloud").max_output_tokens == 131072
    cap = default_output_cap("ollama", "minimax-m3:cloud")
    assert cap.tokens <= 131072
    from llmkit.providers.ollama.payload import _build_chat_payload
    assert (_build_chat_payload("minimax-m3:cloud", MSGS, stream=False)
            ["options"]["num_predict"]) == cap.tokens
