"""The pure reasoning-level resolver (spec 110 v2).

off / on / max (plus the explicit dict layer) resolve to a provider-native
setting from a per-model data row. Rows come from live probes
(plans/2026-10-15_dp_a3_reasoning.md). No network, no payload wiring here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmkit.errors import LLMKitRequestError, LLMKitNotSupportedError
from llmkit.reasoning import ResolvedReasoning, resolve_reasoning

DATA = Path(__file__).resolve().parent.parent / "src" / "llmkit" / "data"


def R(provider, model, level):
    return resolve_reasoning(provider, model, level)


# -- unset / bad input ------------------------------------------------------

def test_unset_is_none():
    assert R("openai", "gpt-5", None) is None


@pytest.mark.parametrize("bad", [True, False])
def test_bool_is_refused(bad):
    with pytest.raises(LLMKitRequestError):
        R("openai", "gpt-5", bad)


def test_unknown_string_is_refused():
    with pytest.raises(LLMKitRequestError):
        R("openai", "gpt-5", "medium")


def test_dict_layer_invalid_effort_is_a_request_error():
    # A malformed per-call effort VALUE is per-call input
    # (LLMKitRequestError), not a missing capability.
    with pytest.raises(LLMKitRequestError):
        R("openai", "gpt-5", {"effort": "not-a-listed-level"})


def test_provider_without_reasoning_is_refused():
    for p in ("mock", "onnx", "stub"):
        with pytest.raises(LLMKitNotSupportedError):
            R(p, "whatever", "on")


# -- openai -----------------------------------------------------------------

def test_gpt5_levels():
    off = R("openai", "gpt-5", "off")
    assert off.native == {"reasoning_effort": "minimal"}
    assert off.exact is True and off.rung == "bundled-exact"
    assert R("openai", "gpt-5", "on").native == {"reasoning_effort": "medium"}
    assert R("openai", "gpt-5", "max").native == {"reasoning_effort": "high"}


def test_gpt6_family_levels():
    assert R("openai", "gpt-6-sol", "off").native == {"reasoning_effort": "none"}
    assert R("openai", "gpt-6-sol", "max").native == {"reasoning_effort": "xhigh"}
    assert R("openai", "gpt-6-sol", "on").rung == "bundled-exact"


def test_gpt55_uses_its_own_row_not_gpt5():
    r = R("openai", "gpt-5.5", "max")
    assert r.native == {"reasoning_effort": "xhigh"}
    assert R("openai", "gpt-5.6-sol", "off").native == {"reasoning_effort": "none"}


def test_o3_profile_probed_2026_10_28():
    # Live probe: o3 rejects none/minimal (400, supported: low/medium/high/xhigh);
    # xhigh is accepted but produced 0 reasoning tokens (3 of 3), so it is not a level.
    assert R("openai", "o3", "on").native == {"reasoning_effort": "medium"}
    assert R("openai", "o3", "max").native == {"reasoning_effort": "high"}
    off = R("openai", "o3", "off")
    assert off.native == {"reasoning_effort": "low"} and off.exact is False
    with pytest.raises(LLMKitRequestError):
        R("openai", "o3", {"effort": "xhigh"})


def test_provider_prefix_is_stripped():
    assert R("openai", "openai/gpt-5", "on").native == {"reasoning_effort": "medium"}





# -- anthropic --------------------------------------------------------------

def test_opus5_levels():
    off = R("anthropic", "claude-opus-5", "off")
    assert off.native == {"thinking": {"type": "disabled"}} and off.exact is True
    on = R("anthropic", "claude-opus-5", "on")
    assert on.native == {"thinking": {"type": "adaptive"},
                         "output_config": {"effort": "medium"}}
    mx = R("anthropic", "claude-opus-5", "max")
    assert mx.native["output_config"] == {"effort": "max"}


def test_fable_cannot_disable_so_off_is_degraded():
    off = R("anthropic", "claude-fable-5", "off")
    assert off.exact is False and off.warning
    assert off.native["output_config"] == {"effort": "low"}
    assert "disabled" not in json.dumps(off.native)
    assert R("anthropic", "claude-fable-5-1", "off").exact is False


def test_haiku45_has_no_effort_only_budget():
    off = R("anthropic", "claude-haiku-4-5-20251001", "off")
    assert off.native == {} and off.exact is True
    on = R("anthropic", "claude-haiku-4-5-20251001", "on")
    assert on.rung == "bundled-exact"
    assert on.native == {"thinking": {"type": "enabled", "budget_tokens": 4096}}
    with pytest.raises(LLMKitRequestError):
        R("anthropic", "claude-haiku-4-5-20251001", {"effort": "low"})


def test_explicit_effort_is_checked_against_the_row():
    r = R("anthropic", "claude-opus-4-6", {"effort": "max"})
    assert r.native["output_config"] == {"effort": "max"} and r.requested == {"effort": "max"}
    with pytest.raises(LLMKitRequestError):
        R("anthropic", "claude-opus-4-6", {"effort": "xhigh"})   # live 400 listed high/low/max/medium
    assert R("anthropic", "claude-opus-5", {"effort": "xhigh"}).native["output_config"] == {"effort": "xhigh"}


def test_explicit_budget():
    r = R("anthropic", "claude-haiku-4-5-20251001", {"budget_tokens": 2048})
    assert r.native == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    with pytest.raises(LLMKitNotSupportedError):
        R("anthropic", "claude-opus-5", {"budget_tokens": 2048})   # enabled is refused live
    with pytest.raises(LLMKitRequestError):
        R("anthropic", "claude-haiku-4-5-20251001", {"budget_tokens": 100})  # API minimum is 1024


# -- gemini -----------------------------------------------------------------

def test_gemini_35_and_38_differ_on_off():
    assert R("gemini", "gemini-3.5-flash", "off").native == {
        "thinkingConfig": {"thinkingLevel": "minimal"}}
    off38 = R("gemini", "gemini-3.8-flash", "off")
    assert off38.native == {"thinkingConfig": {"thinkingLevel": "low"}}
    assert off38.exact is False      # low still thinks (live: 46-1180 thought tokens on one measured run)
    assert R("gemini", "gemini-3.8-flash", "max").native == {
        "thinkingConfig": {"thinkingLevel": "high"}}





def test_gemini_probed_profiles_2026_10_28():
    # Live probe: 3.6-flash and 3-flash-preview accept minimal (0 thought tokens = real off);
    # 3.7-flash and 3.1-pro-preview reject minimal with a 400, so off is a degraded low.
    for m in ("gemini-3.6-flash", "gemini-3-flash-preview"):
        off = R("gemini", m, "off")
        assert off.native["thinkingConfig"]["thinkingLevel"] == "minimal" and off.exact is True
    for m in ("gemini-3.7-flash", "gemini-3.1-pro-preview"):
        off = R("gemini", m, "off")
        assert off.native["thinkingConfig"]["thinkingLevel"] == "low" and off.exact is False
        with pytest.raises(LLMKitRequestError):
            R("gemini", m, {"effort": "minimal"})


def test_gemini_explicit_effort_checked():
    with pytest.raises(LLMKitRequestError):
        R("gemini", "gemini-3.8-flash", {"effort": "minimal"})   # live 400


# -- ollama -----------------------------------------------------------------

def test_ollama_think_bool():
    assert R("ollama", "kimi-k2.7-code:cloud", "on").native == {"think": True}
    assert R("ollama", "kimi-k2.7-code:cloud", "max").native == {"think": True}
    off = R("ollama", "kimi-k2.7-code:cloud", "off")
    assert off.native == {"think": False} and off.exact is True
    with pytest.raises(LLMKitRequestError):
        R("ollama", "kimi-k2.7-code:cloud", {"effort": "low"})


# -- the data file ----------------------------------------------------------

def test_reasoning_blocks_shape():
    # The mapping lives in each bundle's top-level `reasoning` block (schema 4).
    assert not (DATA / "reasoning_rows.json").exists()
    for pname in ("openai", "anthropic", "gemini", "ollama", "vllm"):
        d = json.loads((DATA / f"{pname}_models.json").read_text())
        for key, row in d["reasoning"]["profiles"].items():
            for lvl in ("off", "on", "max"):
                assert "native" in row[lvl] and isinstance(row[lvl]["exact"], bool), (pname, key, lvl)
            assert isinstance(row["levels"], list), (pname, key)


def test_result_type():
    assert isinstance(R("openai", "gpt-5", "on"), ResolvedReasoning)


def test_gemini_argon_rung_realignment_2026_12_11():
    # Live probes: 2026-10-28 (minimal 400; low/medium 0 thought tokens;
    # high 1789-2400) drove off=low exact + on=high exact:false; the
    # 2026-12-11 morning probe (direct HTTP, 200 + STOP + total 41) read
    # thinkingLevel medium ACCEPTED server-side, so the on-rung moves to
    # medium, byte-exact. Off stays low (exact), max stays high.
    assert R("gemini", "gemini-4-argon", "off").native["thinkingConfig"]["thinkingLevel"] == "low"
    assert R("gemini", "gemini-4-argon", "off").exact is True
    on = R("gemini", "gemini-4-argon", "on")
    assert on.native["thinkingConfig"]["thinkingLevel"] == "medium" and on.exact is True
    assert R("gemini", "gemini-4-argon", "max").native["thinkingConfig"]["thinkingLevel"] == "high"


def test_gemini_image_and_robotics_probed_2026_10_28():
    # Live probe: customtools matches 3.1-pro-preview (low 822 / medium 1423 / high 2605,
    # minimal and budget 0 rejected). Flash image models: low and medium rejected, minimal=0
    # thoughts, high thinks. nano-banana accepts minimal/medium/high. robotics-er: all four
    # levels scale and budget scales.
    def lvl(m, x):
        return R("gemini", m, x).native["thinkingConfig"]["thinkingLevel"]
    assert lvl("gemini-3.1-pro-preview-customtools", "on") == "medium"
    assert R("gemini", "gemini-3.1-pro-preview-customtools", "off").exact is False
    assert lvl("gemini-nano-banana-2.1", "off") == "minimal"
    assert lvl("gemini-3.1-flash-image", "on") == "high"
    assert lvl("gemini-3.1-flash-lite-image", "off") == "minimal"
    assert lvl("gemini-robotics-er-2-preview", "on") == "medium"
    with pytest.raises(LLMKitRequestError):
        R("gemini", "gemini-3.1-flash-image", {"effort": "medium"})


def test_unknown_reasoning_dict_key_is_a_request_error():
    # A dict with an unknown single key is a per-call input bug
    # (the provider may fully support reasoning): typed request
    # error, never NotSupported and never a silent fall-through
    # into the budget path.
    with pytest.raises(LLMKitRequestError, match="reasoning dict must have exactly one key"):
        R("gemini", "gemini-3.1-flash-image", {"thinking_mode": "on"})
