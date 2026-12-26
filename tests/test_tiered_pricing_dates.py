"""llmkit R6 -- tiered pricing + effective dates
plus the cache-math fixes.

Scope: schema_version 3 gains tiers /
rate_steps / cache_write_per_million; per-request CLIFF selection on the
FULL PROMPT PACKAGE (canonical input_tokens -- Anthropic's explicit
basis); cached reads are a SUBSET of input (the double-bill dies:
(in - cached) at the input rate + cached at the cached rate); cache
writes bill at the write rate when present (None = unbilled, the
documented limitation); absolute rates only (multipliers transcribed
at entry); now= injectable for step selection.
"""

from __future__ import annotations

import datetime
import json

import pytest

from llmkit import pricing
from llmkit.errors import LLMKitConfigurationError
from llmkit.model_info import ModelInfoLookup
from llmkit.model_info_parse import SCHEMA_VERSION


def _data(models, *, provider="openai", version=None):
    return json.dumps({
        "schema_version": version if version is not None else SCHEMA_VERSION,
        "provider": provider,
        "models": models,
        "defaults": {},
    })


def _lookup_pricing(monkeypatch, entry, *, provider="openai", version=None):
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": _data(
            {"m": entry}, provider=provider, version=version,
        ),
    )
    return ModelInfoLookup(provider).lookup("m").pricing


def _cc(model, usage, table=None, now=None):
    """compute_cost over one table row (pure: ModelPricing + usage)."""
    row = None if table is None else table.get(model)
    row = None if row is None else pricing.coerce_pricing(model, row)
    return pricing.compute_cost(row, usage, now=now)

def _bundled(model_id):
    from llmkit.model_info import get_lookup
    for prov in ("anthropic", "gemini", "openai", "ollama", "onnx", "vllm"):
        lk = get_lookup(prov)
        row = lk.lookup(model_id)
        if row is not None and row.pricing is not None:
            return row.pricing
    return None


# --- parser: schema v3 + the new pricing members ----------------------------

def test_schema_v3():
    assert SCHEMA_VERSION == 4


def test_v2_bundle_rejected(monkeypatch):
    """A v2 bundle under the v3 loader fails loud."""
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": _data({"m": {}}, version=2),
    )
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        ModelInfoLookup("openai").lookup("m")


def test_tiers_parse(monkeypatch):
    p = _lookup_pricing(monkeypatch, {"pricing": {
        "input_per_million": 2.0, "output_per_million": 12.0,
        "cached_input_per_million": 0.20,
        "tiers": [{"over_prompt_tokens": 200000,
                   "input_per_million": 4.0,
                   "output_per_million": 18.0,
                   "cached_input_per_million": 0.40}],
    }})
    assert p.tiers is not None and len(p.tiers) == 1
    t = p.tiers[0]
    assert t.over_prompt_tokens == 200000
    assert (t.input_per_million, t.output_per_million,
            t.cached_input_per_million) == (4.0, 18.0, 0.40)


def test_rate_steps_parse(monkeypatch):
    p = _lookup_pricing(monkeypatch, {"pricing": {
        "input_per_million": 2.0, "output_per_million": 10.0,
        "rate_steps": [{"effective_from": "2026-12-01",
                        "input_per_million": 4.0,
                        "output_per_million": 20.0,
                        "cached_input_per_million": 0.20}],
    }})
    assert p.rate_steps is not None and len(p.rate_steps) == 1
    s = p.rate_steps[0]
    assert s.effective_from == "2026-12-01"
    assert (s.input_per_million, s.output_per_million,
            s.cached_input_per_million) == (4.0, 20.0, 0.20)


def test_cache_write_parses(monkeypatch):
    p = _lookup_pricing(monkeypatch, {"pricing": {
        "input_per_million": 5.0, "output_per_million": 25.0,
        "cache_write_per_million": 6.25,
    }})
    assert p.cache_write_per_million == 6.25

# --- parser: strict validation -------------------------------
def _pricing_entry(extra, **over):
    p = {"input_per_million": 2.0, "output_per_million": 10.0}
    p.update(extra)
    return {"pricing": {**p, **over}}


def test_unknown_pricing_key_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="tierz"):
        _lookup_pricing(monkeypatch, _pricing_entry({}, tierz=1))


def test_unknown_tier_key_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="treshold"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [{"over_prompt_tokens": 1, "input_per_million": 2.0,
                        "output_per_million": 3.0, "treshold": 1}]}))


def test_unknown_step_key_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="from_date"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"rate_steps": [{"effective_from": "2026-12-01",
                             "input_per_million": 2.0,
                             "output_per_million": 3.0, "from_date": 1}]}))


def test_tiers_must_ascend(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="ascend"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [
                {"over_prompt_tokens": 300000, "input_per_million": 2.0,
                 "output_per_million": 3.0},
                {"over_prompt_tokens": 200000, "input_per_million": 2.0,
                 "output_per_million": 3.0}]}))


def test_duplicate_tier_threshold_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="ascend"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [
                {"over_prompt_tokens": 200000, "input_per_million": 2.0,
                 "output_per_million": 3.0},
                {"over_prompt_tokens": 200000, "input_per_million": 2.0,
                 "output_per_million": 3.0}]}))


def test_steps_must_ascend_by_date(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="ascend"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"rate_steps": [
                {"effective_from": "2026-12-01", "input_per_million": 2.0,
                 "output_per_million": 3.0},
                {"effective_from": "2026-11-01", "input_per_million": 2.0,
                 "output_per_million": 3.0}]}))


def test_step_effective_from_must_be_iso_date(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="effective_from"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"rate_steps": [{"effective_from": "December 1",
                             "input_per_million": 2.0,
                             "output_per_million": 3.0}]}))


def test_tier_threshold_must_be_positive_int(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="over_prompt_tokens"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [{"over_prompt_tokens": -5, "input_per_million": 2.0,
                        "output_per_million": 3.0}]}))
    with pytest.raises(LLMKitConfigurationError, match="over_prompt_tokens"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [{"over_prompt_tokens": True, "input_per_million": 2.0,
                        "output_per_million": 3.0}]}))


def test_tier_missing_input_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="input_per_million"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [{"over_prompt_tokens": 200000,
                        "output_per_million": 3.0}]}))


def test_tier_negative_rate_rejected(monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="nonnegative finite"):
        _lookup_pricing(monkeypatch, _pricing_entry(
            {"tiers": [{"over_prompt_tokens": 200000,
                        "input_per_million": -4.0,
                        "output_per_million": 3.0}]}))


# --- compute_cost: the subset fix + write billing ---------------------------
def test_cached_reads_no_longer_double_billed():
    # Billing law: canonical input_tokens is the TOTAL prompt (the
    # fold); an additive math that billed the cached portion inside
    # input AND again at the cached rate (+80% on the probe) was
    # wrong. Subset law: (in - cached) at the input rate.
    table = {"m": (4.00, 20.00, 0.40)}
    cost = _cc("m", {
        "input_tokens": 1_000_000,
        "output_tokens": 100_000,
        "cached_input_tokens": 800_000,
    }, table=table)
    # 200k uncached x 4.00 + 800k x 0.40 + 100k x 20.00
    assert abs(cost - 3.12) < 1e-9

def test_cached_none_bills_at_input_rate_subset_math():
    table = {"m": (4.00, 20.00, None)}
    cost = _cc("m", {
        "input_tokens": 1_000_000, "output_tokens": 1_000_000,
        "cached_input_tokens": 1_000_000,
    }, table=table)
    assert abs(cost - 24.00) < 1e-9

def test_cached_over_input_bills_within_the_package():
    # The subset invariant is enforced at bill time: the buckets
    # clamp to the package (read first, then write), so an
    # over-reported read bills only what the package carries and
    # the billed input-side total equals the package -- never a
    # negative remainder, never a bucket beyond the total.
    table = {"m": (4.00, 20.00, 0.40)}
    cost = _cc("m", {
        "input_tokens": 500_000, "output_tokens": 0,
        "cached_input_tokens": 800_000,
    }, table=table)
    assert abs(cost - 0.20) < 1e-9

def test_no_cached_key_unaffected():
    table = {"m": (4.00, 20.00, 0.40)}
    cost = _cc("m", {
        "input_tokens": 1_000_000, "output_tokens": 1_000_000,
    }, table=table)
    assert abs(cost - 24.00) < 1e-9

def test_cache_writes_bill_at_write_rate():
    # Research: writes bill at a PREMIUM (Anthropic 1.25x-2x base
    # input). Creation tokens sit inside the canonical package, so
    # they are carved out and billed at the write rate.
    table = {"m": pricing.ModelPricing(
        input_per_million=4.00, output_per_million=20.00,
        cache_write_per_million=5.00)}
    cost = _cc("m", {
        "input_tokens": 1_000_000, "output_tokens": 0,
        "cache_creation_input_tokens": 200_000,
    }, table=table)
    # 800k uncached x 4.00 + 200k written x 5.00
    assert abs(cost - 4.20) < 1e-9

def test_cache_write_none_rides_input_rate():
    # None = no write premium documented: the creation tokens ride
    # inside the package at the input rate (today's behavior).
    table = {"m": (4.00, 20.00)}
    cost = _cc("m", {
        "input_tokens": 1_000_000, "output_tokens": 0,
        "cache_creation_input_tokens": 200_000,
    }, table=table)
    assert abs(cost - 4.00) < 1e-9

# --- compute_cost: tier + step selection (the cliff law) ----------------------
def _mp(**over):
    return pricing.ModelPricing(input_per_million=2.0, output_per_million=12.0,
                                cached_input_per_million=0.20, **over)

def test_tier_cliff_reprices_the_full_request():
    # Research: over the threshold, the ENTIRE request bills at the
    # tier rates (OpenAI: "for the full request"; Anthropic: "pays
    # the higher prices even when part of its prompt is a cache hit").
    below = _cc("m", {"input_tokens": 150_000,
                                       "output_tokens": 1_000_000},
                                 table={"m": _mp(tiers=[pricing.PricingTier(
                                     over_prompt_tokens=200_000,
                                     input_per_million=4.0,
                                     output_per_million=18.0,
                                     cached_input_per_million=0.40)])})
    assert abs(below - 12.30) < 1e-9  # 0.30 + 12.00
    over = _cc("m", {"input_tokens": 250_000,
                                      "output_tokens": 1_000_000},
                                table={"m": _mp(tiers=[pricing.PricingTier(
                                    over_prompt_tokens=200_000,
                                    input_per_million=4.0,
                                    output_per_million=18.0,
                                    cached_input_per_million=0.40)])})
    assert abs(over - 19.00) < 1e-9  # cliff: 250k*4 = 1.00 + 1M*18.00

def test_tier_boundary_is_strictly_greater():
    table = {"m": _mp(tiers=[pricing.PricingTier(
        over_prompt_tokens=200_000, input_per_million=4.0,
        output_per_million=18.0)])}
    at = _cc("m", {"input_tokens": 200_000}, table=table)
    assert abs(at - 0.40) < 1e-9  # base 2.00
    over = _cc("m", {"input_tokens": 200_001}, table=table)
    assert abs(over - 0.800004) < 1e-9  # cliff: 200_001 * 4.00

def test_tier_basis_is_the_prompt_package():
    # input_tokens IS the full package (the fold; Anthropic: "counts
    # all of its input tokens, including cache reads and cache
    # writes") -- no recomputation, no cached arithmetic on the
    # threshold.
    table = {"m": _mp(tiers=[pricing.PricingTier(
        over_prompt_tokens=200_000, input_per_million=4.0,
        output_per_million=18.0, cached_input_per_million=0.40)])}
    cost = _cc("m", {"input_tokens": 250_000,
                                     "output_tokens": 0,
                                     "cached_input_tokens": 250_000},
                               table=table)
    assert abs(cost - 0.10) < 1e-9  # all-cached: 250k * 0.40

def test_step_selects_by_effective_date():
    table = {"m": _mp(rate_steps=[pricing.PricingStep(
        effective_from="2026-12-01", input_per_million=4.0,
        output_per_million=20.0, cached_input_per_million=0.40)])}
    before = _cc("m", {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
        table=table, now=datetime.date(2026, 11, 30))
    assert abs(before - 14.00) < 1e-9  # intro: 2.00 + 12.00
    on = _cc("m", {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
        table=table, now=datetime.date(2026, 12, 1))
    assert abs(on - 24.00) < 1e-9  # 4.00 + 20.00 (the day it lands)

def test_last_matching_step_wins():
    table = {"m": _mp(rate_steps=[
        pricing.PricingStep(effective_from="2026-11-01",
                            input_per_million=3.0, output_per_million=15.0),
        pricing.PricingStep(effective_from="2026-12-01",
                            input_per_million=4.0, output_per_million=20.0),
    ])}
    cost = _cc("m", {"input_tokens": 1_000_000,
                                     "output_tokens": 1_000_000},
                               table=table, now=datetime.date(2026, 12, 1))
    assert abs(cost - 24.00) < 1e-9  # the December step

def test_step_composes_with_its_own_tiers():
    # A step may carry tiers for its period (the doubling + the
    # cliff together -- Gemini Argon after its effective date).
    table = {"m": _mp(rate_steps=[pricing.PricingStep(
        effective_from="2026-12-01", input_per_million=4.0,
        output_per_million=20.0, cached_input_per_million=0.40,
        tiers=[pricing.PricingTier(over_prompt_tokens=200_000,
                                   input_per_million=8.0,
                                   output_per_million=36.0)])])}
    big = _cc("m", {"input_tokens": 250_000,
                                     "output_tokens": 1_000_000},
                               table=table, now=datetime.date(2026, 12, 1))
    assert abs(big - 38.00) < 1e-9  # 2.00 + 36.00
    pre = _cc("m", {"input_tokens": 250_000,
                                     "output_tokens": 1_000_000},
                               table=table, now=datetime.date(2026, 11, 30))
    assert abs(pre - 12.50) < 1e-9  # base rates: 0.50 + 12.00

def test_tier_missing_cached_falls_back_to_tier_input():
    table = {"m": _mp(tiers=[pricing.PricingTier(
        over_prompt_tokens=200_000, input_per_million=4.0,
        output_per_million=18.0)])}
    cost = _cc("m", {"input_tokens": 250_000,
                                      "output_tokens": 0,
                                      "cached_input_tokens": 100_000},
                                table=table)
    assert abs(cost - 1.00) < 1e-9  # 150k*4.00 + 100k*4.00

def test_now_defaults_to_wall_clock():
    # now=None -> today. A step effective 2020-01-01 applies without
    # passing anything (the default path every real call takes).
    table = {"m": _mp(rate_steps=[pricing.PricingStep(
        effective_from="2020-01-01", input_per_million=4.0,
        output_per_million=20.0)])}
    cost = _cc("m", {"input_tokens": 1_000_000,
                                      "output_tokens": 1_000_000},
                                table=table)
    assert abs(cost - 24.00) < 1e-9


# --- end-to-end: the bundled data (schema v3 + the transcribed cases) ---------
def test_all_bundled_files_are_v3():
    # Name is historical (schema 3 era); the pin asserts EVERY bundled
    # file carries the CURRENT SCHEMA_VERSION (mock joined the bundled
    # set with an EMPTY-but-valid catalog -- its models live in
    # providers/mock/data.py; 7 files).
    import json
    import pathlib
    from llmkit.model_info_parse import SCHEMA_VERSION
    data = pathlib.Path(pricing.__file__).parent / "data"
    files = sorted(data.glob("*_models.json"))
    assert len(files) == 7
    for f in files:
        with open(f, encoding="utf-8") as fh:
            assert json.load(fh)["schema_version"] == SCHEMA_VERSION, f.name

def test_all_bundled_files_load_under_v3():
    from llmkit.model_info import ModelInfoLookup
    for prov in ("anthropic", "gemini", "openai", "ollama", "onnx", "vllm"):
        assert list(ModelInfoLookup(prov).iter_models()), prov

def test_lookup_returns_modelpricing_from_bundled():
    p = _bundled("claude-opus-4-8")
    assert isinstance(p, pricing.ModelPricing)
    assert (p.input_per_million, p.output_per_million) == (5.00, 25.00)
    assert p.cached_input_per_million == 0.50
    assert p.cache_write_per_million == 6.25  # 1.25x: the 5m write

def test_gemini_31_pro_carries_the_200k_tier():
    p = _bundled("gemini-3.1-pro-preview")
    assert p.tiers and p.tiers[0].over_prompt_tokens == 200_000
    assert p.tiers[0].input_per_million == 4.00
    assert p.tiers[0].cached_input_per_million == 0.40
    below = pricing.compute_cost(_bundled("gemini-3.1-pro-preview"),
        {"input_tokens": 150_000, "output_tokens": 1_000_000})
    assert abs(below - 12.30) < 1e-9      # 0.30 + 12.00 (base)
    over = pricing.compute_cost(_bundled("gemini-3.1-pro-preview"),
        {"input_tokens": 250_000, "output_tokens": 1_000_000})
    assert abs(over - 19.00) < 1e-9       # the cliff reprices all 250k

def test_gemini_4_argon_folds_to_post_intro_base():
    p = _bundled("gemini-4-argon")
    assert not p.rate_steps
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    cost = pricing.compute_cost(_bundled("gemini-4-argon"), usage,
                                now=datetime.date(2026, 12, 1))
    assert abs(cost - 24.00) < 1e-9       # 4.00 + 20.00 base

def test_gemini_38_flash_steps_jan_1():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    pre = pricing.compute_cost(_bundled("gemini-3.8-flash"), usage,
                               now=datetime.date(2026, 12, 31))
    assert abs(pre - 4.50) < 1e-9         # promo 0.75 + 3.75
    post = pricing.compute_cost(_bundled("gemini-3.8-flash"), usage,
                                now=datetime.date(2027, 1, 1))
    assert abs(post - 9.00) < 1e-9        # 1.50 + 7.50

def test_sol_carries_the_272k_tier():
    p = _bundled("gpt-5.6-sol")
    assert p.tiers and p.tiers[0].over_prompt_tokens == 272_000
    assert (p.tiers[0].input_per_million, p.tiers[0].output_per_million,
            p.tiers[0].cached_input_per_million) == (10.00, 45.00, 1.00)
    small = pricing.compute_cost(_bundled("gpt-5.6-sol"),
        {"input_tokens": 200_000, "output_tokens": 1_000_000})
    assert abs(small - 31.00) < 1e-9      # 1.00 + 30.00
    big = pricing.compute_cost(_bundled("gpt-5.6-sol"),
        {"input_tokens": 300_000, "output_tokens": 1_000_000})
    assert abs(big - 48.00) < 1e-9        # 3.00 + 45.00 (the full request)

def test_luna_carries_the_272k_multiplier_tier():
    # The model page documents 2x input / 1.5x output over 272K --
    # transcribed as absolute rates; the tier carries its own cached
    # face (0.04 = 2x the 0.02 short cached), held by the tier row.
    p = _bundled("gpt-5.6-luna")
    assert p.tiers and p.tiers[0].over_prompt_tokens == 272_000
    assert (p.tiers[0].input_per_million, p.tiers[0].output_per_million,
            p.tiers[0].cached_input_per_million) == (0.40, 1.80, 0.04)
    big = pricing.compute_cost(_bundled("gpt-5.6-luna"),
        {"input_tokens": 300_000, "output_tokens": 1_000_000})
    assert abs(big - 1.92) < 1e-9         # 0.12 + 1.80

def test_haiku_55_is_priced_by_prompt_length():
    p = _bundled("claude-haiku-5-5")
    assert p.tiers and p.tiers[0].over_prompt_tokens == 100_000
    small = pricing.compute_cost(_bundled("claude-haiku-5-5"),
        {"input_tokens": 80_000, "output_tokens": 0})
    assert abs(small - 0.008) < 1e-9      # 80k * 0.10
    big = pricing.compute_cost(_bundled("claude-haiku-5-5"),
        {"input_tokens": 150_000, "output_tokens": 0})
    assert abs(big - 0.075) < 1e-9        # 150k * 0.50 (the 5x cliff)

def test_haiku_55_tier_write_rate_composes():
    # The over-100K tier carries its own write premium (0.625 =
    # 1.25x the tier's 0.50 input): creation tokens carve out at it.
    cost = pricing.compute_cost(_bundled("claude-haiku-5-5"), {
        "input_tokens": 150_000, "output_tokens": 0,
        "cache_creation_input_tokens": 50_000})
    # 100k * 0.50 + 50k * 0.625
    assert abs(cost - 0.08125) < 1e-9

def test_sonnet_writes_bill_end_to_end():
    # Every anthropic row transcribes the 1.25x 5-minute write
    # rate; sonnet-5-5: 1.25 x 2.00 = 2.50.
    cost = pricing.compute_cost(_bundled("claude-sonnet-5-5"), {
        "input_tokens": 1_000_000, "output_tokens": 0,
        "cache_creation_input_tokens": 200_000})
    # 800k * 2.00 + 200k * 2.50
    assert abs(cost - 2.10) < 1e-9


def test_coerce_pricing_tiers_must_ascend():
    # compute_cost's selection takes the LAST tier the prompt package
    # exceeds: an unordered table would silently invert the rates.
    p = pricing.ModelPricing(
        input_per_million=1.0, output_per_million=2.0,
        tiers=(
            pricing.PricingTier(over_prompt_tokens=200_000,
                                input_per_million=0.5,
                                output_per_million=1.0),
            pricing.PricingTier(over_prompt_tokens=100_000,
                                input_per_million=0.6,
                                output_per_million=1.1),
        ),
    )
    with pytest.raises(LLMKitConfigurationError, match="must ascend"):
        pricing.coerce_pricing("m", p)


def test_coerce_pricing_steps_must_ascend() -> None:
    # The effective-date walk takes the LAST step whose date arrived:
    # a descending table would silently park on the wrong rate set.
    p = pricing.ModelPricing(
        input_per_million=1.0, output_per_million=2.0,
        rate_steps=(
            pricing.PricingStep(effective_from="2027-01-01"),
            pricing.PricingStep(effective_from="2026-01-01"),
        ),
    )
    with pytest.raises(LLMKitConfigurationError, match="must ascend"):
        pricing.coerce_pricing("m", p)
