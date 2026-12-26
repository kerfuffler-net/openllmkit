"""Core contract pins.

The render home composes prefix + message and caps once (a long
prefix can never push the face past the bound); the overflow rides
LLMKitRequestError (a caller-policy abort that keeps its recovery
payload); compute_cost refuses junk public rates, buried step rates,
non-integer tier thresholds, and clamps over-reported buckets; the
billing phrase stage normalizes both sides;
a None audio cap at the boundary refuses typed; a wire-face hook
failure degrades with its stack, a typed one logs plain, a bug-shaped
one propagates; the usage dict shape rides the one canonical home.
"""

from __future__ import annotations

import logging

import pytest

import llmkit
import llmkit.errors as E
from llmkit import ClientConfig
from llmkit.errors import (
    MAX_ERROR_MESSAGE_CHARS,
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitStreamTextOverflowError,
    _render_capped_error_line,
)
from llmkit.pricing import ModelPricing, PricingStep, PricingTier, compute_cost
from llmkit.provider_billing import is_billing_signal
from llmkit.types import CANONICAL_USAGE_KEYS, empty_usage


def test_long_prefix_render_stays_bounded():
    out = _render_capped_error_line("[prov" * 400 + "] ", "boom")
    assert len(out) <= MAX_ERROR_MESSAGE_CHARS
    assert "[truncated " in out


def test_provider_error_render_never_exceeds_cap():
    # The prefix alone is longer than the cap: the composed render
    # still obeys the bound.
    exc = LLMKitProviderError("provider" * 400, 500, "boom")
    assert exc.message == "boom"
    assert len(str(exc)) <= MAX_ERROR_MESSAGE_CHARS


def test_overflow_rides_request_error_law():
    exc = LLMKitStreamTextOverflowError("openai", "over the cap",
                                        partial_text="held")
    assert isinstance(exc, LLMKitRequestError)
    assert not isinstance(exc, LLMKitProviderError)
    assert exc.partial_text == "held"
    assert str(exc).startswith("[openai]")
    assert "over the cap" in str(exc)


def test_compute_cost_refuses_nonfinite_public_rate():
    with pytest.raises(LLMKitRequestError, match="finite non-negative"):
        compute_cost(
            ModelPricing(input_per_million=float("inf"),
                         output_per_million=1.0),
            {"input_tokens": 1, "output_tokens": 1})


def test_compute_cost_refuses_buried_step_rate():
    step = PricingStep(effective_from="2026-06-01",
                       input_per_million=float("nan"),
                       output_per_million=1.0)
    prices = ModelPricing(input_per_million=1.0, output_per_million=2.0,
                          rate_steps=(step,))
    with pytest.raises(LLMKitRequestError, match="step '2026-06-01'"):
        compute_cost(prices, {"input_tokens": 1, "output_tokens": 1})


def test_compute_cost_refuses_noninteger_tier_threshold():
    tier = PricingTier(over_prompt_tokens="big",
                       input_per_million=1.0, output_per_million=2.0)
    with pytest.raises(LLMKitRequestError, match="positive non-boolean"):
        compute_cost(
            ModelPricing(input_per_million=1.0, output_per_million=2.0,
                         tiers=(tier,)),
            {"input_tokens": 1, "output_tokens": 1})


def _cache_pricing():
    return ModelPricing(input_per_million=3.0, output_per_million=2.0,
                        cached_input_per_million=1.0,
                        cache_write_per_million=4.0)


def test_compute_cost_honest_cache_buckets_bill_exactly():
    from llmkit.pricing import PER_MILLION

    prices = _cache_pricing()
    cost = compute_cost(prices, {
        "input_tokens": 1000, "output_tokens": 10,
        "cached_input_tokens": 300,
        "cache_creation_input_tokens": 200})
    expected = (
        500 * 3.0 + 10 * 2.0 + 300 * 1.0 + 200 * 4.0) / PER_MILLION
    assert cost == expected


def test_compute_cost_over_reported_buckets_clamp_to_the_package():
    from llmkit.pricing import PER_MILLION

    prices = _cache_pricing()
    # 80 + 50 > 100: the write bucket clamps to the remaining package
    # (the input-side total can never bill beyond the package).
    cost = compute_cost(prices, {
        "input_tokens": 100, "output_tokens": 0,
        "cached_input_tokens": 80,
        "cache_creation_input_tokens": 50})
    assert cost == (80 * 1.0 + 20 * 4.0) / PER_MILLION
    # A fully over-reported read bucket leaves nothing to bill.
    cost = compute_cost(prices, {
        "input_tokens": 100, "output_tokens": 0,
        "cached_input_tokens": 120,
        "cache_creation_input_tokens": 30})
    assert cost == (100 * 1.0) / PER_MILLION


def test_billing_phrase_stage_normalizes_both_sides():
    # The message reads lowercased; the phrase must too (the code
    # stage folds both).
    assert is_billing_signal(
        None, "Insufficient Credit — buy more tokens",
        frozenset(), ("INSUFFICIENT CREDIT",)) is True


def test_none_audio_cap_at_boundary_refuses_typed():
    # ClientConfig.validate refuses None at the door; a bypassed
    # construction meets the boundary's own typed refuse.
    c = llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test"))
    c._max_audio_bytes = None
    with pytest.raises(LLMKitConfigurationError, match="max_audio_bytes"):
        c.transcribe(b"x", model="mock/x")


def test_usage_shape_rides_the_canonical_home():
    from llmkit.providers.anthropic.convert_parse import _canonical_usage
    u = _canonical_usage(input_tokens=None, output_tokens=None,
                         cached_input_tokens=None,
                         cache_creation_input_tokens=None,
                         reasoning_tokens=None)
    assert list(u.keys()) == list(CANONICAL_USAGE_KEYS)
    assert list(empty_usage().keys()) == list(CANONICAL_USAGE_KEYS)


def test_untyped_hook_failure_propagates():
    # The narrowed net: a bug-shaped hook error is not a transport
    # failure -- it surfaces as raised, never degrades into a
    # bundled/consumer row.
    from llmkit import model_resolve

    def hook(model_id):
        raise RuntimeError("a bug, not a taxonomy")

    with pytest.raises(RuntimeError, match="a bug, not a taxonomy"):
        model_resolve.resolve("openai", "some/model", fetch_hook=hook)


def test_wire_face_failure_degrades_with_its_stack(caplog):
    # The wire faces degrade, and the degrade keeps the stack: a
    # transport failure stays findable after the row degrades.
    from llmkit import model_resolve

    def hook(model_id):
        raise OSError("transport down")

    with caplog.at_level(logging.WARNING):
        out = model_resolve.resolve("openai", "some/model", fetch_hook=hook)
    rec = next(r for r in reversed(caplog.records)
               if r.name == "llmkit.model_resolve")
    assert rec.exc_info  # truthy: the wire face's traceback rides
    assert out is None


def test_typed_hook_failure_logs_plain(caplog):
    from llmkit import model_resolve
    from llmkit.errors import LLMKitProviderError

    def hook(model_id):
        raise LLMKitProviderError("openai", None, "typed degrade")

    with caplog.at_level(logging.WARNING):
        out = model_resolve.resolve("openai", "some/model",
                                    fetch_hook=hook)
    rec = next(r for r in reversed(caplog.records)
               if r.name == "llmkit.model_resolve")
    assert not rec.exc_info  # falsy = no traceback (an explicit False rides as one)
    assert out is None


def test_overflow_message_cap_and_roundtrip():
    import pickle

    exc = LLMKitStreamTextOverflowError("openai", "y" * 3000,
                                        partial_text="held")
    assert exc.message == E._cap_error_message("y" * 3000)
    assert exc.partial_text == "held"
    clone = pickle.loads(pickle.dumps(exc))
    assert type(clone) is type(exc)
    assert str(clone) == str(exc)


def test_compute_cost_none_rate_inherits():
    # A missing base cached rate inherits (the documented face): the
    # gate's None arm never turns a legal row into a refusal.
    cost = compute_cost(
        ModelPricing(input_per_million=1.0, output_per_million=2.0),
        {"input_tokens": 1_000_000, "output_tokens": 0})
    assert cost == 1.0


def test_compute_cost_refuses_descending_step_tier():
    step = PricingStep(effective_from="2026-06-01", tiers=(
        PricingTier(over_prompt_tokens=100_000,
                    input_per_million=3.0, output_per_million=4.0),
        PricingTier(over_prompt_tokens=50_000,
                    input_per_million=5.0, output_per_million=6.0),
    ))
    prices = ModelPricing(input_per_million=1.0, output_per_million=2.0,
                          rate_steps=(step,))
    with pytest.raises(LLMKitRequestError, match="ascend strictly"):
        compute_cost(prices, {"input_tokens": 200_000, "output_tokens": 1})


def test_billing_vocabulary_read_failure_degrades_to_not_billing(
        monkeypatch):
    import llmkit.model_info as mi
    from llmkit import provider_billing as pb

    def _boom(_key):
        raise RuntimeError("broken vocabulary read")

    monkeypatch.setattr(mi, "billing_vocabulary", _boom)
    src = type("Src", (), {"provider_key": "openai"})()
    assert pb._classify_billing_error(
        src, None, message="insufficient credit") is False


def test_audio_cap_bool_and_non_int_arms_refuse():
    c = llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test"))
    for bad in (True, "big"):
        c._max_audio_bytes = bad
        with pytest.raises(LLMKitConfigurationError, match="max_audio_bytes"):
            c.transcribe(b"x", model="mock/x")


def test_usage_shape_rides_the_legacy_literal_order():
    from llmkit.providers.gemini.parse import _usage_from_metadata

    legacy = ["input_tokens", "output_tokens", "cached_input_tokens",
              "cache_creation_input_tokens", "reasoning_tokens"]
    u = _usage_from_metadata({"usageMetadata": {
        "promptTokenCount": 1, "candidatesTokenCount": 2}}, "gemini")
    assert list(u.keys()) == legacy
    assert empty_usage() is not empty_usage()


def test_repair_probe_refuses_valid_non_object():
    from llmkit.json_repair import repair_json

    assert repair_json("[1, 2, 3]") is None
    assert repair_json('"just a string"') is None
    assert repair_json("{}trailing junk") == ({}, [])


def test_overflow_passes_through_unwrapped():
    from llmkit.stream_session import _StreamSession

    s = _StreamSession("openai", "mock/x", max_stream_text=10)
    err = LLMKitStreamTextOverflowError("openai", "over cap",
                                        partial_text="held")
    assert s.wrap_error(err) is err
    assert err.partial_text == "held"
