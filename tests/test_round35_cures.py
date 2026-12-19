"""Pins for the cures wave: Message content arity, the run_sync
lease-runner ordering, the speak-knob numeric law, the pricing
tier/step data gate, and the onnx cache docstring truths."""

from __future__ import annotations

import inspect

import pytest

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.messages import Message, Role


# -- Message.content is an arity-required field (messages.py) ----------------


def test_message_content_argument_is_required():
    with pytest.raises(TypeError):
        Message(Role.USER)


def test_message_construction_with_content_unchanged():
    m = Message("user", "hi")
    assert m.role == Role.USER
    assert m.content == "hi"
    assert Message(Role.ASSISTANT, []).content == []


# -- run_sync acquires its Runner inside the sync lease (transport.py) -------


class _P:
    import logging

    _log = logging.getLogger("llmkit.test")
    provider_key = "t"
    timeout = 5.0


def _t():
    from llmkit.transport import ProviderTransport

    return ProviderTransport(_P())  # type: ignore[arg-type]


async def _one():
    return 1


def test_run_sync_runner_acquired_inside_lease():
    t = _t()
    assert t.run_sync(_one()) == 1
    # The ordering pin: runner acquisition sits inside the lease
    # block, so a concurrent close() drains the lease before it
    # closes any runner -- the runner cannot be closed mid-run().
    src = inspect.getsource(type(t).run_sync)
    assert src.index('with self.lease("sync")') < src.index("self._thread_runner()")


# -- speak float knobs accept ints-not-bools (client_engine.py) --------------


def test_speak_knobs_accept_int_not_bool():
    from llmkit.client_engine import _SpeakOp, _speak_options

    assert _speak_options(_SpeakOp(model=None, text="x", speed=1)) == {"speed": 1}
    assert _speak_options(_SpeakOp(model=None, text="x", volume=2)) == {"volume": 2}
    with pytest.raises(LLMKitRequestError, match="must be a float"):
        _speak_options(_SpeakOp(model=None, text="x", speed=True))


def test_speak_float_knobs_ride_unchanged():
    from llmkit.client_engine import _SpeakOp, _speak_options

    assert _speak_options(_SpeakOp(model=None, text="x", speed=1.5)) == {"speed": 1.5}


# -- pricing tier/step rows pass the data gate (pricing.py) ------------------


def test_pricing_gate_refuses_bad_nested_data():
    from llmkit.model_info_parse import ModelPricing, PricingStep, PricingTier
    from llmkit.pricing import coerce_pricing

    with pytest.raises(LLMKitConfigurationError, match="tier 100000"):
        coerce_pricing("m", ModelPricing(
            input_per_million=1.0, output_per_million=2.0,
            tiers=(PricingTier(over_prompt_tokens=100_000,
                               input_per_million=float("inf"),
                               output_per_million=2.5),),
        ))
    with pytest.raises(LLMKitConfigurationError, match="effective_from"):
        coerce_pricing("m", ModelPricing(
            input_per_million=1.0, output_per_million=2.0,
            rate_steps=(PricingStep(effective_from="not-a-date"),),
        ))
    with pytest.raises(LLMKitConfigurationError, match="over_prompt_tokens"):
        coerce_pricing("m", ModelPricing(
            input_per_million=1.0, output_per_million=2.0,
            tiers=(PricingTier(over_prompt_tokens=-5,
                               input_per_million=1.5,
                               output_per_million=2.5),),
        ))
    # A hand-mutated tier can carry a None base rate post-construction:
    # the absolute-rate arm covers the mutated shape (dataclass arity
    # already refuses it at construction time).
    mutated = PricingTier(over_prompt_tokens=10_000,
                          input_per_million=1.5, output_per_million=2.5)
    mutated.input_per_million = None
    with pytest.raises(LLMKitConfigurationError, match="absolute"):
        coerce_pricing("m", ModelPricing(
            input_per_million=1.0, output_per_million=2.0,
            tiers=(mutated,),
        ))


def test_pricing_gate_passes_valid_nested_rows():
    from llmkit.model_info_parse import ModelPricing, PricingStep, PricingTier
    from llmkit.pricing import coerce_pricing

    ok = ModelPricing(
        input_per_million=1.0, output_per_million=2.0,
        cached_input_per_million=0.5,
        tiers=(PricingTier(over_prompt_tokens=100_000,
                           input_per_million=4.0, output_per_million=8.0),),
        rate_steps=(PricingStep(
            effective_from="2026-12-01",
            input_per_million=2.0, output_per_million=4.0,
            tiers=(PricingTier(over_prompt_tokens=200_000,
                               input_per_million=6.0, output_per_million=12.0),),
        ),),
    )
    assert coerce_pricing("m", ok) is ok


# -- the onnx cache docstrings carry the shared-state truth -------------------


def test_onnx_cache_docstrings_match_shared_state_law():
    from llmkit.providers.onnx import embed_io, whisper_mel

    assert "close wiring" not in embed_io.clear_caches.__doc__
    assert "never clears" in embed_io.clear_caches.__doc__
    assert "lazily" in embed_io.clear_caches.__doc__
    assert "close wiring" not in whisper_mel.clear_caches.__doc__
    assert "never clears" in whisper_mel.clear_caches.__doc__
    assert "lazily" in whisper_mel.clear_caches.__doc__
