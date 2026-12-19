"""density_scale: the caller-supplied per-model scale override (spec 108).

The ruling: the caller may optionally specify the
density scale so a consumer can realize an automatically adjusting
token estimation (feeding its own observed actual/estimated ratios
back into the scale) WITHOUT implementing the estimator internally.
Precedence: the argument > the bundled JSON row > 1.0; the override
lifts confidence to the "model" tier.
"""

from __future__ import annotations

import pytest

from llmkit.density import TokenEstimate, estimate_tokens

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError

# Long enough to exercise the density regression (>=40 chars remainder).
_TEXT = (
    "The harness intercepts the response, validates the tool call "
    "against the manifest schema, executes the mapped host function "
    "with the caller's authority, and feeds the result back until the "
    "final answer validates. Every step is recorded in the audit trail."
)


def test_caller_scale_overrides_bundled_row():
    """A model with a bundled row: the argument wins, multiplying the
    density portion exactly (the mechanical portion is scale-invariant)."""
    # The row's own scale rides in base; the honest comparison base is
    # the scale-1.0 estimate (model=None -> universal row, scale 1.0).
    raw = estimate_tokens(_TEXT, model=None)
    s15 = estimate_tokens(
        _TEXT, model="anthropic/claude-opus-5", density_scale=1.5,
    )
    assert s15.confidence == "model"
    mech = _mech_of(_TEXT)
    raw_rem = raw.tokens - mech
    s15_rem = s15.tokens - mech
    if raw_rem > 0:
        assert abs(s15_rem - raw_rem * 1.5) <= 1.0, (
            "density_scale=1.5 must multiply the density portion by "
            "exactly 1.5 over the scale-1.0 baseline"
        )
    # And the bundled row must NOT also apply (override, not compose).
    base = estimate_tokens(_TEXT, model="anthropic/claude-opus-5")
    base_rem = base.tokens - mech
    row_scale = base_rem / raw_rem if raw_rem else 1.0
    if abs(row_scale - 1.5) > 0.05:  # row differs from 1.5 -> observable
        assert abs(s15_rem - base_rem) > 1.0, (
            "the caller scale replaced the row, not composed with it"
        )


def _mech_of(text: str) -> int:
    """The scale-invariant mechanical portion of an estimate."""
    from llmkit.density import _load_families, _mechanical_pass

    params = _load_families()["mechanical"]
    mech, _ = _mechanical_pass(text, params)
    return mech


def test_caller_scale_lifts_unknown_model_to_model_tier():
    """An unknown model (universal tier, scale 1.0): the caller's
    scale applies AND the estimate honestly reports the 'model'
    tier -- the caller knows more than the bundled data."""
    uni = estimate_tokens(_TEXT, model="not-a-known-model")
    assert uni.confidence == "universal"
    est = estimate_tokens(
        _TEXT, model="not-a-known-model", density_scale=2.0,
    )
    assert est.confidence == "model"
    assert est.tokens > uni.tokens
    # And the universal-tier bound widening must NOT apply (the
    # caller's scale is a calibration claim, not an unknown).
    assert est.low <= est.tokens <= est.high


def test_identity_scale_equals_no_override():
    """density_scale=1.0 on an unknown model == no scale (1.0)."""
    a = estimate_tokens(_TEXT, model="not-a-known-model")
    b = estimate_tokens(_TEXT, model="not-a-known-model", density_scale=1.0)
    assert a.tokens == b.tokens
    # ...but the tier lifts (the caller explicitly calibrated).
    assert b.confidence == "model"


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan")])
def test_invalid_scale_fails_loud(bad):
    """Zero, negative, and non-finite scales are caller bugs; fail
    loud at the door (the no-silent-coercions doctrine)."""
    with pytest.raises(LLMKitRequestError):
        estimate_tokens(_TEXT, density_scale=bad)


def test_non_numeric_scale_fails_loud():
    """A string scale (the config-file dialect) is a typed caller-input
    refusal (LLMKitRequestError) -- the same option-type doctrine at the
    estimator's door."""
    with pytest.raises(LLMKitRequestError):
        estimate_tokens(_TEXT, density_scale="2.0")


def test_bool_scale_rejected():
    """bool is an int subclass -- 'scale=true' is a config-file
    dialect, not a number: typed caller-input refusal."""
    with pytest.raises(LLMKitRequestError):
        estimate_tokens(_TEXT, density_scale=True)


def test_scale_applies_to_short_rule():
    """Tiny texts (<40 chars) ride the short rule, which is also
    scaled by the row -- the override must reach it too."""
    a = estimate_tokens("hello world", density_scale=None)
    b = estimate_tokens("hello world", density_scale=2.0)
    assert b.tokens >= a.tokens


def test_bounds_scale_with_the_estimate():
    """low/high track the scaled density portion (they multiply the
    density remainder, which the scale multiplies)."""
    est = estimate_tokens(_TEXT, model="not-a-known-model", density_scale=2.0)
    mech = _mech_of(_TEXT)
    assert est.low > mech  # the bounds carry the scaled remainder


def test_calibrated_consumer_pattern():
    """The motivating use: a consumer with observed actuals computes
    a ratio and feeds it forward -- the flywheel in three lines,
    no estimator internals."""
    observed_actual = 1000
    est = estimate_tokens(_TEXT, model="my-private-model")
    implied = est.tokens
    corrected = estimate_tokens(
        _TEXT, model="my-private-model",
        density_scale=observed_actual / implied,
    )
    assert corrected.confidence == "model"
    # The corrected estimate tracks the observed count far better
    # than the blind universal guess.
    assert abs(corrected.tokens - observed_actual) < abs(implied - observed_actual)


def test_empty_text_short_circuit_unaffected():
    # Empty text reports the RESOLVED
    # provenance tier -- a caller scale or a model row reads "model"
    # (spec 108's contract); bare universal input stays "universal".
    assert estimate_tokens("", model="openai/gpt-5") == TokenEstimate(0, 0, 0, "model")
    assert estimate_tokens("", density_scale=2.0) == TokenEstimate(0, 0, 0, "model")
    assert estimate_tokens("") == TokenEstimate(0, 0, 0, "universal")


def test_failed_calibration_is_never_cached(monkeypatch):
    # The publish law: calibration validation runs BEFORE the global
    # assignment -- a failed load leaves the family cache unset, so
    # the next call retries instead of serving invalid data forever.
    import io
    import json as _json

    from llmkit import density as _density

    class _BrokenRef:
        def joinpath(self, *parts):
            return self

        def open(self, *a, **k):
            return io.StringIO(
                _json.dumps({"universal": {"coef": ["x"]}})
            )

    monkeypatch.setattr(
        _density.resources, "files", lambda *a, **k: _BrokenRef()
    )
    _density._FAMILIES = None
    try:
        with pytest.raises(
            LLMKitConfigurationError, match="failed validation"
        ):
            _density._load_families()
        assert _density._FAMILIES is None
    finally:
        _density._FAMILIES = None
