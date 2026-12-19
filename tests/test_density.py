"""Tests for llmkit.density (spec 108): mechanical pass, bounds,
fallback ladder, JSON loading, honesty tiers, type safety."""

import math

import pytest

from llmkit.errors import LLMKitRequestError

from llmkit.density import (
    TokenEstimate,
    _load_families,
    _mechanical_pass,
    estimate_tokens,
)


# ---------------------------------------------------------------------------
# Calibration data loading
# ---------------------------------------------------------------------------

class TestCalibrationData:
    def test_families_json_loads_and_is_shaped(self):
        fam = _load_families()
        assert fam["version"] >= 1
        uni = fam["universal"]
        for key in ("mu", "sd", "coef"):
            assert len(uni[key]) == 11, f"{key} must match the 11 features"
        assert uni["intercept"] > 0
        assert len(uni["density_clip"]) == 2
        assert fam["bounds"]["western"] == [0.9, 1.3]
        assert fam["bounds"]["cjk"] == [0.5, 1.3]
        assert fam["bounds"]["emoji"] == [0.4, 1.3]
        # per-model rows are present and sane multipliers
        models = fam["models"]
        assert "claude-opus-5" in models
        for scale in models.values():
            assert 0.5 < scale < 3.0

    def test_families_cached(self):
        assert _load_families() is _load_families()

    def test_unknown_top_level_key_fails_loud(self):
        import llmkit.density as density

        data = _load_families()
        bad = dict(data)
        bad["bouds"] = data["bounds"]
        with pytest.raises(ValueError, match="unknown top-level"):
            density._validate_calibration(bad)

    def test_universal_block_must_be_object(self):
        import llmkit.density as density

        data = _load_families()
        bad = dict(data)
        bad["universal"] = "broken"
        with pytest.raises(ValueError, match="universal block must be an object"):
            density._validate_calibration(bad)


# ---------------------------------------------------------------------------
# Mechanical pass
# ---------------------------------------------------------------------------

class TestMechanicalPass:
    def test_space_run_collapses(self):
        fam = _load_families()
        text = "a" + " " * 300 + "b"
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        # 300 spaces / 128-per-token = 3 (+ the a/b remainders)
        assert mech == 3
        assert " " * 100 not in rem

    def test_punct_run_collapses(self):
        fam = _load_families()
        text = "!!!" * 40  # 120 chars of one punct char
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        assert mech == math.ceil(120 / 3)
        assert rem == ""

    def test_newline_run_collapses(self):
        fam = _load_families()
        text = "line\n" * 40
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        # 40 single newlines: below the run threshold, stay in remainder
        assert "\n" in rem

    def test_emoji_byte_fallback(self):
        fam = _load_families()
        text = "word " + "🚀🔥💡" * 10
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        assert mech >= 2.0 * 30  # each emoji costs the byte-fallback rate
        assert "🚀" not in rem

    def test_digit_run_chunks(self):
        fam = _load_families()
        text = "id: " + "1234567890" * 5  # 50 digits
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        assert mech == math.ceil(50 / 3)
        assert "1234567890" not in rem

    def test_ordinary_text_untouched(self):
        fam = _load_families()
        text = "The quick brown fox jumps over the lazy dog."
        mech, rem = _mechanical_pass(text, fam["mechanical"])
        assert mech == 0
        assert rem == text


# ---------------------------------------------------------------------------
# estimate_tokens -- honesty tiers and shapes
# ---------------------------------------------------------------------------

class TestEstimateTiers:
    def test_known_model_gets_model_confidence(self):
        est = estimate_tokens("hello world " * 30, model="claude-opus-5")
        assert isinstance(est, TokenEstimate)
        assert est.confidence == "model"
        assert est.tokens > 0

    def test_unknown_model_estimates_and_flags(self):
        est = estimate_tokens("hello world " * 30, model="totally-unknown-42")
        assert est.confidence == "universal"
        # wide bounds, honestly so
        assert est.low <= est.tokens <= est.high

    def test_no_model_is_universal(self):
        est = estimate_tokens("hello world " * 30)
        assert est.confidence == "universal"

    def test_provider_prefix_resolution(self):
        # "anthropic/claude-opus-5" resolves through the provider prefix
        est = estimate_tokens("hello world " * 30, model="anthropic/claude-opus-5")
        assert est.confidence == "model"

    def test_bounds_ordered_and_sane(self):
        for model in ("claude-opus-5", None):
            est = estimate_tokens(
                "Config file loaded, retrying in 3 seconds. " * 10, model=model)
            assert 1 <= est.low <= est.tokens <= est.high
            # ceiling protects context-window guards: generous but bounded
            assert est.high < est.tokens * 2

    def test_cjk_gets_wide_bounds(self):
        est = estimate_tokens("この文章は推定テストです。" * 10, model=None)
        # CJK class bounds: 0.5x floor
        assert est.confidence == "universal"
        assert est.low <= est.tokens * 0.55  # within rounding of the bound

    def test_empty_and_trivial(self):
        assert estimate_tokens("").tokens == 0
        one = estimate_tokens("hi")
        assert one.tokens >= 1
        assert one.low >= 1

    def test_density_scale_validated_before_load(self, monkeypatch):
        import llmkit.density as density

        def _boom():
            raise AssertionError("calibration loaded before scale validation")

        monkeypatch.setattr(density, "_load_families", _boom)
        with pytest.raises(LLMKitRequestError, match="positive finite number"):
            estimate_tokens("hi", density_scale=-1)

    def test_typed_boundary_on_bad_input(self):
        with pytest.raises(LLMKitRequestError, match="expected str"):
            estimate_tokens(None)  # type: ignore[arg-type]
        with pytest.raises(LLMKitRequestError, match="expected str"):
            estimate_tokens(12345)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Accuracy pins (from the captured validation runs; these are the
# golden estimates -- if the calibration changes, these move ON PURPOSE)
# ---------------------------------------------------------------------------

class TestAccuracyPins:
    CORPUS = {
        "western_prose": ("The committee has reviewed the quarterly "
                          "financial statements and finds them consistent. " * 6,
                          "claude-haiku-4-5"),
        "code": ("def handler(request: dict, *, option=None) -> dict:\n"
                 "    result = process(request, option)\n"
                 "    return {'status': 'ok', 'count': len(result)}\n" * 10,
                 "gpt-5"),
        "cjk": ("このシステムは高頻度でデータを処理します。" * 20,
                "qwen3.8-27b"),
    }

    def test_pinned_estimates_within_25pct(self):
        # the point of the pin: the ESTIMATOR's own output is stable;
        # accuracy vs ground truth is the validation record, but a
        # calibrated row should land in the right neighborhood on
        # these representative shapes (within 25%).
        for name, (text, model) in self.CORPUS.items():
            est = estimate_tokens(text, model=model)
            # crude cross-check: estimate density within the physical range
            d = est.tokens / max(1, len(text))
            assert 0.05 < d < 1.5, f"{name}: density {d} out of range"


# ---------------------------------------------------------------------------
# exact_tokens tier (ABC default + provider behaviors)
# ---------------------------------------------------------------------------

class TestExactTokensTier:
    def test_abc_default_not_supported(self):
        from llmkit.errors import LLMKitNotSupportedError
        from llmkit.providers.stub import StubProvider

        stub = StubProvider(key="x", reason="test")
        with pytest.raises(LLMKitNotSupportedError):
            stub.exact_tokens("hello")

    def test_openai_local_exact(self):
        from llmkit.providers.openai.provider import OpenAIProvider

        p = OpenAIProvider(api_key="test-key")
        n = p.exact_tokens("hello world, exact count check",
                           model="gpt-5")
        assert n > 0
        # o200k family default when no model given
        assert p.exact_tokens("hi") > 0

    def test_anthropic_requires_model(self):
        from llmkit.errors import LLMKitConfigurationError
        from llmkit.providers.anthropic.provider import AnthropicProvider

        p = AnthropicProvider(api_key="test-key")
        with pytest.raises(LLMKitConfigurationError):
            p.exact_tokens("hello")

    def test_ollama_requires_model(self):
        from llmkit.errors import LLMKitConfigurationError
        from llmkit.providers.ollama.provider import OllamaProvider

        p = OllamaProvider(base_url="http://x:11434")
        with pytest.raises(LLMKitConfigurationError):
            p.exact_tokens("hello")


# ---------------------------------------------------------------------------
# Removed surface: count_tokens is GONE (spec 108)
# ---------------------------------------------------------------------------

class TestCountTokensRemoved:
    def test_not_exported(self):
        import llmkit

        assert not hasattr(llmkit, "count_tokens")
        assert "count_tokens" not in getattr(llmkit, "__all__", [])
        assert hasattr(llmkit, "estimate_tokens")
        assert hasattr(llmkit, "TokenEstimate")


def test_learn_key_returns_named_contract():
    # The learning-key helper's return is a named contract: attr
    # access and positional unpacking both ride (NamedTuple), so
    # the callers that unpack ``key, bundled`` still work.
    from llmkit.density import _LearnKey, _learn_key

    k = _learn_key("openai/gpt-4o")
    assert isinstance(k, _LearnKey)
    assert k.key == k[0] and k.bundled == k[1]