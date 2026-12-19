"""bundled_scale key-miss on variant-tagged models (current_state).

token_families.json carries 'qwen3.8-27b': 1.133, but a variant-tagged id
('qwen3.8:27b', 'qwen3.8:27b-mtp-bf16') was split on ':' and looked up as
'qwen3.8', which misses -> 1.0. A dated id ('claude-haiku-4-5-20251001')
missed too, because bundled_scale was exact-only while estimate_tokens
also prefix-matched. The flywheel multiplies a learned ratio onto
bundled_scale, so it must be the SAME row estimate_tokens uses.
"""
import pytest

from llmkit.density import bundled_scale, estimate_tokens

_TEXT = "The quick brown fox jumps over the lazy dog. " * 12


@pytest.mark.parametrize("model,expected", [
    ("qwen3.8-27b", 1.133),
    ("ollama/qwen3.8:27b", 1.133),
    ("ollama/qwen3.8:27b-mtp-bf16", 1.133),
    ("anthropic/claude-haiku-4-5-20251001", 1.174),
    ("anthropic/claude-haiku-4-5", 1.174),
    # Recalibrated (bundle_calibrate, overhead subtracted; seeds 20261016,1,2,3 gave
    # 0.996/1.022/1.005/1.008, median 1.0065)
    ("openai/gpt-5", 1.006),
])
def test_bundled_scale_resolves_variant_and_dated_ids(model, expected):
    assert bundled_scale(model) == expected


@pytest.mark.parametrize("model", [None, "", "unknown/never-heard-of-it"])
def test_bundled_scale_unknown_is_universal_one(model):
    assert bundled_scale(model) == 1.0


def test_variant_tag_gets_model_tier_confidence():
    assert estimate_tokens(_TEXT, "ollama/qwen3.8:27b").confidence == "model"


def test_variant_tag_and_hyphen_form_estimate_identically():
    a = estimate_tokens(_TEXT, "ollama/qwen3.8:27b")
    b = estimate_tokens(_TEXT, "ollama/qwen3.8-27b")
    assert (a.tokens, a.low, a.high) == (b.tokens, b.low, b.high)
