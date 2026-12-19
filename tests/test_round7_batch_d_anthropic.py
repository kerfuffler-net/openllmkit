"""Batch D2 red pins: the Anthropic sampling_deprecated seed must
cover every model that rejects `temperature`.
claude-opus-5, claude-fable-5-1, claude-fable-5, claude-sonnet-5 and
claude-opus-4-8 return HTTP 400 '`temperature` is deprecated for this
model'; claude-opus-4-6 accepts it (HTTP 200). The seed is an EXACT-id
cache (_model_caps), so an id missing from the data costs a 400 on first use."""
import pytest

from llmkit.providers.anthropic.provider import AnthropicProvider


def _p():
    return AnthropicProvider(api_key="k", base_url="https://x")


@pytest.mark.parametrize("model", [
    "claude-opus-5", "claude-fable-5-1", "claude-fable-5",
    "claude-sonnet-5", "claude-opus-4-8",
])
def test_models_that_reject_sampling_are_seeded(model):
    assert _p()._supports_sampling(model) is False


def test_model_that_accepts_sampling_stays_true():
    assert _p()._supports_sampling("claude-opus-4-6") is True
