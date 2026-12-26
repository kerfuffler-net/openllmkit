"""The deprecated-sampling prefix set was seeded as EXACT cache keys, so a
dated or variant id (claude-opus-5-5, claude-opus-4-7-20260101) reported supports_sampling=True and the first call
got an avoidable HTTP 400. A prefix matches by the shared boundary-safe rule; an observed rejection still wins."""
from __future__ import annotations

import pytest

from llmkit.providers.anthropic.provider import AnthropicProvider


@pytest.fixture
def prov(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x" * 20)
    p = AnthropicProvider()
    yield p
    p.close()


@pytest.mark.parametrize("model", [
    "claude-opus-5", "claude-opus-5-5", "claude-opus-5-20261001", "claude-opus-4-7-20260101",
    "claude-sonnet-5", "claude-fable-5-1",
])
def test_prefix_matched_models_reject_sampling(prov, model):
    assert prov._supports_sampling(model) is False


@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-6", "claude-opus-50"])
def test_other_models_keep_sampling(prov, model):
    assert prov._supports_sampling(model) is True


def test_an_observed_rejection_still_applies(prov):
    assert prov._supports_sampling("claude-haiku-4-5") is True
    prov._record_sampling_rejection("claude-haiku-4-5")
    assert prov._supports_sampling("claude-haiku-4-5") is False
