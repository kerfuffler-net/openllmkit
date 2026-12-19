"""Bench's recorded estimate must be the RAW estimate, never the learned one.

implied_density_scale = actual / estimate is a calibration measurement. If the estimate already
carries the learned scale, the measurement chases itself toward 1.0.
"""
from __future__ import annotations

import pytest

from llmkit import ClientConfig, LLMClient, estimate_tokens
from llmkit.density import reset_learning, seed_scale
from llmkit.cli_bench import _one_call
from llmkit.providers.mock import MockLLMProvider

PROMPT = "hello world " * 40
MODEL = "anthropic/claude-haiku-4-5"


@pytest.fixture(autouse=True)
def _clean_learner():
    reset_learning()
    yield
    reset_learning()


def _client() -> LLMClient:
    client = LLMClient(config=ClientConfig(default_provider="mock", default_model="mock/helmsman"))
    client.swap_provider("anthropic", MockLLMProvider())
    return client


def test_bench_estimate_ignores_the_learned_scale():
    raw = estimate_tokens(PROMPT, model=MODEL).tokens
    seed_scale(MODEL, 1.5, 50)
    assert estimate_tokens(PROMPT, model=MODEL).tokens != raw  # the seed is live
    rec = _one_call(_client(), MODEL, PROMPT, stream=False, seed=None)
    assert rec.estimated_prompt_tokens == raw


def test_bench_header_estimate_ignores_the_learned_scale():
    from llmkit.cli_bench import _raw_estimate

    raw = estimate_tokens(PROMPT, model=MODEL).tokens
    seed_scale(MODEL, 1.5, 50)
    assert _raw_estimate(PROMPT, MODEL).tokens == raw
