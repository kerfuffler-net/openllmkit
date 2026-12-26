"""The learner is process-wide state; no test may see another test's pairs.

The two tests run in file order. The first feeds the learner through a real complete() on a model
that has a density row; the second must see a clean learner (conftest resets it around every test).
"""
from __future__ import annotations

from llmkit import ClientConfig, LLMClient, Message
from llmkit.density import learned_scale
from llmkit.providers.mock import MockLLMProvider

MODEL = "anthropic/claude-haiku-4-5"
PROMPT = "hello world " * 40


def test_a_complete_call_feeds_the_learner():
    client = LLMClient(config=ClientConfig(default_provider="mock", default_model="mock/helmsman"))
    client.swap_provider("anthropic", MockLLMProvider())
    for _ in range(3):
        client.complete([Message("user", PROMPT)], model=MODEL)
    assert learned_scale(MODEL) is not None


def test_b_the_next_test_starts_with_a_clean_learner():
    # n==0 with a bundled row returns the row's prior (the blend's
    # degenerate point), so the clean-learner face reads the row scale
    import llmkit.density as _density

    info = _density._row_match(_density._load_families()["models"], "claude-haiku-4-5")
    assert learned_scale(MODEL) == info[1]
