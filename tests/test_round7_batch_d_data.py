"""Batch D red pins: bundled data must match live API behavior.
GPT-6 rows reject max_tokens (HTTP 400
"Use max_completion_tokens instead") -> they are reasoning-class and
must route through the max_completion_tokens path."""
import pytest

from llmkit.providers.openai.convert import _is_reasoning_model


@pytest.mark.parametrize("model", [
    "gpt-6-sol", "gpt-6-luna", "gpt-6-astra", "gpt-6.1-sol",
    "gpt-5.6-sol",
])
def test_gpt6_and_gpt56_route_as_reasoning_models(model):
    assert _is_reasoning_model(model) is True


@pytest.mark.parametrize("model", ["gpt-60", "gpt-4o"])
def test_boundary_still_holds(model):
    assert _is_reasoning_model(model) is False
