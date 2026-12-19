"""The reasoning profile chain types its data-contract failures.

A row naming a profile the provider's reasoning block does not carry
is a bad-data configuration error (LLMKitConfigurationError), and the
template substitution recurses into lists like it recurses dicts.
"""

from __future__ import annotations

import pytest

import llmkit.model_resolve as mr
from llmkit.errors import LLMKitConfigurationError
from llmkit.reasoning import resolve_reasoning
from llmkit.model_info import ModelInfo


def test_dangling_profile_raises_typed(monkeypatch):
    """A profile name that exists in the row but not in the block
    raises the typed configuration error, not a bare KeyError."""
    import llmkit.model_resolve as mr
    from llmkit.reasoning import resolve_reasoning

    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"real": {"native": {}}}, "default_profile": None},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="dangling")
    with pytest.raises(LLMKitConfigurationError, match="dangling"):
        resolve_reasoning("openai", "the-model", "max", info)


def test_substitute_recurses_lists():
    """A JSON-native template may carry the placeholder inside a list."""
    from llmkit.reasoning import _substitute

    out = _substitute({"a": ["$budget", {"b": "$budget"}]}, "budget", 512)
    assert out == {"a": [512, {"b": 512}]}


def test_missing_profiles_container_raises_typed(monkeypatch):
    """A reasoning block with no profiles mapping types its face."""
    import llmkit.model_resolve as mr

    monkeypatch.setattr(mr, "reasoning_block", lambda p: {"default_profile": None})
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="gone")
    with pytest.raises(LLMKitConfigurationError, match="gone"):
        resolve_reasoning("openai", "the-model", "max", info)


def test_unlisted_level_raises_request_error(monkeypatch):
    """A level the profile does not list is the caller's input face."""
    from llmkit.errors import LLMKitRequestError

    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"off": {"native": {}, "exact": True}}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitRequestError, match="not offered"):
        resolve_reasoning("openai", "the-model", "max", info)


def test_malformed_level_entry_raises_typed(monkeypatch):
    """A level entry without native/exact types its data face."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"max": {}}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError):
        resolve_reasoning("openai", "the-model", "max", info)


def test_missing_effort_template_raises_typed(monkeypatch):
    """The effort form refuses when the block carries no template."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"levels": ["low"], "effort": {"native": {}}}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError, match="effort_template"):
        resolve_reasoning("openai", "the-model", {"effort": "low"}, info)


def test_missing_budget_template_raises_typed(monkeypatch):
    """The budget form refuses when the block carries no template."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"budget": True}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError, match="budget_template"):
        resolve_reasoning("openai", "the-model", {"budget_tokens": 100}, info)


def test_profile_value_not_mapping_raises_typed(monkeypatch):
    """A profile whose value is not a mapping types its face."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"oops": "not-a-mapping"}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="oops")
    with pytest.raises(LLMKitConfigurationError, match="not a mapping"):
        resolve_reasoning("openai", "the-model", "max", info)


def test_level_entry_not_mapping_raises_typed(monkeypatch):
    """A level entry that is not a mapping types its face."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"max": 5}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError):
        resolve_reasoning("openai", "the-model", "max", info)


def test_string_levels_raises_typed(monkeypatch):
    """A malformed string-shaped 'levels' row refuses typed -- the same
    substring match must not pass as a silent misroute."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"levels": "low", "effort": {}}}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError, match="levels"):
        resolve_reasoning("openai", "the-model", {"effort": "low"}, info)


def test_non_numeric_budget_min_raises_typed(monkeypatch):
    """A non-numeric budget_min types its face."""
    monkeypatch.setattr(
        mr, "reasoning_block",
        lambda p: {"profiles": {"p": {"budget": True}},
                   "budget_min": "100", "budget_template": {}},
    )
    info = ModelInfo(id="the-model", provider="openai", reasoning_profile="p")
    with pytest.raises(LLMKitConfigurationError, match="budget_min"):
        resolve_reasoning("openai", "the-model", {"budget_tokens": 100}, info)
