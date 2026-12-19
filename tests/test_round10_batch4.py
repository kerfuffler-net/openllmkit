"""Batch 4 (mutation hygiene) -- pins.

Verified against the tree before pinning: 6 real (M2, M21, M20, H6, M65,
M69), 1 guard-only (M1: the tracked-zero fix is already in place), 4
dismissed (M3: the injector already copies, never mutates; L1: the cap
measurement is byte-accurate because the serialization is ensure_ascii;
L5: one home exists via CANONICAL_USAGE_KEYS/empty_usage; L6: the stub
class slot is documented single-home design). Each real pin was red
before its fix.
"""

from __future__ import annotations

import pytest

import llmkit.density as density
from llmkit.errors import LLMKitConfigurationError
from llmkit.messages import Message, Role
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.providers.mock.transport import _mock_build_payload
from llmkit.schema_utils import (
    ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE,
    inject_additional_properties_false,
)
from llmkit.types import TokenUsage


# --- M2: TokenUsage.by_model is a frozen view -----------------------------


def test_by_model_is_a_frozen_view():
    tu = TokenUsage().accumulated("m", {"input_tokens": 1, "output_tokens": 1}, 0.01)
    with pytest.raises(TypeError):
        tu.by_model["x"] = (1, 1, None)
    assert tu.by_model["m"] == (1, 1, 0.01)


# --- M1 guard: accumulated preserves tracked zero (already fixed) --------


def test_accumulated_preserves_tracked_zero():
    tu = TokenUsage().accumulated("m", {"input_tokens": 1, "output_tokens": 1}, 0.0)
    assert tu.by_model["m"] == (1, 1, 0.0)
    assert tu.cost_usd == 0.0


# --- M21: the injector handles type-array object forms --------------------


def test_injector_handles_type_arrays():
    # Top level: a type-array object form with NO properties key.
    out = inject_additional_properties_false({"type": ["object", "null"]})
    assert out["additionalProperties"] is False
    # Nested: the same form inside a properties map.
    schema = {"type": "object", "properties": {"a": {"type": ["object", "null"]}}}
    out = inject_additional_properties_false(schema)
    assert out["properties"]["a"]["additionalProperties"] is False
    assert "additionalProperties" not in schema  # caller schema never mutated


# --- M20: the profile's banned mapping is frozen --------------------------


def test_profile_banned_is_frozen():
    with pytest.raises(TypeError):
        ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE.banned["maximum"] = "x"


# --- H6: calibration version, features identity and arity validated ------


def test_calibration_version_features_arity_validated(monkeypatch):
    feats = list(density._CALIBRATION_FEATURES)
    n = len(feats)

    monkeypatch.setattr(density, "_FAMILIES", None)
    monkeypatch.setattr(
        density.json, "load",
        lambda f: {"version": 2, "features": feats, "universal": {"coef": [0.0] * n}},
    )
    with pytest.raises(LLMKitConfigurationError, match="version"):
        density._load_families()

    monkeypatch.setattr(density, "_FAMILIES", None)
    monkeypatch.setattr(
        density.json, "load",
        lambda f: {"version": 1, "features": feats, "universal": {"coef": [1.0]}},
    )
    with pytest.raises(LLMKitConfigurationError, match="arity"):
        density._load_families()

    monkeypatch.setattr(density, "_FAMILIES", None)
    monkeypatch.setattr(
        density.json, "load",
        lambda f: {
            "version": 1,
            "features": feats[:-1],
            "universal": {"coef": [0.0] * (n - 1)},
        },
    )
    with pytest.raises(LLMKitConfigurationError, match="features"):
        density._load_families()


# --- M65: the mock's embed path resolves callables ------------------------


def test_mock_embed_resolves_callable():
    def canned(model, texts):
        return [[0.25, 0.25] for _ in texts]

    prov = MockLLMProvider(responses={"embed": canned})
    vectors = prov.embed("mock/helmsman", ["a", "b"])
    assert vectors == [[0.25, 0.25], [0.25, 0.25]]


def test_mock_embed_callable_none_falls_back():
    def canned(model, texts):
        return None

    prov = MockLLMProvider(responses={"embed": canned})
    vectors = prov.embed("mock/helmsman", ["hello world"])
    # The default deterministic embedding: one vector, embed_dim wide.
    assert len(vectors) == 1 and len(vectors[0]) == 384


# --- M69: the mock payload echoes the completion controls -----------------


def test_mock_payload_echoes_controls():
    msgs = [Message(role=Role.USER, content="hi")]
    out = _mock_build_payload(
        "m",
        msgs,
        options={"x": 1},
        format_schema={"type": "object"},
        tools=[{"name": "t"}],
        tool_choice="auto",
    )
    assert out["options"] == {"x": 1}
    assert out["format_schema"] == {"type": "object"}
    assert out["tools"] == [{"name": "t"}]
    assert out["tool_choice"] == "auto"