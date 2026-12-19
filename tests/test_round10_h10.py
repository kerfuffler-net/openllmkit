"""One capability merge, one home: compose() in llmkit.model_resolve (spec 050).

The module-level resolve_capabilities, the catalog delegate and the
infer_capabilities hook are deleted; providers return partial live rows.
"""

from __future__ import annotations

import llmkit.model_resolve
import llmkit.models

from llmkit.model_info import ModelInfo, get_lookup
from llmkit.model_resolve import compose
from llmkit.provider import LLMProvider


def _live(api_caps, exhaustive):
    return ModelInfo(id="qwen3.8:27b", provider="ollama",
                     api_caps=api_caps, api_caps_exhaustive=exhaustive)


def test_old_mechanisms_are_deleted() -> None:
    assert not hasattr(llmkit.model_resolve, "resolve_capabilities")
    assert not hasattr(llmkit.models, "resolve_capabilities")
    import llmkit.model_catalog as _catalog
    # The name is the ratified era-loader home (specs 050/107); the
    # deleted capability mechanisms stay nameless in every chain home.
    assert not hasattr(_catalog, "resolve_capabilities")
    assert not hasattr(_catalog, "infer_capabilities")
    assert not hasattr(LLMProvider, "resolve_capabilities")
    assert not hasattr(LLMProvider, "infer_capabilities")
    assert not hasattr(get_lookup("openai"), "has_capability_answer")


def test_bare_id_is_the_bundled_ladder() -> None:
    got = compose("ollama", "qwen3.8:27b")
    assert got is not None
    ladder = get_lookup("ollama").capabilities_for("qwen3.8:27b")
    assert {k: v for k, v in got.capabilities.items() if k in ladder} == ladder


def test_non_exhaustive_live_overlays_ladder() -> None:
    ladder = get_lookup("ollama").capabilities_for("qwen3.8:27b")
    got = compose("ollama", "qwen3.8:27b", _live({"pdf": True}, False))
    assert got.capabilities["pdf"] is True
    assert {k: got.capabilities[k] for k in ladder} == ladder


def test_exhaustive_live_replaces_ladder() -> None:
    got = compose("ollama", "qwen3.8:27b", _live({"vision": True}, True))
    assert got.capabilities["vision"] is True
    assert all(v is False for k, v in got.capabilities.items() if k != "vision")


def test_non_exhaustive_empty_overlay_falls_to_ladder() -> None:
    ladder = get_lookup("ollama").capabilities_for("qwen3.8:27b")
    got = compose("ollama", "qwen3.8:27b", _live({}, False))
    assert {k: got.capabilities[k] for k in ladder} == ladder
