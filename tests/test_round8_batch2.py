"""Bundled data honesty and the capability ladder."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmkit.model_info import get_lookup
from llmkit.providers.openai.convert import _is_reasoning_model

DATA = Path(__file__).resolve().parent.parent / "src" / "llmkit" / "data"


def _models(provider: str) -> dict:
    return json.loads((DATA / f"{provider}_models.json").read_text(encoding="utf-8"))["models"]


# -- H7: the reasoning prefix list and the capability flags agree -----------

def test_every_reasoning_model_advertises_thinking():
    """A model the converter treats as reasoning (max_completion_tokens) must say thinking: true."""
    lookup = get_lookup("openai")
    bad = []
    for mid, entry in _models("openai").items():
        caps = lookup.capabilities_for(mid)
        if caps.get("completion") is False or not _is_reasoning_model(mid):
            continue
        if caps.get("thinking") is not True:
            bad.append(mid)
    assert bad == []


# -- M25: audio models advertise audio ---------------------------------------

@pytest.mark.parametrize("mid", [
    "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe-2025-03-20", "gpt-4o-mini-transcribe-2025-12-15",
    "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-03-20", "gpt-4o-mini-tts-2025-12-15",
])
def test_transcribe_and_tts_rows_advertise_audio(mid):
    caps = get_lookup("openai").capabilities_for(mid)
    assert caps.get("audio") is True and caps.get("completion") is False


def test_every_openai_transcribe_or_tts_id_advertises_audio():
    lookup = get_lookup("openai")
    bad = [m for m in _models("openai") if ("transcribe" in m or "-tts" in m)
           and lookup.capabilities_for(m).get("audio") is not True]
    assert bad == []


# -- M2: an explicit empty capabilities block is authoritative ---------------

def test_empty_capabilities_block_is_authoritative(monkeypatch):
    from llmkit.model_info import SCHEMA_VERSION, ModelInfoLookup

    text = json.dumps({
        "schema_version": SCHEMA_VERSION, "provider": "openai",
        "defaults": {"completion": True},
        "families": [{"prefix": "x", "capabilities": {"vision": True}}],
        "models": {"x-1": {"context_window": 10, "capabilities": {}}},
    })
    monkeypatch.setattr("llmkit.model_info.Path.read_text", lambda self, encoding="utf-8": text)
    caps = ModelInfoLookup("openai").capabilities_for("x-1")
    assert caps.get("vision") is not True        # the prefix row must not fill an explicit {}
    assert caps.get("completion") is True        # defaults still apply


# -- M28: an empty exhaustive capability list is "unknown", not "nothing" -------

def test_empty_api_capability_list_falls_back_to_the_ladder():
    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import compose

    live = ModelInfo(id="qwen3.8:27b", provider="ollama",
                     api_caps={}, api_caps_exhaustive=False)
    caps = compose("ollama", "qwen3.8:27b", live).capabilities
    ladder = get_lookup("ollama").capabilities_for("qwen3.8:27b")
    assert all(caps[k] == v for k, v in ladder.items())


def test_ollama_empty_capabilities_array_is_not_declared():
    from llmkit.models import translate_ollama_entry

    from llmkit.model_resolve import compose

    live = translate_ollama_entry({"model": "qwen3.8:27b", "capabilities": []},
                                  provider_key="ollama", exhaustive=True)
    caps = compose("ollama", "qwen3.8:27b", live).capabilities
    ladder = get_lookup("ollama").capabilities_for("qwen3.8:27b")
    assert all(caps[k] == v for k, v in ladder.items())


# -- M4: reasoning_rows.json declares a schema_version and the loader enforces it ---

