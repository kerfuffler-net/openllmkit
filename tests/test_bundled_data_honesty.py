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


# -- the reasoning prefix list and the capability flags agree -----------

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


# -- audio models advertise their door ------------------------------------

@pytest.mark.parametrize("mid", [
    "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe-2025-03-20", "gpt-4o-mini-transcribe-2025-12-15",
])
def test_transcribe_rows_advertise_transcribe(mid):
    caps = get_lookup("openai").capabilities_for(mid)
    assert caps.get("audio_transcribe") is True and caps.get("completion") is False


@pytest.mark.parametrize("mid", [
    "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-03-20", "gpt-4o-mini-tts-2025-12-15",
])
def test_tts_rows_advertise_speak(mid):
    caps = get_lookup("openai").capabilities_for(mid)
    assert caps.get("audio_speak") is True and caps.get("completion") is False


def test_every_openai_transcribe_or_tts_id_advertises_its_door():
    lookup = get_lookup("openai")
    bad = [m for m in _models("openai") if "transcribe" in m
           and lookup.capabilities_for(m).get("audio_transcribe") is not True]
    bad += [m for m in _models("openai") if "-tts" in m
            and lookup.capabilities_for(m).get("audio_speak") is not True]
    assert bad == []


# -- an explicit empty capabilities block is authoritative ---------------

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


# -- an empty exhaustive capability list is "unknown", not "nothing" -------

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


# -- the audio doors: every classified row carries exactly its door ----
#
# audio_transcribe = audio input -> text; audio_speak = voice synthesis
# (the speak door). Music generation rides audio_output (its door
# below) -- the two audio-output doors stay distinct.
# Each row's pair is grounded in its wire face; a misclassified row
# fails here -- the data alone cannot prove a door.

_AUDIO_DOOR_ROWS = [
    # openai: the exact transcribe/tts rows, then the four family
    # prefixes queried through family members
    ("openai", "gpt-4o-mini-transcribe", True, False),
    ("openai", "gpt-4o-mini-transcribe-2025-03-20", True, False),
    ("openai", "gpt-4o-mini-transcribe-2025-12-15", True, False),
    ("openai", "gpt-4o-mini-tts", False, True),
    ("openai", "gpt-4o-mini-tts-2025-03-20", False, True),
    ("openai", "gpt-4o-mini-tts-2025-12-15", False, True),
    ("openai", "whisper-1", True, False),
    ("openai", "tts-1", False, True),
    ("openai", "gpt-realtime", True, True),
    ("openai", "gpt-audio-mini", True, True),
    # gemini: live/bidi sessions carry both doors; TTS, music, and
    # genie carry speak; transcribe models and the audio-input chat
    # rows carry transcribe
    ("gemini", "gemini-2.5-flash-native-audio-preview-12-2025", True, True),
    ("gemini", "gemini-3.1-flash-live-preview", True, True),
    ("gemini", "gemini-3.5-live-translate-preview", True, True),
    ("gemini", "gemini-3.8-live", True, True),
    ("gemini", "gemini-3.8-live-extended-thinking", True, True),
    ("gemini", "gemini-4-live", True, True),
    ("gemini", "gemini-4-live-translate", True, True),
    ("gemini", "gemini-2.5-flash-preview-tts", False, True),
    ("gemini", "gemini-2.5-pro-preview-tts", False, True),
    ("gemini", "gemini-3.1-flash-tts-preview", False, True),
    ("gemini", "gemini-3.8-flash-lite-tts", False, True),
    ("gemini", "gemini-3.8-flash-tts", False, True),
    ("gemini", "lyria-3-clip-preview", False, False),
    ("gemini", "lyria-3-pro-preview", False, False),
    ("gemini", "lyria-3.5", False, False),
    ("gemini", "lyria-realtime-exp", False, True),
    ("gemini", "genie-4", False, True),
    ("gemini", "gemini-3.5-transcribe", True, False),
    ("gemini", "gemini-3.5-transcribe-live", True, False),
    ("gemini", "gemini-3.1-flash-lite", True, False),
    ("gemini", "gemini-3.5-flash", True, False),
    ("gemini", "gemini-3.5-flash-lite", True, False),
    ("gemini", "gemini-3.6-flash", True, False),
    ("gemini", "gemini-3.7-flash", True, False),
    ("gemini", "gemini-3.8-flash", True, False),
    ("gemini", "gemini-robotics-er-2-preview", True, False),
    ("gemini", "gemini-robotics-er-2-streaming-preview", True, False),
    # ollama: the native audio face is input (the gemma4/gemma3n
    # models and the whisper family; the speak door has no ollama wire)
    ("ollama", "gemma4", True, False),
    ("ollama", "gemma3n", True, False),
    ("ollama", "whisper:13b", True, False),
    # onnx: the voice rows are synthesis; the whisper rows ride the
    # original `transcription` key (they never carried "audio")
    ("onnx", "hfc_female", False, True),
    ("onnx", "hfc_male", False, True),
]


@pytest.mark.parametrize("provider,mid,want_t,want_s", _AUDIO_DOOR_ROWS)
def test_split_rows_carry_exactly_their_classified_door(
        provider, mid, want_t, want_s):
    """Each classified row grades exactly its door(s) through the
    lookup the consumers ride -- a wrong door fails here."""
    caps = get_lookup(provider).capabilities_for(mid)
    assert (caps.get("audio_transcribe") is True) is want_t
    assert (caps.get("audio_speak") is True) is want_s

# -- the audio-generation door: music rows carry audio_output, and ----
# voice synthesis must NOT (the two-door law: music != TTS).
_AUDIO_GENERATION_ROWS = [
    ("gemini", "lyria-3-clip-preview", True),
    ("gemini", "lyria-3-pro-preview", True),
    ("gemini", "lyria-3.5", True),
    ("gemini", "gemini-3.8-flash-tts", False),
]


@pytest.mark.parametrize("provider,mid,want_g", _AUDIO_GENERATION_ROWS)
def test_audio_generation_rows_carry_exactly_the_music_door(
        provider, mid, want_g):
    """Each music-capable row grades the generate_audio door through
    the lookup the consumers ride; a voice-synthesis row must not."""
    caps = get_lookup(provider).capabilities_for(mid)
    assert (caps.get("audio_output") is True) is want_g


# -- reasoning_rows.json declares a schema_version and the loader enforces it ---

