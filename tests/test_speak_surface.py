"""The speak surface's contract pins (spec 106, the synthesis task).

The ABC/CLI/listing faces run everywhere (no engine needed); the
engine boundary pins (render, declared-rate, lazy-import refusal)
skip cleanly where piper is absent -- the same doctrine as the
whisper golden tests.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from llmkit.client_engine import _speak_options, _SpeakOp
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)


def test_speak_default_not_supported():
    """The ABC default doctrine: a provider that does not override
    speak raises typed, naming the synthesis capability + the onnx
    hint."""
    from llmkit.provider import LLMProvider

    class _Bare(LLMProvider):
        provider_key = "bare"

        def complete(self, request):
            raise LLMKitNotSupportedError(provider="bare",
                                          capability="complete")

    bare = _Bare()
    with pytest.raises(LLMKitNotSupportedError) as ei:
        bare.speak("bare/m", "hello")
    assert "synthesis" in str(ei.value)
    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(bare.aspeak("bare/m", "hello"))


def test_speak_options_ride_only_when_set():
    """An unset knob does not ride (the provider treats absent as the
    engine default); each knob rides alone under its own name."""
    assert _speak_options(_SpeakOp(model=None, text="x")) is None
    assert _speak_options(_SpeakOp(model=None, text="x", speed=1.5)) == {
        "speed": 1.5,
    }
    assert _speak_options(
        _SpeakOp(model=None, text="x", speed=0.9, volume=1.2,
                 sentence_pause_s=0.4, comma_pause_s=0.1)
    ) == {"speed": 0.9, "volume": 1.2, "sentence_pause_s": 0.4,
          "comma_pause_s": 0.1}


def _provider_with(tmp_path: Path, recipes: dict) -> object:
    from llmkit.providers.onnx.provider import OnnxProvider

    prov = OnnxProvider(model_dir=str(tmp_path))
    prov._recipes = recipes
    return prov


def test_speak_refuses_non_synthesis_entries(tmp_path):
    """A transcription/embedding entry or an unknown id refuses typed,
    naming the expected task entry."""

    def _entry(task: str) -> dict:
        return {
            "capabilities": {"completion": False},
            "task": task,
            "task_config": {},
        }

    prov = _provider_with(tmp_path, {
        "whisper-tiny": _entry("transcription"),
        "ryan": _entry("synthesis"),
    })
    with pytest.raises(Exception) as ei:
        prov.speak("whisper-tiny", "hello")
    assert "synthesis" in str(ei.value)
    with pytest.raises(Exception) as ei:
        prov.speak("unknown", "hello")
    assert "synthesis" in str(ei.value)


def test_speak_options_validation(tmp_path):
    """Unknown options and non-positive values refuse before any
    engine build (fail-closed, the input named)."""
    prov = _provider_with(tmp_path, {})
    with pytest.raises(LLMKitRequestError) as ei:
        prov.speak("m", "hello", options={"temperature": 0.5})
    assert "unknown option" in str(ei.value)
    with pytest.raises(LLMKitRequestError) as ei:
        prov.speak("m", "hello", options={"speed": 0})
    assert "> 0" in str(ei.value)
    with pytest.raises(LLMKitRequestError) as ei:
        prov.speak("m", "hello", options={"volume": "loud"})
    assert "number" in str(ei.value)
    with pytest.raises(LLMKitRequestError) as ei:
        prov.speak("m", "hello", options={"comma_pause_s": -1})
    assert "> 0" in str(ei.value)


def test_speak_refuses_missing_weights(tmp_path):
    """A synthesis entry whose weights/config pair is absent refuses
    loud at build, naming the file(s)."""
    prov = _provider_with(tmp_path, {
        "ryan": {
            "capabilities": {},
            "task": "synthesis",
            "task_config": {
                "engine": "piper",
                "weights": "ryan.onnx",
                "config": "ryan.onnx.json",
            },
        },
    })
    with pytest.raises(Exception) as ei:
        prov.speak("ryan", "hello")
    assert "missing task_config" in str(ei.value)


def test_list_models_lists_synthesis_rows_live(tmp_path):
    """A synthesis row lists live when its weights pair exists on
    disk (and not when the files are absent)."""
    from llmkit.providers.onnx.provider import OnnxProvider

    prov = OnnxProvider(model_dir=str(tmp_path))
    prov._recipes = {
        "ryan": {
            "task": "synthesis",
            "task_config": {"engine": "piper", "weights": "ryan.onnx",
                            "config": "ryan.onnx.json"},
        },
        "amy": {
            "task": "synthesis",
            "task_config": {"engine": "piper", "weights": "amy.onnx",
                            "config": "amy.onnx.json"},
        },
    }
    (tmp_path / "ryan").mkdir()
    (tmp_path / "ryan" / "ryan.onnx").write_bytes(b"x")
    (tmp_path / "ryan" / "ryan.onnx.json").write_text("{}")
    ids = prov.list_models()
    assert "ryan" in ids and "amy" not in ids


def test_render_knobs_pause_and_duration(tmp_path):
    """The engine's render contract, pinned at the boundary with a
    stub voice: speed maps IDENTITY onto the engine's length scale
    (both are duration multipliers -- direction verified live on the
    real engine: the same sentence rendered 5.25s native and 9.03s at
    speed 2.0); volume rides as a multiplier; a sentence pause
    inserts silence strictly between chunks; the result is a (RIFF
    bytes, seconds) pair."""
    pytest.importorskip("piper")
    import numpy as np
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    seen: dict = {}

    class _Chunk:
        sample_rate = 22050

    class _FakeVoice:
        class config:
            sample_rate = 22050

        def synthesize(self, text, syn_config=None):
            seen["syn"] = syn_config
            ls = getattr(syn_config, "length_scale", None)
            n = int(22050 * (ls if ls else 1.0))
            chunks = []
            for _ in range(2):
                c = _Chunk()
                c.audio_float_array = np.ones(n, dtype=np.float32) * 0.5
                chunks.append(c)
            return chunks

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050

    _a0, d0 = spk.render("text")
    _a1, d1 = spk.render("text", speed=2.0, volume=2.0)
    assert seen["syn"].length_scale == 2.0, "speed maps identity"
    assert seen["syn"].volume == 2.0, "volume rides as set"
    assert d1 == pytest.approx(d0 * 2.0), "2x speed renders 2x duration"
    assert _a1[:4] == b"RIFF"
    _a2, d2 = spk.render("text", sentence_pause_s=0.5)
    assert d2 == pytest.approx(d0 + 0.5), "one pause between two chunks"


def test_render_comma_pause_segments(tmp_path):
    """The comma pause's segment path, pinned at the boundary: the
    text splits at clause and sentence punctuation, each segment
    synthesizes on its own, and the stitched silences seat exactly
    where the text punctuates -- one clause pause between clauses,
    one sentence pause between sentences, none after the last. The
    whitespace a punctuation run absorbs rides its own segment's
    tail; the unset knob rides the native chunk path untouched."""
    pytest.importorskip("piper")
    import numpy as np
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    calls: list[str] = []

    class _Chunk:
        sample_rate = 22050

    class _FakeVoice:
        class config:
            sample_rate = 22050

        def synthesize(self, text, syn_config=None):
            calls.append(text)
            c = _Chunk()
            c.audio_float_array = np.ones(11025, dtype=np.float32)
            return [c]

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050

    _a, d = spk.render("Hi, there. Ok?", comma_pause_s=0.1,
                       sentence_pause_s=0.2)
    assert calls == ["Hi, ", "there. ", "Ok?"]
    assert d == pytest.approx(3 * 0.5 + 0.1 + 0.2), (
        "clause pause after 'Hi,', sentence pause after 'there. ', "
        "none after the last segment")
    _a0, d0 = spk.render("Hi, there. Ok?")
    assert calls == ["Hi, ", "there. ", "Ok?", "Hi, there. Ok?"]
    assert d0 == pytest.approx(0.5), (
        "the unset comma knob rides the native chunk path")
    calls.clear()
    _a3, d3 = spk.render("Hello, world. Good", comma_pause_s=0.1,
                         sentence_pause_s=0.2)
    assert calls == ["Hello, ", "world. ", "Good"]
    assert d3 == pytest.approx(1.8), (
        "a tail without terminal punctuation still rides whole")
    calls.clear()
    _a4, d4 = spk.render("plain text", comma_pause_s=0.1)
    assert calls == ["plain text"]
    assert d4 == pytest.approx(0.5), (
        "no punctuation at all renders as one segment")
    calls.clear()
    _a5, _d5 = spk.render("value 3.14 and 1,000 at 10:30, done",
                          comma_pause_s=0.1)
    assert calls == ["value 3.14 and 1,000 at 10:30, ", "done"], (
        "protected tokens never split")
    calls.clear()
    _a6, _d6 = spk.render("ok", comma_pause_s=0)
    assert calls == ["ok"], "zero rides the native path like unset"
    calls.clear()
    _a7, _d7 = spk.render("ok", comma_pause_s=0.1)
    _a8, _d8 = spk.render("ok", comma_pause_s=0.1)
    assert _a7 == _a8, "the same inputs render the same bytes"


def test_render_segmented_checks_every_chunk_rate(tmp_path):
    """A LATER chunk lying about its rate refuses typed -- the
    stitch never rides a rate it did not check."""
    pytest.importorskip("piper")
    import numpy as np
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    class _Chunk:
        def __init__(self, rate: int) -> None:
            self.sample_rate = rate
            self.audio_float_array = np.ones(
                11025, dtype=np.float32)

    class _FakeVoice:
        class config:
            sample_rate = 22050

        def synthesize(self, text, syn_config=None):
            # the SECOND chunk of one segment carries the lie: a
            # chunks[0]-only check cannot catch it, a per-chunk
            # check must
            if text.strip() == "b":
                return [_Chunk(22050), _Chunk(16000)]
            return [_Chunk(22050)]

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050
    with pytest.raises(LLMKitConfigurationError) as ei:
        spk.render("a, b", comma_pause_s=0.1)
    assert "16000" in str(ei.value)


def test_render_segmented_refuses_a_chunkless_render(tmp_path):
    """No chunk anywhere refuses typed -- inserted pauses alone
    never pass as audio."""
    pytest.importorskip("piper")
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    class _FakeVoice:
        class config:
            sample_rate = 22050

        def synthesize(self, text, syn_config=None):
            return []

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050
    with pytest.raises(LLMKitRequestError):
        spk.render("hello", comma_pause_s=0.1)


def test_declared_rate_refusal(tmp_path, monkeypatch):
    """A synthesis recipe that lies about its sample rate refuses at
    build, naming both numbers; an honest row builds."""
    pytest.importorskip("piper")
    from types import SimpleNamespace

    import llmkit.providers.onnx.speak_piper as sp_mod

    class _FakeVoice:
        class config:
            sample_rate = 22050

    fake = SimpleNamespace(PiperVoice=SimpleNamespace(
        load=staticmethod(lambda w, config_path=None: _FakeVoice())))
    monkeypatch.setattr(sp_mod, "_require_piper", lambda: fake)
    spk = sp_mod.PiperSpeaker(tmp_path / "v.onnx", tmp_path / "v.json")
    assert spk.sample_rate() == 22050
    with pytest.raises(LLMKitConfigurationError) as ei:
        sp_mod.PiperSpeaker(tmp_path / "v.onnx", tmp_path / "v.json",
                            declared_rate=16000)
    assert "16000" in str(ei.value) and "22050" in str(ei.value)


def test_missing_engine_refusal(tmp_path):
    """Where piper is absent the lazy import refuses typed, naming
    the [speak] extra -- never an import-time crash. Skips where the
    engine is installed (the dev-probe venv)."""
    import importlib.util

    if importlib.util.find_spec("piper") is not None:
        pytest.skip("piper is installed here; the refusal runs where "
                    "it is absent")
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    with pytest.raises(LLMKitConfigurationError) as ei:
        PiperSpeaker(weights_path=tmp_path / "v.onnx",
                     config_path=tmp_path / "v.json")
    assert "llmkit[speak]" in str(ei.value)


def test_render_lies_later_chunk_rate_refuses_at_the_stitch(tmp_path):
    """The plain render path checks EVERY chunk's rate, not only
    chunk 0's (the segmented path's law): a later chunk claiming a
    different rate refuses before the stitch, never rides silent
    into the WAV."""
    pytest.importorskip("piper")
    import numpy as np
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    class _Chunk:
        def __init__(self, rate):
            self.sample_rate = rate

    class _FakeVoice:
        class config:
            sample_rate = 22050

        def synthesize(self, text, syn_config=None):
            c0 = _Chunk(22050)
            c0.audio_float_array = np.ones(10, dtype=np.float32)
            c1 = _Chunk(44100)
            c1.audio_float_array = np.ones(10, dtype=np.float32)
            return [c0, c1]

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050

    with pytest.raises(LLMKitConfigurationError, match="22050"):
        spk.render("text")


def test_render_coherent_rate_still_matches_the_declared_card(tmp_path):
    """Every chunk agrees with every other but the whole render
    disagrees with the declared voice config: the card check refuses
    (the per-chunk law alone cannot see this face)."""
    pytest.importorskip("piper")
    import numpy as np
    from llmkit.providers.onnx.speak_piper import PiperSpeaker

    class _Chunk:
        def __init__(self, rate):
            self.sample_rate = rate

    class _FakeVoice:
        class config:
            sample_rate = 44100

        def synthesize(self, text, syn_config=None):
            c0 = _Chunk(44100)
            c0.audio_float_array = np.ones(10, dtype=np.float32)
            c1 = _Chunk(44100)
            c1.audio_float_array = np.ones(10, dtype=np.float32)
            return [c0, c1]

    spk = PiperSpeaker.__new__(PiperSpeaker)
    spk._voice = _FakeVoice()
    spk._sample_rate = 22050

    with pytest.raises(LLMKitConfigurationError, match="22050"):
        spk.render("text")
