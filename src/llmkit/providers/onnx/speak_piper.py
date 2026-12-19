"""The piper-backed synthesis engine (task: "synthesis" recipes).

Weights and voice configs are EXTERNAL (under the consumer's
model_dir); the piper engine itself is an optional runtime dependency
imported lazily -- missing -> a typed configuration error with the
``llmkit[speak]`` install hint, never an import-time crash. One
speaker object per model id, built behind the provider's session lock
(the same lazy-load law as the transcription engines).

Deterministic local inference: the same (weights, text, options)
render the same audio; no streaming, no batch. Speed rides piper's
phoneme-length control (1.0 = native pace, < 1.0 faster, > 1.0
slower); volume rides the engine's own loudness knob; the sentence
pause is silence this module inserts between per-sentence chunks.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitRequestError,
)


def _wav_bytes(audio: Any, sample_rate: int) -> "tuple[bytes, float]":
    """One WAV-writing home: mono int16 PCM, clipped from float [-1.0, 1.0]."""
    import numpy as np

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return buf.getvalue(), len(audio) / float(sample_rate)


def _require_piper() -> Any:
    """The lazy engine import: missing -> typed, naming the extra."""
    try:
        import piper  # noqa: F401
    except Exception as e:
        raise LLMKitConfigurationError(
            "the synthesis engine needs the piper package (an optional, "
            "lazily-imported runtime dependency; llmkit ships none of "
            "it) -- install with `pip install llmkit[speak]`"
        ) from e
    voice_cls = getattr(piper, "PiperVoice", None)
    if voice_cls is None:
        # An installed piper that lost the voice API (version drift
        # or a stub install) would die a bare AttributeError at load
        # time -- refuse typed, naming the expectation.
        raise LLMKitConfigurationError(
            "the installed piper package exposes no PiperVoice "
            "(version drift or a stub install); llmkit[speak] "
            "expects the piper voice API"
        )
    return piper


class PiperSpeaker:
    """One voice: weights + config loaded once, renders on demand."""

    def __init__(self, weights_path: str | Path,
                 config_path: str | Path, *,
                 declared_rate: int | None = None) -> None:
        piper = _require_piper()
        self._voice = piper.PiperVoice.load(
            str(weights_path), config_path=str(config_path))
        voice_rate = int(self._voice.config.sample_rate)
        if declared_rate is not None:
            if isinstance(declared_rate, bool) or not isinstance(
                    declared_rate, (int, float)):
                # bool is an int subclass: a JSON true/false would ride
                # the int() cast as 1/0 and pass a 1 Hz comparison --
                # malformed recipe data, refuse typed.
                raise LLMKitConfigurationError(
                    f"the recipe row's declared sample_rate must be a "
                    f"non-bool number, got {declared_rate!r} "
                    f"(the voice config says {voice_rate})")
            if int(declared_rate) != voice_rate:
                # A recipe row that lies about its own sample rate
                # serves garbage on every render -- refuse, naming both.
                raise LLMKitConfigurationError(
                    f"the recipe row declares sample_rate {declared_rate} "
                    f"but the voice config says {voice_rate}")
        self._sample_rate = voice_rate

    def render(self, text: str, *, speed: float | None = None,
               volume: float | None = None,
               sentence_pause_s: float | None = None,
               comma_pause_s: float | None = None
               ) -> "tuple[bytes, float]":
        """Render WAV bytes for ``text`` -- returns (audio, seconds).

        Per-call pure: no state rides the shared voice between
        renders. Speed and the engine's phoneme-length control are
        the SAME unit (both duration multipliers), so the knob maps
        directly: speed 2.0 speaks twice as slow, 0.5 twice as fast.
        The comma pause rides real silence at clause boundaries: with
        it set, the text splits into clause and sentence segments
        (comma, semicolon, colon, then terminal punctuation), each
        segment synthesizes on its own, and the stitched pause seats
        exactly where the text punctuates -- sentence_pause_s stays
        between sentences, comma_pause_s between clauses. Unset, the
        engine's native sentence chunking is untouched. More segments
        cost more engine calls (a segmented render is slower); the
        caller's render timeout still fences the whole job.
        """
        if comma_pause_s is not None and comma_pause_s > 0:
            return self._render_segmented(
                text, speed=speed, volume=volume,
                sentence_pause_s=sentence_pause_s,
                comma_pause_s=comma_pause_s)
        import numpy as np
        from piper.config import SynthesisConfig

        syn = SynthesisConfig()
        if speed is not None:
            syn.length_scale = float(speed)
        if volume is not None:
            syn.volume = float(volume)
        chunks = list(self._voice.synthesize(text, syn_config=syn))
        if not chunks:
            raise LLMKitRequestError(
                "the engine produced no audio for the given text")
        sr = chunks[0].sample_rate
        pause = None
        if sentence_pause_s and sentence_pause_s > 0:
            pause = np.zeros(
                int(sr * float(sentence_pause_s)), dtype=np.float32)
        parts: list[Any] = []
        for i, chunk in enumerate(chunks):
            # every chunk's rate checks: a lying later chunk never
            # rides silently into the stitch
            if chunk.sample_rate != sr:
                raise LLMKitConfigurationError(
                    f"the voice config's sample rate "
                    f"{chunk.sample_rate} disagrees with the "
                    f"engine's {sr}")
            arr = np.asarray(chunk.audio_float_array, dtype=np.float32)
            if i and pause is not None:
                parts.append(pause)
            parts.append(arr)
        audio = np.concatenate(parts)
        # The engine output still agrees with the declared card: the
        # per-chunk loop catches chunks disagreeing with each other;
        # this catches a coherent render at the wrong rate (a recipe
        # row claiming a different rate read its own card wrong).
        if sr != self._sample_rate:
            raise LLMKitConfigurationError(
                f"the voice config's sample rate {sr} disagrees with "
                f"the engine's {self._sample_rate}")
        return _wav_bytes(audio, sr)

    def _render_segmented(self, text: str, *, speed: float | None,
                          volume: float | None,
                          sentence_pause_s: float | None,
                          comma_pause_s: float
                          ) -> "tuple[bytes, float]":
        """The clause-pause path: per-segment synthesis, stitched.

        A segment is one clause or sentence; each rides its own
        engine call (fresh prosody per segment), and the silence
        between them seats at the punctuation the splitter found:
        comma_pause_s at clause boundaries, sentence_pause_s at
        sentence boundaries (unset = none). A segment yielding no
        chunks drops silently; a render that produces no chunk at
        all refuses typed.
        """
        import numpy as np
        from piper.config import SynthesisConfig

        sr = self._sample_rate
        clause = np.zeros(
            int(sr * float(comma_pause_s)), dtype=np.float32)
        sentence = None
        if sentence_pause_s and sentence_pause_s > 0:
            sentence = np.zeros(
                int(sr * float(sentence_pause_s)), dtype=np.float32)
        parts: list[Any] = []
        chunk_samples = 0
        for segment, boundary in _split_clauses(text):
            syn = SynthesisConfig()
            if speed is not None:
                syn.length_scale = float(speed)
            if volume is not None:
                syn.volume = float(volume)
            chunks = list(
                self._voice.synthesize(segment, syn_config=syn))
            for chunk in chunks:
                # every chunk's rate checks: a lying later chunk
                # never rides silently into the stitch
                if chunk.sample_rate != sr:
                    raise LLMKitConfigurationError(
                        f"the voice config's sample rate "
                        f"{chunk.sample_rate} disagrees with the "
                        f"engine's {sr}")
                arr = np.asarray(chunk.audio_float_array,
                                 dtype=np.float32)
                parts.append(arr)
                chunk_samples += arr.shape[0]
            if boundary == "clause":
                parts.append(clause)
            elif boundary == "sentence" and sentence is not None:
                parts.append(sentence)
        if chunk_samples == 0:
            raise LLMKitRequestError(
                "the engine produced no audio for the given text")
        audio = np.concatenate(parts)
        return _wav_bytes(audio, sr)

    def sample_rate(self) -> int:
        return self._sample_rate


_CLAUSE_ENDERS = ",;:"
_SENTENCE_ENDERS = ".!?\u2026"


def _split_clauses(text: str) -> "list[tuple[str, str]]":
    """Split text into clause and sentence segments at punctuation.

    Returns (segment, boundary) pairs in text order: boundary is
    "clause" (comma, semicolon, colon), "sentence" (terminal
    punctuation), or "" after the last segment (no trailing pause).
    A separator terminates a run only when whitespace or the text's
    end follows -- decimals, times and thousand groups stay whole.
    Consecutive separators collapse to the stronger boundary; a run
    always carries its own separator, so a segment is never
    whitespace-only; the whitespace a run absorbs rides its
    own segment's tail.
    """
    runs: list[tuple[str, str]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch not in _CLAUSE_ENDERS and ch not in _SENTENCE_ENDERS:
            i += 1
            continue
        kind = "sentence" if ch in _SENTENCE_ENDERS else "clause"
        j = i + 1
        while j < n:
            nxt = text[j]
            if nxt in _CLAUSE_ENDERS or nxt in _SENTENCE_ENDERS:
                if nxt in _SENTENCE_ENDERS:
                    kind = "sentence"
                j += 1
            elif nxt.isspace():
                j += 1
            else:
                break
        if j < n and j == i + 1 and not text[j].isspace():
            # the separator sits inside a token (3.14, 1,000,
            # 10:30) -- not a boundary; keep scanning
            i += 1
            continue
        end = n if j >= n else j
        runs.append((text[start:end], kind if j < n else ""))
        start = end
        i = end
    if start < n:
        # a tail without terminal punctuation is still a segment
        runs.append((text[start:], ""))
    return runs
