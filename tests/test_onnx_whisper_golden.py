"""Golden tests for the onnx transcription path (spec 106 v2).

The correctness backbone: validate the mel transform, the KV-cache
manager, and the greedy decode loop AS ONE CHAIN against the
installed ``openai-whisper`` reference (the [whisper]-extra doctrine:
openai-whisper is a TEST-ONLY dependency here, like ``onnx`` for the
tiny-graph tests).

Skipping is clean at three levels:
- no ``whisper`` (reference) module -> the whole module skips
- no ``tokenizers`` (runtime dep) -> the whole module skips
- no real whisper-tiny model files (LLMKIT_ONNX_MODEL_DIR must
  contain whisper-tiny/) -> the transcription golden skips; the mel
  golden still runs (it needs only the filterbank + the reference)

The speech fixture (``fixtures_speech_fox.wav``, 2.66s, 22.05 kHz --
exercises the resample path) is a synthetic TTS rendering of "The
quick brown fox jumps over the lazy dog." checked in under tests/ (generated with Piper and the LibriTTS
voice, dataset CC BY 4.0; see NOTICE).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

whisper = pytest.importorskip("whisper")
pytest.importorskip("whisper.audio")
pytest.importorskip("tokenizers")

from llmkit.providers.onnx.whisper_mel import (  # noqa: E402
    log_mel,
    pad_or_trim_frames,
)
from llmkit.providers.onnx.whisper_tokenizer import (  # noqa: E402
    WhisperTokenizer,
)

FIXTURE = Path(__file__).parent / "fixtures_speech_fox.wav"
# Documented tolerance (numpy-vs-torch FFT path): max observed ~6.3e-2
# near the log10 clamp floor; mean diff ~3e-4. See spec 106.
MEL_ATOL = 1.3e-1
MEL_MEAN_MAX = 1e-3


def _model_dir() -> Path | None:
    d = os.environ.get("LLMKIT_ONNX_MODEL_DIR", "")
    p = Path(d) if d else None
    if p is not None and (p / "whisper-tiny").is_dir():
        return p
    return None


class TestMelGolden:
    """The mel transform array-equals the reference within the
    documented tolerance, at several lengths (5s / 31s), and the
    reference's frame counts match EXACTLY (padding semantics)."""

    @staticmethod
    def _ref_mel(audio: np.ndarray) -> np.ndarray:
        import whisper.audio as wa

        return whisper.log_mel_spectrogram(
            audio, n_mels=80, padding=wa.N_SAMPLES
        ).numpy()

    @pytest.mark.parametrize("seconds", [5, 31])
    def test_log_mel_matches_reference(self, seconds: int) -> None:
        audio = (
            np.random.default_rng(11).standard_normal(16000 * seconds)
            * 0.05
        ).astype(np.float32)
        ref = self._ref_mel(audio)
        got = log_mel(
            audio,
            n_mels=80,
            n_fft=400,
            hop_length=160,
            chunk_frames=3000,
        )
        # Frame counts are EXACT (the reference's padding=N_SAMPLES
        # semantics: always one 30s chunk of right zero-pad).
        assert got.shape == ref.shape, (got.shape, ref.shape)
        diff = np.abs(got - ref)
        assert diff.mean() < MEL_MEAN_MAX, f"mean diff {diff.mean():.3e}"
        assert np.allclose(got, ref, atol=MEL_ATOL)

    def test_chunk_slicing_matches_reference(self) -> None:
        import whisper.audio as wa

        # 65s: 3 chunks; every pad_or_trim chunk within tolerance
        audio = (
            np.random.default_rng(11).standard_normal(16000 * 65)
            * 0.05
        ).astype(np.float32)
        ref = self._ref_mel(audio)
        got = log_mel(
            audio,
            n_mels=80,
            n_fft=400,
            hop_length=160,
            chunk_frames=3000,
        )
        content = ref.shape[1] - 3000
        seek = 0
        while seek < content:
            seg = min(3000, content - seek)
            rc = wa.pad_or_trim(ref[:, seek : seek + seg], 3000)
            gc = pad_or_trim_frames(got[:, seek : seek + seg], 3000)
            assert np.allclose(gc, rc, atol=MEL_ATOL), f"chunk@{seek}"
            seek += seg

    def test_fixture_transcribes_identically(self) -> None:
        """End-to-end on the checked-in fixture: the llmkit chain
        (soundfile decode + resample + mel + decode loop) matches
        the reference's own text. Skips without the model files."""
        model_dir = _model_dir()
        if model_dir is None:
            pytest.skip("whisper-tiny model files absent (LLMKIT_ONNX_MODEL_DIR)")
        from llmkit.providers.onnx.whisper_transcribe import (
            WhisperTranscriber,
        )

        engine = WhisperTranscriber(
            encoder_path=str(model_dir / "whisper-tiny" / "encoder_model.onnx"),
            decoder_path=str(
                model_dir / "whisper-tiny" / "decoder_model_merged.onnx"
            ),
            tokenizer_path=str(
                model_dir / "whisper-tiny" / "tokenizer.json"
            ),
            config={
                "mel": {
                    "sample_rate": 16000,
                    "n_mels": 80,
                    "n_fft": 400,
                    "hop_length": 160,
                    "duration": 30,
                },
                "max_new_tokens": 448,
                "default_language": None,
            },
        )
        audio_bytes = FIXTURE.read_bytes()
        text, lang, duration, _note = engine.transcribe(audio_bytes)
        # The reference on the same file, forced-en (its own decode of
        # the auto-detected language may drift on synthetic audio; the
        # deterministic comparison is forced-en vs forced-en).
        model = whisper.load_model("tiny", device="cpu")
        ref = whisper.transcribe(
            model,
            str(FIXTURE),
            verbose=False,
            beam_size=1,
            without_timestamps=True,
            language="en",
        )
        assert text == ref["text"].strip()
        assert lang == "en"
        assert duration > 2.0


class TestTokenizerGolden:
    """The wrapper reproduces the reference's derived quantities
    bit-for-bit (no vendored tables)."""

    def _wrapper(self) -> WhisperTokenizer:
        model_dir = _model_dir()
        if model_dir is None:
            pytest.skip("whisper tokenizer.json absent (LLMKIT_ONNX_MODEL_DIR)")
        return WhisperTokenizer(
            str(model_dir / "whisper-tiny" / "tokenizer.json")
        )

    def test_special_ids_and_sets(self) -> None:
        wt = self._wrapper()
        ref = whisper.tokenizer.get_tokenizer(multilingual=True)
        assert wt.eot == ref.eot
        assert wt.sot == ref.sot
        assert wt.transcribe == ref.transcribe
        assert wt.translate == ref.translate
        assert wt.no_timestamps == ref.no_timestamps
        assert wt.timestamp_begin == ref.timestamp_begin
        assert wt.blank == ref.encode(" ")[0]
        assert set(wt.non_speech_tokens) == set(ref.non_speech_tokens)
        # the reference DecodingTask suppress set: non_speech + 6
        ref_suppress = set(ref.non_speech_tokens) | {
            ref.transcribe, ref.translate, ref.sot, ref.sot_prev,
            ref.sot_lm, ref.no_speech,
        }
        assert set(wt.suppress_tokens) == ref_suppress

    def test_language_mapping(self) -> None:
        wt = self._wrapper()
        ref = whisper.tokenizer.get_tokenizer(multilingual=True)
        ref_map = dict(zip(ref.all_language_codes, ref.all_language_tokens))
        assert wt.language_token_by_code == ref_map

    def test_decode_roundtrip(self) -> None:
        wt = self._wrapper()
        ref = whisper.tokenizer.get_tokenizer(multilingual=True)
        for phrase in ["hello world", "The quick brown fox.", "  spaces  "]:
            ids = wt.encode(phrase)
            assert wt.decode(ids) == ref.decode(ids)