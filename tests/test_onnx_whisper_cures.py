"""The whisper decode-cure faces: budget arithmetic, repeat guard,
per-chunk degrade. Weights-free -- fake sessions under the KV-cache
manager's declared convention plus the REAL mel/audio-decode chain;
the live whole-file face rides test_onnx_whisper_golden."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")

from llmkit import LLMKitRequestError  # noqa: E402
from llmkit.providers.onnx.whisper_transcribe import (  # noqa: E402
    WhisperTranscriber,
)


class _StubTokenizer:
    sot = 1
    sot_prev = 2
    transcribe = 3
    no_timestamps = 4
    blank = 0
    eot = 5
    suppress_tokens = []

    def language_token(self, _code: str) -> int:
        return 1

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids if i < self.eot)


_EOT = _StubTokenizer.eot


class _StubEncoder:
    """Stands in for the encoder session: the projection is zeros."""

    def run(self, _names, feed):
        mel = next(iter(feed.values()))
        return [np.zeros((1, mel.shape[1], 512), dtype=np.float32)]


class _KVFakeInput:
    def __init__(self, name: str, shape) -> None:
        self.name = name
        self.shape = shape


class _FakeDecoderSession:
    """The past_key_values.N.{decoder,encoder}.{key,value} /
    present.N.* convention the KV-cache manager asserts, as a plain
    object; run() walks a scripted argmax (one token per step)."""

    def __init__(self, script: list[int]) -> None:
        self.script = list(script)
        self.inputs: list[_KVFakeInput] = [
            _KVFakeInput("input_ids", (1, "seq")),
            _KVFakeInput("encoder_hidden_states", (1, 1500, 512)),
            _KVFakeInput("use_cache_branch", (1,)),
        ]
        for part in ("decoder", "encoder"):
            for slot in ("key", "value"):
                self.inputs.append(
                    _KVFakeInput(
                        f"past_key_values.0.{part}.{slot}",
                        (1, 4, "past", 8),
                    )
                )
        self.outputs: list[_KVFakeInput] = [
            _KVFakeInput("logits", (1, 1, 10))
        ]
        for part in ("decoder", "encoder"):
            for slot in ("key", "value"):
                self.outputs.append(
                    _KVFakeInput(f"present.0.{part}.{slot}", (1, 4, 0, 8))
                )

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, _names, _feed):
        cur = self.script.pop(0)
        logits = np.full((1, 1, 10), -1.0, dtype=np.float32)
        logits[0, 0, cur] = 1.0
        return [logits] + [
            np.zeros((1, 4, 0, 8), dtype=np.float32)
            if ".encoder." in out.name
            else np.zeros((1, 4, 2, 8), dtype=np.float32)
            for out in self.outputs[1:]
        ]


def _loop_engine(
    max_new_tokens: int, script: list[int]
) -> WhisperTranscriber:
    """A real WhisperTranscriber instance (bypassing the session
    build) with fake encoder/decoder sessions and the stub tokenizer."""
    engine = WhisperTranscriber.__new__(WhisperTranscriber)
    engine._tok = _StubTokenizer()
    engine._enc = _StubEncoder()
    engine._enc_in = "mel"
    engine._enc_out = "last_hidden_state"
    engine.sample_rate = 16000
    engine.n_mels = 80
    engine.n_fft = 400
    engine.hop_length = 160
    engine.chunk_frames = 3000
    engine.max_new_tokens = max_new_tokens
    engine.default_language = "en"
    engine._prompt_cap = 223
    engine._dec = _FakeDecoderSession(script)
    engine._dec_outs = [o.name for o in engine._dec.get_outputs()]
    return engine


def _wav(seconds: float) -> bytes:
    import soundfile as sf  # the importorskip above gates the extra

    sr = 16000
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.05 * np.sin(2 * np.pi * 220.0 * t), sr, format="WAV")
    return buf.getvalue()


def test_the_budget_counts_generated_rows_not_prompt_rows():
    """prompt rows and generated rows share the position table: the
    generated budget is max_new_tokens - len(prompt). With a 10-token
    prompt and a recipe budget of 20, exactly 10 rows generate."""
    engine = _loop_engine(20, [6] * 30)
    tokens, _loop_fired = engine._decode_chunk(
        np.zeros((1, 3000, 512), dtype=np.float32),
        [1, 2, 9, 3, 4] * 2,
    )
    assert len(tokens) == 10
    assert all(t == 6 for t in tokens)


def test_eot_still_ends_the_decode_inside_the_budget():
    engine = _loop_engine(20, [6, 5])
    tokens, _loop_fired = engine._decode_chunk(
        np.zeros((1, 3000, 512), dtype=np.float32),
        [9] * 3,
    )
    assert tokens == [6, 5]


def test_the_repeat_guard_forces_eot_before_the_budget():
    engine = _loop_engine(448, [6] * 30)
    tokens, loop_fired = engine._decode_chunk(
        np.zeros((1, 3000, 512), dtype=np.float32),
        [9] * 3,
    )
    # the six-token tail seen three times (18 rows) then the forced
    # eot -- not a budget death and not a 445-row marathon.
    assert loop_fired is True
    assert tokens[-1] == _EOT
    assert len(tokens) == 19


def test_a_decoder_refusal_degrades_with_a_note():
    def boom(_hidden, _prompt):
        raise RuntimeError("reshape died")

    engine = _FlakyTranscriber(
        [lambda h, p: ([3, _EOT], False), boom,
         lambda h, p: ([4, _EOT], False)]
    )
    text, lang, _duration, note = engine.transcribe(_wav(65))
    assert lang == "en"
    assert text  # chunks 1 + 3 decoded; chunk 2 contributed nothing
    assert note is not None
    assert "chunk 2/3 failed" in note
    assert "RuntimeError" in note


def test_a_typed_request_error_fails_loud():
    def refused(_hidden, _prompt):
        raise LLMKitRequestError("bad caller input")

    engine = _FlakyTranscriber(
        [lambda h, p: ([7, _EOT], False), refused,
         lambda h, p: ([8, _EOT], False)]
    )
    with pytest.raises(LLMKitRequestError):
        engine.transcribe(_wav(65))


def test_a_guarded_loop_is_named_in_the_note():
    engine = _FlakyTranscriber([
        lambda h, p: ([7, _EOT], False),
        lambda h, p: ([10, 11, 12, 13, 14, 15] * 3 + [_EOT], True),
        lambda h, p: ([8, _EOT], False),
    ])
    _text, _lang, _duration, note = engine.transcribe(_wav(65))
    assert note is not None
    assert "artifact loop" in note


def test_the_recipe_budget_must_exceed_the_continuation_cap():
    """Data face of the build-time pin: every transcription recipe's
    generation budget exceeds the continuation prompt's ceiling (the
    223-token cap + 1 + 4 base tokens = 228 rows), or the engine
    refuses at construction."""
    recipes = json.loads(
        (Path(__file__).parents[1]
         / "src" / "llmkit" / "data" / "onnx_models.json").read_text()
    )

    def walk(node):
        if isinstance(node, dict):
            if node.get("task") == "transcription":
                yield node["task_config"]["max_new_tokens"]
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for item in node:
                yield from walk(item)

    budgets = list(walk(recipes))
    assert budgets, "no transcription recipes found"
    assert all(b > 228 for b in budgets)


class _FlakyTranscriber(WhisperTranscriber):
    """Scripted _decode_chunk faces for the degrade tests: entries are
    (tokens, loop_fired) callables or exceptions to raise, consumed
    one per chunk."""

    def __init__(self, script: list) -> None:
        engine = _loop_engine(448, [])
        self.__dict__.update(engine.__dict__)
        self._script = list(script)
        self._calls = 0

    def _decode_chunk(self, hidden, prompt):
        step = self._script[self._calls]
        self._calls += 1
        return step(hidden, prompt)


def test_a_programmer_error_escalates_beyond_the_degrade():
    def bug(_hidden, _prompt):
        raise AttributeError("oops")

    engine = _FlakyTranscriber(
        [lambda h, p: ([9, _EOT], False), bug,
         lambda h, p: ([11, _EOT], False)]
    )
    with pytest.raises(AttributeError):
        engine.transcribe(_wav(65))


def test_consecutive_failed_chunks_number_distinctly():
    def boom(_hidden, _prompt):
        raise RuntimeError("reshape died")

    engine = _FlakyTranscriber(
        [boom, boom, lambda h, p: ([4, _EOT], False)]
    )
    text, lang, _duration, note = engine.transcribe(_wav(65))
    assert lang == "en"
    assert text == "4"  # chunk 3 decoded; chunks 1 + 2 contributed nothing
    assert note is not None
    # The note numbers chunks BY SEEK POSITION: two consecutive
    # refusals can never both read "chunk 1".
    assert "chunk 1/3 failed" in note
    assert "chunk 2/3 failed" in note


def test_degraded_then_loop_guard_chunk_both_number_by_seek_position():
    """Both degrade notes compute the chunk index once per iteration
    (seek // chunk_frames + 1): a loop-guard note after a degraded
    chunk names the chunk the decoder actually ran, not the decode's
    text count (the two counters diverged after a degraded chunk).
    Pre-cure, this guard note read "chunk 1/3"."""

    def boom(_hidden, _prompt):
        raise RuntimeError("reshape died")

    engine = _FlakyTranscriber(
        [boom,
         lambda h, p: ([9, _EOT], True),
         lambda h, p: ([11, _EOT], False)]
    )
    text, lang, _duration, note = engine.transcribe(_wav(65))
    assert lang == "en"
    assert text == "9 11"
    assert note is not None
    assert "chunk 1/3 failed" in note
    # The guard note rides the seek position; the old law (text count)
    # named chunk 1 here.
    assert "chunk 2/3 decode ended early" in note
    assert "chunk 1/3 decode ended early" not in note
