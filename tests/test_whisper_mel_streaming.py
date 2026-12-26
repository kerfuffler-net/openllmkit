"""The streamed mel build: block-invariant numerics.

``log_mel`` streams the STFT + mel projection in bounded blocks over a
sliding view. The pins carry two parity faces: each block element's
projection sum rides the fixed freq-bin extent, so the streamed build
is bit-equal to the unblocked build at any block size; and against the
pre-streaming whole-matrix build (``tests/_whisper_mel_reference.py``,
preserved verbatim) the values agree to within a float32 rounding step
(BLAS groups the same sums by matrix shape).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy.signal")
pytest.importorskip("numpy")

import llmkit.providers.onnx.whisper_mel as wm  # noqa: E402
from llmkit.providers.onnx.whisper_mel import (  # noqa: E402
    log_mel,
    log_mel_segment,
)

_spec = importlib.util.spec_from_file_location(
    "_whisper_mel_reference",
    Path(__file__).resolve().parent / "_whisper_mel_reference.py")
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)

_N_MELS = 80
_N_FFT = 400
_HOP = 160
_CHUNK_FRAMES = 3000


def _signal(samples: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(samples) * 0.05).astype(np.float32)


def _padded_center(audio: np.ndarray) -> np.ndarray:
    # log_mel's exact padding: one chunk of right zero-pad, then the
    # reflect center-pad.
    pad = _N_FFT // 2
    x = np.pad(np.asarray(audio, dtype=np.float32).ravel(),
               (0, _CHUNK_FRAMES * _HOP))
    return np.pad(x, (pad, pad), mode="reflect")


def test_streamed_build_is_bit_equal_at_any_block_size():
    # ~45 s of audio: ~7.4k frames, more than one STFT block. The
    # per-element projection sum rides the fixed freq-bin extent, so
    # block size cannot move a value.
    audio = _signal(16_000 * 45)
    xp = _padded_center(audio)
    frames = 1 + (len(xp) - _N_FFT) // _HOP
    assert frames > wm._STFT_BLOCK_FRAMES
    streamed = log_mel(
        audio, n_mels=_N_MELS, n_fft=_N_FFT,
        hop_length=_HOP, chunk_frames=_CHUNK_FRAMES)
    unblocked = wm._log_mel_center_padded(
        xp, n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP,
        _stft_block_frames=10**9)
    assert unblocked.shape == streamed.shape == (_N_MELS, frames - 1)
    assert streamed.dtype == np.float32
    assert np.array_equal(streamed, unblocked)


def test_last_block_holding_one_frame_matches_the_wide_arm():
    # n == 4097: the last block holds exactly ONE frame -- the dropped
    # one -- so the peak loop skips it whole. The wide-block arm's
    # kept-slice proves the identical peak law (bit-equal, exactly).
    audio = _signal(175_360)
    xp = _padded_center(audio)
    assert 1 + (len(xp) - _N_FFT) // _HOP == 4097
    streamed = wm._log_mel_center_padded(
        xp, n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP)
    wide = wm._log_mel_center_padded(
        xp, n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP,
        _stft_block_frames=10**9)
    assert np.array_equal(streamed, wide)


def test_streamed_matches_the_pre_streaming_build():
    # The pre-streaming whole-matrix build (the oracle module): BLAS
    # groups its sums by matrix shape, so the values agree to within
    # a float32 rounding step, not bit-for-bit.
    audio = _signal(16_000 * 45)
    oracle = _ref.log_mel_segment(
        np.pad(audio, (0, _CHUNK_FRAMES * _HOP)),
        n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP)
    streamed = log_mel(
        audio, n_mels=_N_MELS, n_fft=_N_FFT,
        hop_length=_HOP, chunk_frames=_CHUNK_FRAMES)
    assert streamed.shape == oracle.shape
    diff = np.abs(streamed.astype(np.float64) - oracle.astype(np.float64))
    # The output is float32: the dgemm-vs-einsum summation order can
    # round adjacent float64 values to adjacent float32 values (one
    # output ULP, ~1.2e-7 at magnitude 1). The exact-reproduction law
    # rides the block-invariance pin above; this pin bounds the ULP
    # face.
    assert float(diff.max()) <= 5e-7
    assert float(np.mean(diff)) <= 1e-7


def test_block_seams_never_move_a_value():
    # The seam is FRAME-indexed: moving it means varying the block
    # size (4093 vs the default 4096 puts a seam between different
    # frames). Block invariance rides bit-equal; the oracle
    # comparison stays the numeric face.
    audio = _signal(16_000 * 45)
    xp = _padded_center(audio)
    streamed_default = wm._log_mel_center_padded(
        xp, n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP)
    streamed_shifted_seam = wm._log_mel_center_padded(
        xp, n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP,
        _stft_block_frames=4093)
    assert np.array_equal(streamed_default, streamed_shifted_seam)
    # The oracle face rides the float32-ULP bound (see the
    # pre-streaming row above).
    oracle = _ref.log_mel_segment(
        np.pad(audio, (0, _CHUNK_FRAMES * _HOP)),
        n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP)
    assert np.allclose(streamed_default, oracle, rtol=0, atol=5e-7)


def test_frame_counts_ride_the_reference_contract():
    # 35 s -> 6500 frames -> content_frames 3500 (the documented law).
    audio = _signal(16_000 * 35)
    mel = log_mel(
        audio, n_mels=_N_MELS, n_fft=_N_FFT,
        hop_length=_HOP, chunk_frames=_CHUNK_FRAMES)
    assert mel.shape[-1] == 6500
    assert mel.shape[-1] - _CHUNK_FRAMES == 3500


def test_too_short_audio_refuses_loud():
    # The per-chunk door: a padded input too short for the frame law
    # refuses with the typed shape error. log_mel's own chunk-pad
    # makes that length unreachable there -- the pad is the contract
    # on the full-audio face.
    with pytest.raises(ValueError, match="too short"):
        log_mel_segment(
            _signal(_HOP - 1), n_mels=_N_MELS, n_fft=_N_FFT, hop_length=_HOP)
