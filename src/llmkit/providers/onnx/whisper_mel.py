"""Hand-rolled Whisper log-mel spectrogram (numpy/scipy; no torch).

Transcription task. The mel parameters are DATA
(``task_config.mel`` in onnx_models.json) -- this module is the generic
transform code that reads them. The filterbank ships as bundled data
(``llmkit/data/mel_filters.npz``, keys ``mel_80`` / ``mel_128`` --
bit-equal to openai-whisper's own asset).

The algorithm reproduces ``openai-whisper.audio.log_mel_spectrogram``
exactly (mean diff ~5e-4, max ~2e-2 -- the
numpy-vs-torch FFT path; the end-to-end decoded-text golden test is
the real acceptance criterion):

1. reflect-pad n_fft//2 each side (center=True; the reference's
   center padding is REFLECT: max diff 1.8e-2 vs 5.6e-1 for zero-pad)
2. frame at hop_length, window with hann(periodic=False) (= torch
   ``hann_window(periodic=False)``, maxdiff 1.9e-07)
3. rfft, power |.|^2, transpose to freq x time
4. DROP THE LAST TIME FRAME (the torch ``stft[..., :-1]`` equivalent
   -- a TIME frame, not a frequency bin)
5. mel filterbank @ magnitudes
6. log10(clip(x, 1e-10)); max(x, x.max()-8); (x+4)/4; float32

The public surface is intentionally small: :func:`log_mel` (full audio
-> mel, padded like the reference for chunked decoding -- streamed in
bounded STFT blocks, block-invariant numerics) and
:func:`log_mel_segment` (raw frames, no right pad) plus
:func:`pad_or_trim_frames` (frames axis, the reference's shape contract).

Provenance: the algorithm reproduces the reference implementation in openai/whisper (MIT License,
Copyright (c) 2022 OpenAI), and data/mel_filters.npz is a copy of that project's mel filterbank asset.
See NOTICE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llmkit.errors import LLMKitConfigurationError

_DEP_HINT = "the onnx transcription path requires numpy+scipy (pip install llmkit[whisper])"


_MEL_CACHE: dict[tuple[float, int], np.ndarray] = {}


def clear_caches() -> None:
    """Empty the module's mel filterbank cache.

    Process-global module state keyed by (asset mtime, n_mels):
    entries re-load lazily on the next transcription call. A
    provider close() never clears it -- the cache is shared by
    every live instance and a teardown must not drop another
    instance's warm state.
    """
    _MEL_CACHE.clear()


def _mel_fb(n_mels: int) -> np.ndarray:
    """The bundled Whisper mel filterbank for *n_mels* (80 or 128).

    One asset serves many calls during a transcription session: the
    parsed array is cached keyed by the file's mtime and ``n_mels`` —
    a swapped asset re-parses (the mtime rides the key, so file-face
    monkeypatches are honored), and load failures are NEVER cached (a
    missing file or an unknown ``n_mels`` re-raises its typed
    configuration error on every call)."""
    from numpy import load  # noqa: PLC0415

    path = (
        Path(__file__).resolve().parent.parent.parent
        / "data" / "mel_filters.npz"
    )
    if not path.is_file():  # pragma: no cover -- install integrity
        raise LLMKitConfigurationError(
            f"mel filterbank data file missing: {path} (bundled with llmkit)"
        )
    cache_key = (path.stat().st_mtime, n_mels)
    hit = _MEL_CACHE.get(cache_key)
    if hit is not None:
        return hit
    with load(path) as f:
        key = f"mel_{n_mels}"
        if key not in f.files:
            raise LLMKitConfigurationError(
                f"no mel filterbank for n_mels={n_mels} in {path.name} "
                f"(keys: {f.files})"
            )
        arr = np.asarray(f[key], dtype=np.float32)
    _MEL_CACHE[cache_key] = arr
    return arr


def log_mel_segment(
    audio: np.ndarray, *, n_mels: int, n_fft: int, hop_length: int
) -> np.ndarray:
    """Log-mel over RAW samples with NO right padding.

    Returns ``[n_mels, T]`` float32 where T = frames(audio). This is
    the per-chunk transform: the caller slices/pads frames between
    chunks (see :func:`log_mel`, :func:`pad_or_trim`). Streamed in
    bounded STFT blocks (the pre-streaming whole-matrix build lives
    as the parity oracle at ``tests/_whisper_mel_reference.py``; the
    values agree to float64 summation-order precision, ~1e-15).
    """
    x = np.asarray(audio, dtype=np.float32).ravel()
    pad = n_fft // 2
    # center=True with REFLECT padding (see module docstring)
    xp = np.pad(x, (pad, pad), mode="reflect")
    return _log_mel_center_padded(
        xp, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)


def pad_or_trim_frames(mel: np.ndarray, length: int) -> np.ndarray:
    """Pad-or-trim a mel ``[n_mels, T]`` to ``[n_mels, length]`` on the
    TIME axis -- the reference ``pad_or_trim`` shape contract."""
    t = mel.shape[1]
    if t > length:
        return mel[:, :length]
    if t < length:
        return np.pad(mel, ((0, 0), (0, length - t)))
    return mel


#: Frames per streamed STFT block: the block's frames matrix and
#: spectrum stay small no matter how long the audio runs. Block results
#: are row-independent, so the block size cannot change the numbers
#: (the parity pin enforces that bit for bit).
_STFT_BLOCK_FRAMES = 4096


def _log_mel_center_padded(
    xp: np.ndarray, *, n_mels: int, n_fft: int, hop_length: int,
    _stft_block_frames: "int | None" = None,
) -> np.ndarray:
    """Log-mel over ALREADY center-padded samples (float32, 1-D,
    reflect-padded ``n_fft // 2`` each side), streamed.

    The frames ride a sliding view (no index matrix, no frames
    copy); the STFT + mel projection run in bounded blocks into the
    ``[n_mels, T]`` accumulator while the log-normalization max is
    tracked; the global log/clamp/normalize applies in a second
    pass. Numerics: the projection's only summation axis is the
    fixed freq-bin extent, identical for every element in every
    block, so block boundaries cannot drift values. The pre-streaming
    whole-matrix build groups the same sums by matrix shape, so it
    differs by a float64 summation-order effect (~1e-15; the parity
    pins carry both faces against the preserved oracle).
    """
    try:
        from scipy.signal import get_window  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover -- depends on install
        raise LLMKitConfigurationError(_DEP_HINT) from e

    xp = np.asarray(xp, dtype=np.float32)
    n = 1 + (len(xp) - n_fft) // hop_length
    if n - 1 < 1:
        raise ValueError(
            f"audio too short to produce any mel frame (the last STFT "
            f"frame is dropped): {len(xp)} padded samples at "
            f"n_fft={n_fft}, hop={hop_length}")
    frames = np.lib.stride_tricks.sliding_window_view(
        xp, n_fft)[::hop_length][:n]
    window = get_window("hann", n_fft, fftbins=False).astype(np.float32)
    block_frames = _stft_block_frames or _STFT_BLOCK_FRAMES
    if block_frames < 1:
        raise ValueError(
            f"STFT block size must be >= 1, got {block_frames}")
    mel = np.empty((n_mels, n), dtype=np.float64)
    for start in range(0, n, block_frames):
        stop = min(start + block_frames, n)
        spec = np.fft.rfft(frames[start:stop] * window, axis=1)
        mel[:, start:stop] = np.einsum(
            "mf,tf->mt", _mel_fb(n_mels), (np.abs(spec) ** 2),
            optimize=False)
    # Clip and log10 are monotone, so the normalization max is the
    # log of the clipped accumulator max -- read over the KEPT
    # columns (the dropped last time frame never feeds the output).
    peak = float(np.log10(np.clip(mel[:, :-1].max(), 1e-10, None)))
    out = np.empty((n_mels, n - 1), dtype=np.float32)
    for start in range(0, n - 1, block_frames):
        stop = min(start + block_frames, n - 1)
        log_spec = np.log10(np.clip(mel[:, start:stop], 1e-10, None))
        log_spec = np.maximum(log_spec, peak - 8.0)
        out[:, start:stop] = (log_spec + 4.0) / 4.0
    return out


def log_mel(
    audio: np.ndarray,
    *,
    n_mels: int,
    n_fft: int,
    hop_length: int,
    chunk_frames: int,
) -> np.ndarray:
    """Full-audio mel with the reference's exact right padding,
    streamed (the pre-streaming whole-matrix build lives as the
    parity oracle at ``tests/_whisper_mel_reference.py``).

    The reference computes ``log_mel_spectrogram(audio, padding=
    N_SAMPLES)`` -- i.e. it ALWAYS appends exactly one chunk's worth
    (``chunk_frames * hop_length`` samples = 30s for Whisper) of
    zero pad to the raw sample stream before the STFT. The caller
    then iterates ``content_frames = mel.shape[-1] - chunk_frames``
    in ``chunk_frames`` steps, pad_or_trimming each chunk. Verified
    frame counts match the reference exactly (35s audio -> 6500
    frames -> content_frames 3500).
    """
    x = np.asarray(audio, dtype=np.float32).ravel()
    x = np.pad(x, (0, chunk_frames * hop_length))
    return log_mel_segment(x, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
