"""Log-mel spectrogram (numpy/scipy; no torch) -- the whole-matrix build.

Oracle for the streaming parity pins: log_mel over padded samples in
one full gather-index matrix build. The streaming module's law is
that its block build lands exactly here, value for value.

The algorithm reproduces ``openai-whisper.audio.log_mel_spectrogram``
exactly (mean diff ~5e-4, max ~2e-2 -- the numpy-vs-torch FFT path):

1. reflect-pad n_fft//2 each side (center=True)
2. frame at hop_length, window with hann(periodic=False)
3. rfft, power |.|^2, transpose to freq x time
4. DROP THE LAST TIME FRAME (torch ``stft[..., :-1]``)
5. mel filterbank @ magnitudes
6. log10(clip(x, 1e-10)); max(x, x.max()-8); (x+4)/4; float32

Provenance: the algorithm reproduces the reference implementation in
openai/whisper (MIT License, Copyright (c) 2022 OpenAI). See NOTICE.
"""

from __future__ import annotations

import numpy as np

from llmkit.errors import LLMKitConfigurationError

_DEP_HINT = "the onnx transcription path requires numpy+scipy (pip install llmkit[whisper])"


def _mel_fb(n_mels: int) -> np.ndarray:
    """The bundled Whisper mel filterbank -- the src module's loader
    (one home; the oracle carries no path or cache of its own)."""
    from llmkit.providers.onnx.whisper_mel import _mel_fb as _src_fb

    return _src_fb(n_mels)


def log_mel_segment(
    audio: np.ndarray, *, n_mels: int, n_fft: int, hop_length: int
) -> np.ndarray:
    """Log-mel over RAW samples with NO right padding (whole matrix)."""
    try:
        from scipy.signal import get_window  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover -- depends on install
        raise LLMKitConfigurationError(_DEP_HINT) from e

    x = np.asarray(audio, dtype=np.float32).ravel()
    pad = n_fft // 2
    # center=True with REFLECT padding (see module docstring)
    x = np.pad(x, (pad, pad), mode="reflect")
    n = 1 + (len(x) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + (np.arange(n) * hop_length)[:, None]
    frames = x[idx].astype(np.float32)
    window = get_window("hann", n_fft, fftbins=False).astype(np.float32)
    spec = np.fft.rfft(frames * window, n=n_fft, axis=1)
    mag = (np.abs(spec) ** 2).T  # [freq bins, time frames]
    mag = mag[:, :-1]  # drop the LAST TIME frame (stft[..., :-1])
    mel = _mel_fb(n_mels) @ mag
    log_spec = np.log10(np.clip(mel, 1e-10, None))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    out = np.asarray(((log_spec + 4.0) / 4.0), dtype=np.float32)
    return out
