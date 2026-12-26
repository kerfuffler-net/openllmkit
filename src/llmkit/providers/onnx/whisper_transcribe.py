"""Whisper greedy transcription engine (encoder + merged-decoder loop).

Transcription task. Written once, model-agnostic; the
model's file paths, mel params, and limits are DATA (``task_config``
in onnx_models.json). Greedy only -- no beam search, no timestamps,
no no-speech probability (all out of v2 scope; the loop is shaped so
they could slot in later without breaking the data contract).

The decode contract is locked against the installed openai-whisper
reference (all verified against it):

- language detection: once per file, OUTSIDE the decode loop -- one
  encoder pass over the first ``chunk_frames`` mel columns, one
  single-token (``[[sot]]``) decoder prefill, ``logits[:, 0]`` with
  every non-language token masked to -inf, argmax. A forced
  ``language`` skips detection entirely.
- prompt: ``[sot, lang, transcribe, notimestamps]`` (the reference's
  ``sot_sequence_including_notimestamps``).
- continuation (chunk 2+): ``[sot_prev] + all_text_tokens[-223:] +
  prompt`` -- the reference's ``condition_on_previous_text`` default
  (ON) via ``_get_initial_tokens``; ``all_tokens`` accumulates
  decoded text tokens (``t < eot``) per chunk.
- suppression every step: the 88-token suppress set (non_speech +
  sot/translate/transcribe/sot_lm/sot_prev/nocaptions); plus
  SuppressBlank at the first generated step only (blank + eot ->
  -inf). No timestamp rules.
- greedy argmax; stop on eot, the generated budget
  (``max_new_tokens`` minus the prompt length -- the prompt rows and
  the generated tokens ride the same position table), or the repeat
  guard (a 6-token tail n-gram seen 3 times forces eot: a
  hallucination loop never reaches eot on its own).
- per-chunk degrade: a chunk that cannot decode leaves
  ``transcribe`` returning the chunks decoded so far with a ``note``
  naming the failed chunk + reason; typed caller/install refusals
  fail loud.

Audio decode: soundfile (16 kHz mono float32); other rates are
resampled via scipy.signal.resample_poly, fail-loud on undecodable
bytes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from llmkit.providers.onnx.embed_io import ORT_EXECUTION_PROVIDERS
from llmkit.providers.onnx.whisper_kv_cache import WhisperKVCache
from llmkit.providers.onnx.whisper_mel import (
    log_mel,
    pad_or_trim_frames,
)
from llmkit.providers.onnx.whisper_tokenizer import WhisperTokenizer

_DEP_HINT = (
    "the onnx transcription path requires soundfile + scipy + numpy "
    "(pip install llmkit[whisper])"
)


def load_audio(audio: bytes, *, sample_rate: int) -> np.ndarray:
    """Decode audio bytes to mono float32 at *sample_rate*.

    Fail-loud on undecodable bytes (caller's data problem, not a
    transient one): the error names the decode failure.
    """
    import io  # noqa: PLC0415

    try:
        import soundfile as sf  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover -- depends on install
        from llmkit.errors import LLMKitConfigurationError

        raise LLMKitConfigurationError(_DEP_HINT) from e
    try:
        data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    except Exception as e:
        # Undecodable audio is a per-call input face: typed per the
        # taxonomy (bare ValueError escaped the hierarchy).
        from llmkit.errors import LLMKitRequestError

        raise LLMKitRequestError(f"could not decode audio bytes: {e}") from e
    # mono: average channels
    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]
    if sr != sample_rate:
        try:
            from scipy.signal import resample_poly  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover -- depends on install
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(_DEP_HINT) from e
        from math import gcd  # noqa: PLC0415

        g = gcd(int(sr), int(sample_rate))
        data = resample_poly(data, sample_rate // g, sr // g).astype(np.float32)
    return np.asarray(data, dtype=np.float32)


class WhisperTranscriber:
    """One model's encoder + decoder sessions and the greedy loop.

    Constructed by the provider at session build (lazy, behind the
    provider lock); holds two onnxruntime sessions + the tokenizer.
    ``transcribe`` itself is per-call stateless (the KV-cache manager
    is constructed per chunk).
    """

    def __init__(
        self,
        *,
        encoder_path: str,
        decoder_path: str,
        tokenizer_path: str,
        config: dict[str, Any],
    ) -> None:
        import os  # noqa: PLC0415

        try:
            import onnxruntime as ort  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover -- depends on install
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(
                "the onnx transcription path requires onnxruntime "
                "(pip install llmkit[whisper])"
            ) from e
        for path in (encoder_path, decoder_path, tokenizer_path):
            if not os.path.exists(path):
                raise LLMKitConfigurationError(
                    f"whisper model file not found: {path} "
                    f"(every task_config-referenced file must exist)"
                )
        sess_opts = ort.SessionOptions()
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 2
        try:
            self._enc = ort.InferenceSession(
                str(encoder_path), sess_options=sess_opts,
                providers=ORT_EXECUTION_PROVIDERS,
            )
            self._dec = ort.InferenceSession(
                str(decoder_path), sess_options=sess_opts,
                providers=ORT_EXECUTION_PROVIDERS,
            )
        except Exception as e:
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(
                f"whisper session build failed ({type(e).__name__}): {e}"
            ) from e
        # Fail loud at build on a non-conforming decoder graph (the
        # KV-cache manager asserts the past_key_values convention).
        WhisperKVCache(self._dec)
        self._tok = WhisperTokenizer(tokenizer_path)
        try:
            mel_cfg = config["mel"]
            from llmkit.errors import LLMKitConfigurationError

            # bool is an int subclass: JSON true/false in these
            # config counts would ride the int() casts as 1/0
            # (a broken spectrogram) -- refuse typed.
            for _key in ("n_mels", "n_fft", "hop_length", "sample_rate"):
                _v = mel_cfg[_key]
                if isinstance(_v, bool):
                    raise LLMKitConfigurationError(
                        f"whisper task_config mel.{_key} is a JSON "
                        f"boolean; declare an integer count")
            if isinstance(config["max_new_tokens"], bool):
                raise LLMKitConfigurationError(
                    "whisper task_config max_new_tokens is a JSON "
                    "boolean; declare an integer count")
            self.n_mels = int(mel_cfg["n_mels"])
            self.n_fft = int(mel_cfg["n_fft"])
            self.hop_length = int(mel_cfg["hop_length"])
            self.sample_rate = int(mel_cfg["sample_rate"])
            self.max_new_tokens = int(config["max_new_tokens"])
            # Mel arithmetic divides by hop_length and scales every
            # window by these counts: a zero or negative refuses at
            # build instead of crashing (ZeroDivisionError) or
            # mangling the spectrogram at first decode.
            for _name, _val in (
                ("n_mels", self.n_mels),
                ("n_fft", self.n_fft),
                ("hop_length", self.hop_length),
                ("sample_rate", self.sample_rate),
                ("duration", int(mel_cfg["duration"])),
            ):
                if _val <= 0:
                    raise LLMKitConfigurationError(
                        f"whisper task_config mel.{_name} must be "
                        f"positive, got {_val}")
            self.chunk_frames = (
                int(mel_cfg["duration"]) * self.sample_rate
                // self.hop_length)
        except KeyError as e:
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(
                f"whisper task_config is missing key {e} "
                "(the mel/limits block is a required install face)"
            ) from e
        except (ValueError, TypeError) as e:
            # A non-integer config value ("30.0", a list) rides the
            # int() casts: the same data-shape face, typed exactly
            # like the bool and missing-key faces above.
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(
                f"whisper task_config value is not an integer: {e} "
                "(declare integer counts)"
            ) from e
        self.default_language: str | None = config.get("default_language")
        # the reference's continuation cap: n_text_ctx//2 - 1 (448 -> 223)
        self._prompt_cap = 223
        # The generated budget rides the same position table as the
        # prompt, and the continuation prompt's ceiling is sot_prev +
        # the cap + the 4-token base prompt: the recipe budget must
        # leave at least one generated row on every chunk.
        from llmkit.errors import LLMKitConfigurationError

        if self.max_new_tokens <= self._prompt_cap + 5:
            raise LLMKitConfigurationError(
                f"whisper task_config max_new_tokens ({self.max_new_tokens}) "
                f"must exceed the continuation prompt ceiling "
                f"({self._prompt_cap} + 1 + 4 = {self._prompt_cap + 5})"
            )
        # encoder input/output names, read from the graph (no hard-coding)
        self._enc_in = self._enc.get_inputs()[0].name
        enc_outs = [o.name for o in self._enc.get_outputs()]
        self._enc_out = enc_outs[0]  # last_hidden_state is output 0
        self._dec_outs = [o.name for o in self._dec.get_outputs()]

    # ------------------------------------------------------------------
    # Language detection (once per file, outside the decode loop)
    # ------------------------------------------------------------------

    def detect_language(self, mel: np.ndarray) -> str:
        """Argmax over the language tokens on a ``[[sot]]`` pass over
        the first chunk of mel. Returns the language CODE."""
        segment = pad_or_trim_frames(mel, self.chunk_frames)
        hidden = self._enc.run(
            [self._enc_out], {self._enc_in: segment[None].astype(np.float32)}
        )[0]
        kv = WhisperKVCache(self._dec)
        kv.empty()
        feed = kv.feed_dict(
            input_ids=np.array([[self._tok.sot]], dtype=np.int64),
            encoder_hidden_states=hidden,
            use_cache_branch=False,
        )
        outs = dict(
            zip(self._dec_outs, self._dec.run(None, feed))
        )
        logits = np.asarray(outs["logits"], dtype=np.float32)[0, 0]
        # mask every non-language token to -inf (reference detect_language)
        mask = np.full(logits.shape, -np.inf, dtype=np.float32)
        lang_ids = np.fromiter(
            self._tok.language_token_by_code.values(), dtype=np.int64
        )
        mask[lang_ids] = 0.0
        scored = logits + mask
        token = int(np.argmax(scored))
        code = self._tok.code_for_token(token)
        if code is None:  # pragma: no cover -- masked argmax is a lang id
            # The masked argmax cannot produce a non-language token;
            # reaching here is a broken tokenizer/install face, typed
            # per the module's configuration-error law.
            from llmkit.errors import LLMKitConfigurationError

            raise LLMKitConfigurationError(
                f"language detection produced non-language token {token}"
            )
        return code

    # ------------------------------------------------------------------
    # The greedy decode loop (one chunk)
    # ------------------------------------------------------------------

    # The repeat guard's window: a tail n-gram seen this many times
    # is a decode loop, not speech.
    _LOOP_NGRAM = 6
    _LOOP_REPEATS = 3

    def _decode_chunk(
        self, hidden: np.ndarray, prompt: list[int]
    ) -> tuple[list[int], bool]:
        """Greedy-decode one chunk. Returns ``(generated token ids,
        loop_fired)`` -- the ids INCLUDING the trailing eot (mirroring
        the reference's token stream; callers filter text tokens with
        ``t < eot``) and whether the repeat guard fired.

        The generated budget is ``max_new_tokens - len(prompt)``: the
        prompt and the generated tokens share the position table, so
        the recipe budget is spent after the prompt occupies its rows.
        The repeat guard forces eot when the tail n-gram repeats
        enough to be a decode loop."""
        kv = WhisperKVCache(self._dec)
        kv.empty()
        suppress = np.asarray(self._tok.suppress_tokens, dtype=np.int64)
        ids = np.asarray([prompt], dtype=np.int64)
        feed = kv.feed_dict(
            input_ids=ids,
            encoder_hidden_states=hidden,
            use_cache_branch=False,
        )
        outs = dict(zip(self._dec_outs, self._dec.run(None, feed)))
        kv.update_from_outputs(outs)
        logits = np.asarray(outs["logits"], dtype=np.float32)[0, -1].copy()
        # SuppressBlank at the first generated step only: blank + eot
        logits[self._tok.blank] = -np.inf
        logits[self._tok.eot] = -np.inf
        logits[suppress] = -np.inf
        tokens: list[int] = []
        loop_fired = False
        cur = int(np.argmax(logits))
        tokens.append(cur)
        # The budget counts GENERATED tokens only: the prompt rows and
        # the generated tokens share the position table, so the recipe
        # budget is spent after the prompt occupies its rows.
        budget = self.max_new_tokens - len(prompt)
        for _ in range(budget - 1):
            if cur == self._tok.eot:
                break
            if self._is_hallucination_loop(tokens):
                cur = self._tok.eot
                tokens.append(cur)
                loop_fired = True
                break
            feed = kv.feed_dict(
                input_ids=np.asarray([[cur]], dtype=np.int64),
                encoder_hidden_states=hidden,
                use_cache_branch=True,
            )
            outs = dict(zip(self._dec_outs, self._dec.run(None, feed)))
            kv.update_from_outputs(outs)
            logits = np.asarray(outs["logits"], dtype=np.float32)[0, -1].copy()
            logits[suppress] = -np.inf
            cur = int(np.argmax(logits))
            tokens.append(cur)
        return tokens, loop_fired

    def _is_hallucination_loop(self, tokens: list[int]) -> bool:
        """True when the generated tail repeats one 6-token n-gram
        three times: a hallucination loop never reaches eot on its
        own."""
        if len(tokens) < self._LOOP_NGRAM * self._LOOP_REPEATS:
            return False
        tail = tuple(tokens[-self._LOOP_NGRAM:])
        count = sum(
            1
            for i in range(len(tokens) - self._LOOP_NGRAM + 1)
            if tuple(tokens[i:i + self._LOOP_NGRAM]) == tail
        )
        return count >= self._LOOP_REPEATS

    # ------------------------------------------------------------------
    # Full-file transcription
    # ------------------------------------------------------------------

    def transcribe(
        self, audio: bytes, *, language: str | None = None
    ) -> tuple[str, str | None, float, str | None]:
        """Audio bytes -> (text, language_code, duration_seconds, note).

        Chunks the mel at ``chunk_frames`` (30s), decodes greedily per
        chunk with the continuation prompt, assembles the text from
        the decoded tokens (filtering special tokens via the
        reference's ``t < eot`` rule), concatenated per chunk.

        ``note`` is None on a full decode. A chunk that cannot decode
        degrades: the returned text carries the chunks decoded so far
        and the note names the failed chunk + reason. Typed caller
        and install refusals still fail loud.
        """
        from llmkit.errors import LLMKitError
        # The boundary net maps the loop-external engine faces (audio
        # decode, mel build, language detection) to the LLMKitError
        # base like embed()'s -- a raw engine escape never crosses to
        # the caller.
        try:
            samples = load_audio(audio, sample_rate=self.sample_rate)
            duration = float(len(samples) / self.sample_rate)
            mel = log_mel(
                samples,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                chunk_frames=self.chunk_frames,
            )
            # language: explicit option > default_language > detect
            lang = language or self.default_language
            if lang is None:
                lang = self.detect_language(mel)
        except LLMKitError:
            raise
        except Exception as e:
            raise LLMKitError(
                f"whisper transcription pre-decode failed "
                f"({type(e).__name__}): {e}"
            ) from e
        lang_tok = self._tok.language_token(lang)
        base_prompt = [
            self._tok.sot, lang_tok, self._tok.transcribe, self._tok.no_timestamps,
        ]
        content_frames = mel.shape[1] - self.chunk_frames
        total_chunks = (
            (content_frames + self.chunk_frames - 1) // self.chunk_frames)
        all_tokens: list[int] = []  # decoded TEXT tokens (< eot), per the ref
        texts: list[str] = []
        notes: list[str] = []
        seek = 0
        while seek < content_frames:
            seg = min(self.chunk_frames, content_frames - seek)
            try:
                chunk_mel = pad_or_trim_frames(
                    mel[:, seek:seek + seg], self.chunk_frames)
                hidden = self._enc.run(
                    [self._enc_out],
                    {self._enc_in: chunk_mel[None].astype(np.float32)},
                )[0]
            except LLMKitError:
                raise
            except Exception as e:
                # A per-chunk encoder failure is engine-shaped (the
                # mel matrix is already built): typed at the boundary,
                # engine-fatal -- the per-chunk degrade stays the
                # decode face's law.
                raise LLMKitError(
                    f"whisper transcription encoder failed on chunk "
                    f"{seek // self.chunk_frames + 1} "
                    f"({type(e).__name__}): {e}"
                ) from e
            # continuation prompt: [sot_prev] + last-223 text tokens + base
            prompt = list(base_prompt)
            if all_tokens:
                carried = all_tokens[-self._prompt_cap:]
                prompt = [self._tok.sot_prev] + carried + prompt
            chunk_idx = seek // self.chunk_frames + 1
            try:
                tokens, loop_fired = self._decode_chunk(hidden, prompt)
            except LLMKitError:
                # Typed faces ride the base: a typed engine fault
                # re-raises, never degrading into a chunk note.
                raise
            except Exception as e:
                if isinstance(
                    e, (ArithmeticError, AssertionError, AttributeError,
                        IndexError, KeyError, MemoryError, NameError,
                        NotImplementedError, RecursionError,
                        StopIteration, TypeError),
                ):
                    # A programmer error inside the loop is not a
                    # degradable chunk face: it surfaces. ValueError
                    # stays degradable on purpose: numpy raises it
                    # for data-shaped decode inputs.
                    raise
                # Per-chunk degrade: a chunk the decoder refuses (a
                # graph/session error) costs its text, not the file --
                # the chunks decoded so far ride the result and the
                # note names the failed chunk + reason.
                detail = f"{type(e).__name__}: {e}"
                if len(detail) > 160:
                    detail = detail[:157] + "..."
                notes.append(
                    f"chunk {chunk_idx}/{total_chunks}"
                    f" failed ({detail})"
                )
                seek += seg
                continue
            if loop_fired:
                notes.append(
                    f"chunk {chunk_idx}/{total_chunks} decode "
                    "ended early: repeated-token artifact loop "
                    "(repeat guard)"
                )
            text_tokens = [t for t in tokens if t < self._tok.eot]
            all_tokens.extend(text_tokens)
            try:
                texts.append(self._tok.decode(text_tokens))
            except LLMKitError:
                raise
            except Exception as e:
                raise LLMKitError(
                    f"whisper transcription decode failed after chunk "
                    f"{chunk_idx} ({type(e).__name__}): {e}"
                ) from e
            seek += seg
        text = " ".join(t.strip() for t in texts if t.strip())
        note = "; ".join(notes) if notes else None
        return text, lang, duration, note