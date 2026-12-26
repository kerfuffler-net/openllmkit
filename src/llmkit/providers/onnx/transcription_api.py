"""The onnx provider's transcription face (Whisper ASR), as a
mixin ``OnnxProvider`` composes.

Option validation and batch semantics ride the sync body; the
async twin hops to a worker thread; the engine lazy-load
(``_transcriber_for``) rides the provider's caches and the
``_resolve_within`` confinement.
"""

from __future__ import annotations

import asyncio

from typing import Any, TYPE_CHECKING

from llmkit.errors import LLMKitConfigurationError, LLMKitError, LLMKitRequestError
from llmkit.providers.onnx.embed_io import _require_rel_cfg
from llmkit.providers.onnx.provider_host import ProviderHost

if TYPE_CHECKING:
    from llmkit.types import TranscriptionResult


class OnnxTranscriptionApi(ProviderHost):
    # ------------------------------------------------------------------
    # transcribe: the transcription task
    # ------------------------------------------------------------------

    def transcribe(
        self,
        model: str,
        audio: bytes | list[bytes],
        *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Audio bytes -> TranscriptionResult.

        ``model`` must map to a ``task: "transcription"`` entry in
        onnx_models.json (``task_config`` names the encoder/decoder/
        tokenizer files under ``<model_dir>/<model-id>/``). Batch
        semantics mirror embed_images: one input = one result, list
        in/list out.

        ``options``: ``language`` (str | None) overrides the entry's
        ``default_language``. Unknown options raise (fail-closed) --
        notably ``temperature`` is rejected: greedy is the only
        decoding mode.
        """
        from llmkit.types import TranscriptionResult

        # The options door rides the dict-shape face: a list/int
        # would break the reads below (set() on an int is a bare
        # TypeError; a list carries no .get) -- the caller-input face
        # is typed at the boundary like every other input face.
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"transcribe() options must be a dict, got "
                f"{type(options).__name__}")
        opts = options or {}
        allowed = {"language"}
        bad = sorted(str(k) for k in set(opts) - allowed)
        if bad:
            raise LLMKitRequestError(
                f"transcribe() got unknown option(s) {bad}; accepted: "
                f"{sorted(allowed)} (greedy decoding only -- temperature "
                f"is not a knob)"
            )
        language = opts.get("language")
        if language is not None and not isinstance(language, str):
            raise LLMKitRequestError(
                f"transcribe() language option must be a str, got "
                f"{type(language).__name__}"
            )

        single = isinstance(audio, (bytes, bytearray))
        try:
            batch: list[Any] = [audio] if single else list(audio)
        except TypeError as e:
            # A non-iterable non-bytes input (an int, None) would
            # escape the error hierarchy as a bare TypeError at the
            # list() call; a str batch still rides the item-bytes rule
            # below (its items are not bytes).
            raise LLMKitRequestError(
                f"transcribe() audio must be bytes or a batch of "
                f"bytes, got {type(audio).__name__}") from e
        for i, item in enumerate(batch):
            if not isinstance(item, (bytes, bytearray)):
                raise LLMKitRequestError(
                    f"transcribe() input {i} is {type(item).__name__}, "
                    f"expected bytes (raw audio)"
                )
        # Caller-input validation owns the door: the engine build
        # (config-dependent, possibly session-opening) only runs once
        # the audio batch is typed.
        engine = self._transcriber_for(model)
        results: list[TranscriptionResult] = []
        for item in batch:
            try:
                raw = engine.transcribe(
                    item if isinstance(item, bytes) else bytes(item),
                    language=language,
                )
            except LLMKitError:
                raise
            except Exception as e:
                # The engine call's typed net: a raw engine escape never
                # crosses to the caller (the unpack's try carries its
                # own tuple-shape face).
                raise LLMKitError(
                    f"transcribe() engine call failed "
                    f"({type(e).__name__}): {e}"
                ) from e
            # The engine's (text, language, duration, note) return is
            # a POSITIONAL tuple: this unpack binds by position; only
            # the TranscriptionResult construction below binds by
            # keyword. A non-4-tuple return refuses here, typed,
            # naming the four fields the engine owes.
            try:
                text, lang, duration, note = raw
            except (TypeError, ValueError) as e:
                raise LLMKitRequestError(
                    f"transcribe() engine tuple malformed (expected "
                    f"text, language, duration, note): {e}"
                ) from e
            results.append(
                TranscriptionResult(
                    text=text, language=lang,
                    duration=duration, note=note,
                )
            )
        return results[0] if single else results

    async def atranscribe(
        self,
        model: str,
        audio: bytes | list[bytes],
        *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Async surface: greedy decode is seconds-scale CPU work;
        hop to a worker thread so the event loop keeps serving other
        tasks. The embed twins ride their own thread hops (their
        profile is ms-scale per item)."""
        return await asyncio.to_thread(
            self.transcribe, model, audio, options=options
        )



    def _transcriber_for(self, model: str) -> Any:
        """Lazy per-model transcription engine, fail-loud at build.

        Task dispatch: the JSON entry's ``task`` key selects the
        engine. Entries without ``task`` default to the embedding
        task (v1 behavior) -- transcribe() on them raises.
        """
        engine = self._transcribers.get(model)
        if engine is not None:
            return engine
        with self._session_lock:
            engine = self._transcribers.get(model)  # re-check under lock
            if engine is not None:
                return engine
            entry = self._recipes.get(model)
            if not isinstance(entry, dict) or entry.get("task") != "transcription":
                raise LLMKitConfigurationError(
                    f"onnx provider: model {model!r} has no transcription "
                    f'task_config (expected a task: "transcription" '
                    f"entry in onnx_models.json)"
                )
            cfg = entry.get("task_config")
            if not isinstance(cfg, dict):
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} transcription entry "
                    f"lacks its task_config block"
                )
            model_root = self._resolve_within(model)
            # Guard every relative file reference against model_dir escape:
            # the model dir is already guarded, but encoder/decoder join off
            # it and a malformed task_config could otherwise traverse out.
            # (task_config is bundled data -- defense-in-depth, but the
            # fail-loud posture holds uniformly.)
            encoder_rel = _require_rel_cfg(cfg, "encoder", "transcription", model)
            decoder_rel = _require_rel_cfg(cfg, "decoder", "transcription", model)
            encoder_path = self._resolve_within(model, encoder_rel)
            decoder_path = self._resolve_within(model, decoder_rel)
            missing = [
                rel
                for rel, path in (
                    (encoder_rel, encoder_path),
                    (decoder_rel, decoder_path),
                )
                if not rel or not path.is_file()
            ]
            if missing:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} missing task_config "
                    f"file(s) {missing} under {model_root} "
                    f"(every referenced file must exist)"
                )
            # The tokenizer names a DIRECTORY relative to model_dir
            # (spec 106 v2): the HF tokenizer set copied as a unit,
            # read typed beside the other task_config faces -- a
            # non-string value refuses, absent falls back to the
            # model id.
            tokenizer_dir = (
                _require_rel_cfg(cfg, "tokenizer", "transcription", model)
                or model
            )
            tok_dir = self._resolve_within(tokenizer_dir)
            tokenizer_path = tok_dir / "tokenizer.json"
            if not tokenizer_path.is_file():
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} tokenizer file not "
                    f"found: {tokenizer_path}"
                )
            from llmkit.providers.onnx.whisper_transcribe import (
                WhisperTranscriber,
            )

            try:
                engine = WhisperTranscriber(
                    encoder_path=str(encoder_path),
                    decoder_path=str(decoder_path),
                    tokenizer_path=str(tokenizer_path),
                    config=cfg,
                )
            except Exception as e:
                # A corrupt tokenizer.json, a graph load failure, a
                # bad config row: typed at the lazy-load boundary like
                # every engine constructor here (the synthesis
                # voice's wrap is the precedent).
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} transcription engine "
                    f"failed to load ({type(e).__name__}): {e}"
                ) from e
            self._transcribers[model] = engine
            return engine
