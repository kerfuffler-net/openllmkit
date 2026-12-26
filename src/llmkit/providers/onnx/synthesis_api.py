"""The onnx provider's synthesis face (piper text-to-speech), as a
mixin ``OnnxProvider`` composes.

Option validation (the four knobs) rides the sync body; the async
twin hops to a worker thread; the voice lazy-load rides the
provider's caches and the ``_resolve_within`` confinement.
"""

from __future__ import annotations

import asyncio

from typing import Any, TYPE_CHECKING

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError, LLMKitError
from llmkit.providers.onnx.embed_io import _require_rel_cfg
from llmkit.providers.onnx.provider_host import ProviderHost

if TYPE_CHECKING:
    from llmkit.types import SynthesisResult


class OnnxSynthesisApi(ProviderHost):

    def speak(
        self,
        model: str,
        text: str,
        *,
        options: dict[str, Any] | None = None,
    ) -> "SynthesisResult":
        """Text -> rendered WAV bytes.

        ``model`` must map to a ``task: "synthesis"`` entry in
        onnx_models.json (``task_config`` names the weights/config
        pair plus its declared sample rate under
        ``<model_dir>/<model-id>/`` -- the engine reads them once,
        lazily, and a lying rate refuses at build). ``options``:
        ``speed`` (a finite pace multiplier > 0; 1.0 = native pace,
        2.0 speaks twice as slow, 0.5 twice as fast -- the same
        duration-multiplier unit the engine's phoneme-length control
        uses, mapped directly), ``volume`` (1.0 = native loudness),
        ``sentence_pause_s`` (silence between sentences),
        ``comma_pause_s`` (silence at clause boundaries -- comma,
        semicolon, colon; the split re-synthesizes each segment on
        its own, so a segmented render costs more engine calls).
        Unknown options raise (fail-closed) -- the engine has exactly
        these knobs.
        """
        import math
        from llmkit.types import SynthesisResult

        if not isinstance(text, str) or not text.strip():
            raise LLMKitRequestError(
                "speak() text must be a non-empty string")
        # The options door rides the dict-shape face (the same law
        # transcribe reads): a non-dict input would break the reads
        # below -- typed at the boundary, not a bare AttributeError.
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"speak() options must be a dict, got "
                f"{type(options).__name__}")
        opts = options or {}
        allowed = ("speed", "volume", "sentence_pause_s",
                   "comma_pause_s")
        bad = sorted(str(k) for k in set(opts) - set(allowed))
        if bad:
            raise LLMKitRequestError(
                f"speak() got unknown option(s) {bad}; accepted: "
                f"{sorted(allowed)}"
            )
        for name in allowed:
            val = opts.get(name)
            if val is None:
                continue
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise LLMKitRequestError(
                    f"speak() {name} option must be a number, got "
                    f"{type(val).__name__}"
                )
            if val <= 0 or not math.isfinite(val):
                raise LLMKitRequestError(
                    f"speak() {name} must be finite and > 0, got {val}"
                )
        speaker = self._speaker_for(model)
        try:
            audio, duration_s = speaker.render(
                text,
                speed=opts.get("speed"),
                volume=opts.get("volume"),
                sentence_pause_s=opts.get("sentence_pause_s"),
                comma_pause_s=opts.get("comma_pause_s"),
            )
        except LLMKitError:
            raise
        except Exception as e:
            # A mid-render engine fault is typed at the boundary like
            # embed()'s net -- a raw escape never crosses to the caller.
            raise LLMKitError(
                f"speak() synthesis render failed ({type(e).__name__}): {e}"
            ) from e
        try:
            return SynthesisResult(
                audio=audio,
                model=model,
                duration=duration_s,
                sample_rate=speaker.sample_rate(),
            )
        except LLMKitError:
            raise
        except Exception as e:
            # The result face (sample_rate reads the voice config) is
            # typed at the boundary like the render.
            raise LLMKitError(
                f"speak() synthesis result failed "
                f"({type(e).__name__}): {e}"
            ) from e

    async def aspeak(
        self,
        model: str,
        text: str,
        *,
        options: dict[str, Any] | None = None,
    ) -> "SynthesisResult":
        """Async surface: synthesis is seconds-scale CPU work; hop to
        a worker thread so the event loop keeps serving other tasks
        (the same profile law as the transcription half)."""
        return await asyncio.to_thread(
            self.speak, model, text, options=options
        )

    def _speaker_for(self, model: str) -> Any:
        """Lazy per-model synthesis voice, fail-loud at build (the
        same lazy-load law as the transcription engines)."""
        speaker = self._speakers.get(model)
        if speaker is not None:
            return speaker
        with self._session_lock:
            speaker = self._speakers.get(model)  # re-check under lock
            if speaker is not None:
                return speaker
            entry = self._recipes.get(model)
            if not isinstance(entry, dict) or entry.get("task") != "synthesis":
                raise LLMKitConfigurationError(
                    f"onnx provider: model {model!r} has no synthesis "
                    f'task_config (expected a task: "synthesis" entry '
                    f"in onnx_models.json)"
                )
            cfg = entry.get("task_config")
            if not isinstance(cfg, dict):
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} synthesis entry lacks "
                    f"its task_config block"
                )
            engine = cfg.get("engine")
            if engine != "piper":
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} names synthesis engine "
                    f"{engine!r}; implemented: 'piper'"
                )
            weights_rel = _require_rel_cfg(cfg, "weights", "synthesis", model)
            config_rel = _require_rel_cfg(cfg, "config", "synthesis", model)
            weights_path = self._resolve_within(model, weights_rel)
            config_path = self._resolve_within(model, config_rel)
            missing = [
                rel for rel, path in
                ((weights_rel, weights_path), (config_rel, config_path))
                if not rel or not path.is_file()
            ]
            if missing:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} missing task_config "
                    f"file(s) {missing} under "
                    f"{self._resolve_within(model)} (every referenced "
                    f"file must exist)"
                )
            from llmkit.providers.onnx.speak_piper import PiperSpeaker

            try:
                speaker = PiperSpeaker(
                    weights_path=weights_path, config_path=config_path,
                    declared_rate=cfg.get("sample_rate"),
                )
            except Exception as e:
                # A corrupt weights file or a mismatched piper
                # version fails at voice load: typed at the lazy-load
                # boundary like every engine constructor here.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} synthesis voice failed "
                    f"to load ({type(e).__name__}): {e}"
                ) from e
            self._speakers[model] = speaker
            return speaker
