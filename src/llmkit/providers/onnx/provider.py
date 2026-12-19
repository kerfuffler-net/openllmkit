"""The ``onnx`` provider: local, no-network inference.

Embeddings (CLIP-family vision encoders, BERT-family text
encoders) and transcription (Whisper ASR), exported to ONNX, run
in-process on onnxruntime. No HTTP, no retries, no tokens. Model knowledge is
DATA (data/onnx_models.json): embedding entries carry an ``io``
contract (modality, named transform + params, tensor contract,
output select/postprocess/dim), transcription entries carry a
``task_config``, and synthesis entries carry the piper engine's
weights/config pair. Spec: specs/106_onnx_provider.md.

Weights are EXTERNAL (the consumer's ``model_dir``); llmkit ships
zero bytes of model files. Sessions lazy-load per model id behind
a lock (concurrent first-calls build exactly one session). The
modality faces live in sibling mixins (``embedding_api.py``,
``transcription_api.py``, ``synthesis_api.py``) that
``OnnxProvider`` composes on.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest

import json
import os
import threading
from pathlib import Path
from typing import Any, NoReturn

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)
from llmkit.model_info_parse import SCHEMA_VERSION
from llmkit.capabilities import ProviderCapabilities
from llmkit.provider import LLMProvider
from llmkit.providers.onnx.embed_io import (
    POSTPROCESSES,
    TRANSFORMS,
)
from llmkit.providers.onnx.embedding_api import OnnxEmbeddingApi
from llmkit.providers.onnx.transcription_api import OnnxTranscriptionApi
from llmkit.providers.onnx.synthesis_api import OnnxSynthesisApi


class OnnxProvider(OnnxEmbeddingApi, OnnxTranscriptionApi, OnnxSynthesisApi, LLMProvider):
    """Local ONNX inference provider: embeddings, transcription, and
    synthesis.

    Capabilities: ``embed_images`` (image embeddings), ``embed``
    (text embeddings), ``transcribe``/``atranscribe`` (Whisper
    ASR), and ``speak``/``aspeak`` (piper synthesis). ``complete``
    and the streaming methods raise
    :class:`LLMKitNotSupportedError` -- the provider serves local
    embeddings, transcription and synthesis only. Model resolution:
    ``model="clip-vit-b32-vision"`` maps to
    ``<model_dir>/clip-vit-b32-vision.onnx`` -- fail-loud, no
    search.
    """

    provider_key = "onnx"
    # The composed class owns its declaration: a mixin-level
    # ProviderCapabilities is picked up silently by the MRO -- one
    # base could override another's object without a trace. The
    # object lives here and stays explicit.
    capabilities = ProviderCapabilities(supports_embed_input_type=True)

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        **_ignored_unknown: Any,
    ) -> None:
        # Fail-closed kwarg validation: unknown kwargs raise TypeError.
        # The explicit signature above means Python itself rejects them
        # -- but the guard documents the doctrine, and the full ABC
        # timeout forwarding stays uniform.
        if _ignored_unknown:
            raise TypeError(
                f"OnnxProvider got unknown kwargs: "
                f"{sorted(_ignored_unknown)}; accepted: model_dir, timeout, "
                f"stream_timeout, stream_connect_timeout"
            )
        super().__init__(
            timeout=timeout,
            stream_timeout=stream_timeout,
            stream_connect_timeout=stream_connect_timeout,
        )
        # model_dir resolution: explicit kwarg wins ->
        # LLMKIT_ONNX_MODEL_DIR env var -> hard error naming both.
        # The env var is a DEFAULT, not a second source of truth
        # (same doctrine as OLLAMA_BASE_URL).
        if model_dir is None:
            model_dir = os.environ.get("LLMKIT_ONNX_MODEL_DIR")
        # An explicitly-empty env var is the no-model_dir face too
        # (Path("") would silently resolve to the cwd).
        if not model_dir:
            raise LLMKitConfigurationError(
                "onnx provider: no model_dir. Pass model_dir= (a "
                "directory of .onnx files, via provider_configs) or "
                "set LLMKIT_ONNX_MODEL_DIR."
            )
        self._model_dir = Path(model_dir)
        if not self._model_dir.is_dir():
            raise LLMKitConfigurationError(
                f"onnx model_dir does not exist: {model_dir!r}"
            )
        # Session cache: model id -> onnxruntime InferenceSession.
        # Lazy-load behind a lock; concurrent first-calls must not
        # stampede.
        self._sessions: dict[str, Any] = {}
        self._session_lock = threading.Lock()
        # Transcription engines: model id ->
        # WhisperTranscriber (encoder + decoder sessions + tokenizer).
        self._transcribers: dict[str, Any] = {}
        # Synthesis voices: model id -> PiperSpeaker (weights +
        # voice config, one lazy build per model id).
        self._speakers: dict[str, Any] = {}
        # Data-driven preprocessing recipes: the CLIP
        # 224px/normalize recipe is DATA, keyed by model id.
        self._load_recipes()

    def _resolve_within(self, *parts: str) -> Path:
        """Resolve a path built from ``parts`` under model_dir and
        guarantee it stays INSIDE model_dir.

        Model ids are interpolated into filesystem paths (the ``.onnx``
        weights in :meth:`_session_for`, the model directory in
        :meth:`_transcriber_for`). ``pathlib`` treats an absolute
        right-hand operand as absolute and collapses ``..`` segments, so
        a malicious or malformed model id (``"/etc/passwd"``,
        ``"../../etc/passwd"``) would otherwise escape ``model_dir`` and
        probe or load arbitrary files on disk.

        Fail-loud: any id that resolves outside ``model_dir`` raises,
        naming the offending parts and the directory.
        """
        root = self._model_dir.resolve()
        candidate = root.joinpath(*parts).resolve()
        if not candidate.is_relative_to(root):
            raise LLMKitRequestError(
                f"onnx provider: model id escapes model_dir "
                f"(parts={parts!r}, model_dir={str(self._model_dir)!r})"
            )
        return candidate

    # ------------------------------------------------------------------
    # ABC completeness: the one abstract method, refused loudly
    # ------------------------------------------------------------------

    def complete(self, request: CompletionRequest) -> NoReturn:
        """Refused: the onnx provider is an embedding provider.
        Overrides the ABC's abstract `complete` with
        the same LLMKitNotSupportedError the ABC default would raise
        -- explicit, since the ABC forces the implementation."""
        raise LLMKitNotSupportedError(
            provider=self.provider_key,
            capability="completion",
            hint="the onnx provider serves local embeddings, "
                 "transcription and synthesis",
        )

    # ------------------------------------------------------------------
    # Data: model entries (io contract / task_config)
    # ------------------------------------------------------------------

    def _load_recipes(self) -> None:
        """Load the bundled recipe table (io contracts / task_config).

        A corrupt file is a broken install, not a degrade: fail
        loud and typed. The documented missing-file degrade stays
        (an explicit recipe entry is then required, fail-loud at
        call time).
        """
        # provider.py lives at llmkit/providers/onnx/ -- the data
        # dir is llmkit/data/, two parents up from this file's dir.
        data_path = (
            Path(__file__).resolve().parent.parent.parent
            / "data" / "onnx_models.json"
        )
        try:
            with open(data_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError as e:
            # The bundled recipe absence is an install-integrity
            # fault, same as corruption: a half-broken install would
            # report healthy and fail on the first real call. (No
            # constructor override exists: an alternate table is a
            # post-construction _recipes replacement.)
            raise LLMKitConfigurationError(
                f"onnx_models.json is missing at {data_path!r} -- "
                "broken install (the onnx recipe table ships with "
                "the package)") from e
        except OSError as e:
            raise LLMKitConfigurationError(
                "onnx_models.json is present but unreadable: "
                f"{e}"
            ) from e
        except ValueError as e:
            raise LLMKitConfigurationError(
                f"onnx_models.json is corrupt and cannot be loaded: {e}"
            ) from e
        if not isinstance(raw, dict):
            # json.load accepts any JSON root: a top-level list or
            # scalar is a malformed data file, not a schema_version
            # miss -- refuse typed before the .get reads below.
            raise LLMKitConfigurationError(
                f"onnx_models.json top level is {type(raw).__name__}, "
                "not an object (malformed data file)"
            )
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise LLMKitConfigurationError(
                f"onnx_models.json schema_version is "
                f"{raw.get('schema_version')!r}, expected {SCHEMA_VERSION}"
            )
        models = raw.get("models", {})
        if not isinstance(models, dict):
            raise LLMKitConfigurationError(
                "onnx_models.json 'models' section is not a mapping"
            )
        # Every entry's io-block transform/postprocess names
        # validate at LOAD (matches the embed_io module docstring's
        # own contract), naming the offending model. A broken
        # install fails the provider's construction, never a
        # mid-flight call.
        for mid, entry in models.items():
            if not isinstance(entry, dict):
                # A malformed non-dict entry is a broken data file:
                # refuse typed at load instead of AttributeError
                # escaping a later call.
                raise LLMKitConfigurationError(
                    f"onnx provider: model entry {mid!r} must be a "
                    f"mapping (got {type(entry).__name__})")
            t_task = entry.get("task")
            if t_task is not None and t_task not in (
                    "embedding", "transcription", "synthesis"):
                # An unknown task value is a broken data file: refuse
                # typed at load, never at first call.
                raise LLMKitConfigurationError(
                    f"onnx provider: {mid!r} names unknown task "
                    f"{t_task!r} (known: embedding, transcription, "
                    f"synthesis)")
            io = entry.get("io")
            _cfg = entry.get("task_config")
            if _cfg is not None and not isinstance(_cfg, dict):
                raise LLMKitConfigurationError(
                    f"onnx provider: {mid!r} task_config is "
                    f"{type(_cfg).__name__}, not a mapping")
            if io is None and t_task is None:
                # A bare id (neither io block nor task) carries
                # nothing to validate: the skip stays.
                continue
            if t_task in ("transcription", "synthesis") and _cfg is None:
                # The task mixins read entry["task_config"] at first
                # call: a transcription/synthesis entry without the
                # block is a broken data file. Refuse typed at load,
                # beside the transform checks (fail-loud-at-load
                # doctrine).
                raise LLMKitConfigurationError(
                    f"onnx provider: {mid!r} (task {t_task!r}) lacks "
                    "its task_config block")
            if io is None:
                # Task-typed entries (task_config validated above)
                # carry no io contract: the transform checks below
                # have nothing to read.
                continue
            t = (io.get("input") or {}).get("transform")
            if t is not None and t not in TRANSFORMS:
                raise LLMKitConfigurationError(
                    f"onnx provider: {mid!r} names unknown transform "
                    f"{t!r} (known: {sorted(TRANSFORMS)})"
                )
            pp = (io.get("output") or {}).get("postprocess")
            if pp is not None and pp not in POSTPROCESSES:
                raise LLMKitConfigurationError(
                    f"onnx provider: {mid!r} names unknown postprocess "
                    f"{pp!r} (known: {sorted(POSTPROCESSES)})"
                )
        self._recipes = models
    # ------------------------------------------------------------------
    # ABC surface: list_models / ping (local, honest)
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        """The model ids this provider can serve (live truth).

        Three shapes:

        - **embedding models** -- a top-level ``<model>.onnx`` file;
        - **transcription models** -- a ``<model>/`` directory carrying
          the tokenizer (the v1 glob of top-level ``*.onnx`` alone
          missed these; a transcription entry's encoder/decoder live in
          a subdirectory, so it never appeared even though the provider
          could serve it when asked explicitly).
        - **synthesis models** -- a ``<model>/`` directory carrying
          the recipe's weights + config pair.

        All are checked against the filesystem so the list is live
        truth, not the recipe file. Sorted and deduplicated.

        The list broadcast is filesystem-level, not recipe-level: a
        top-level ``.onnx`` file is listable as an embedding model
        WITHOUT a recipe entry, but ``embed()`` requires the recipe's
        io contract (the gate names the missing recipe, fail-loud).
        The listing advertises what files exist; the io gate decides
        what can actually serve -- two honest faces, not one lie.
        """
        ids: set[str] = set()
        for p in self._model_dir.glob("*.onnx"):
            ids.add(p.stem)
        for mid, entry in self._recipes.items():
            if not isinstance(entry, dict):
                continue
            if entry.get("task") == "transcription":
                cfg = entry.get("task_config") or {}
                tokenizer_dir = cfg.get("tokenizer") or mid
                # The same _resolve_within confinement every other
                # consumer of these names uses -- an unvalidated value
                # (absolute path or '..' segments) could escape
                # model_dir and probe/stat arbitrary files. A escaped
                # path resolves outside model_dir, which _resolve_within
                # refuses loud.
                if (
                    self._resolve_within(f"{tokenizer_dir}/tokenizer.json")
                    .is_file()
                ):
                    ids.add(mid)
            elif entry.get("task") == "synthesis":
                cfg = entry.get("task_config") or {}
                if cfg.get("engine") != "piper":
                    continue
                weights_rel = cfg.get("weights")
                config_rel = cfg.get("config")
                # A non-serving synthesis entry (absent, empty, or
                # non-string path) skips: the listing advertises files,
                # the io contract decides serving -- junk rows never
                # TypeError the listing.
                if not (
                    isinstance(weights_rel, str) and weights_rel
                    and isinstance(config_rel, str) and config_rel
                ):
                    continue
                if (
                    self._resolve_within(mid, weights_rel).is_file()
                    and self._resolve_within(mid, config_rel).is_file()
                ):
                    ids.add(mid)
        return sorted(ids)

    def ping(self) -> dict[str, Any]:
        """Healthy iff the model_dir exists AND is readable; no
        network to probe. A directory that cannot be entered is not
        a serving model_dir (list_models would fail on it too)."""
        readable = self._model_dir.is_dir() and os.access(
            self._model_dir, os.R_OK)
        return {
            "provider": self.provider_key,
            "healthy": readable,
            "detail": str(self._model_dir),
        }

    def close(self) -> None:
        """Drop sessions, transcribers and speakers (no sockets, no
        pools), then bridge the base lifecycle (the transport's sync
        client if one was created -- a no-op for the local runtime)."""
        # Instance-scoped teardown: the tokenizer and mel caches are
        # module-level, content-keyed, and shared by every instance --
        # a close() must not drop another live instance's cached state
        # (entries re-load lazily when cold).
        with self._session_lock:
            self._sessions.clear()
            self._transcribers.clear()
            self._speakers.clear()
        super().close()

    async def aclose(self) -> None:
        """Async teardown: the provider's own resources are the local
        buffers, so clear them exactly as close does, then bridge the
        base lifecycle (the transport's async client if one exists --
        no-op for sync-only usage)."""
        self.close()
        await super().aclose()
