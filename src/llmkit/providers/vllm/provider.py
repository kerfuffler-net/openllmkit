"""vLLM provider: the OpenAI wire, vLLM's own identity.

``VllmProvider`` subclasses :class:`OpenAIProvider` -- the chat/
embeddings wire, transports, retry/error mapping are inherited
whole. The subclass exists for the behaviors the vLLM server has
that the real OpenAI wire does not:

- discovery richness: ``GET /v1/models`` emits ``max_model_len``
  per entry (the serving truth: actual ``--max-model-len`` + rope
  config at boot) -- the listing builds live-sourced partial rows
  (every row stamps ``SOURCE_LIVE`` + the fetch timestamp; the
  context window is set only where the field is present), and
  the compose()/resolve() ladder overlays that
  serving truth on the bundled row;
- reasoning text: with the server booted ``--reasoning-parser``,
  the wire returns the reasoning field (server-parser-dependent
  spelling: the qwen3 engine parser emits ``reasoning``,
  deepseek-style parsers ``reasoning_content``) -- the
  include_reasoning guard accepts it per-model (the bundled row's
  ``reasoning_text`` field, fail-closed without it), and both
  extraction sites (sync + stream twin) surface it;
- env identity: ``VLLM_API_KEY`` (kwarg -> env -> "EMPTY": the
  common vLLM mode is unauthenticated; an authed server answers
  its own loud 401) and ``VLLM_BASE_URL`` (kwarg -> env -> loud
  refusal: vLLM has no canonical endpoint, and a baked-in default
  would be the silent-wrong-server class).

Everything else -- payloads, tools, reasoning resolution, streams,
embeddings -- rides the openai machinery through the vllm data
lookups (vllm_models.json, the vllm reasoning block).
"""

from __future__ import annotations

from llmkit.request import CompletionRequest

import datetime
import os
from typing import Any, TYPE_CHECKING


from llmkit.constants import VLLM_API_KEY, VLLM_BASE_URL
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRequestError,
)

from llmkit.model_info_parse import SOURCE_LIVE
from llmkit.provider import _apply_include_reasoning
from llmkit.capabilities import ProviderCapabilities
from llmkit.types import ChatResponse, StreamChunk
from llmkit.providers.openai.provider import OpenAIProvider
from functools import partial

from llmkit.providers.openai.convert import _build_complete_payload as _oai_build_complete_payload
from llmkit.providers.openai.profile import VLLM_PROFILE
from llmkit.providers.vllm.convert import (
    _check_include_reasoning,
    _reasoning_declared,
    _vllm_response_to_chat,
)

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo


_build_complete_payload = partial(_oai_build_complete_payload, profile=VLLM_PROFILE)


class VllmProvider(OpenAIProvider):
    """OpenAI-compatible chat/embeddings provider for vLLM servers.

    Config:
        api_key: Bearer token. Falls back to ``VLLM_API_KEY``;
        defaults to "EMPTY" (vLLM's common unauthenticated mode;
        a server booted ``--api-key`` answers 401 itself).
        base_url: API root, e.g. ``http://host:8001``. Falls back
        to ``VLLM_BASE_URL``; NO default -- vLLM has no canonical
        endpoint, and a guessed one would silently hit the wrong
        server. The error names the kwarg and the env var.
    """

    provider_key = "vllm"
    # Provider identity AND the capability declaration are explicit
    # in the subclass body (never inherited by omission).
    # reasoning_text=True -- the vllm transport DOES
    # carry the reasoning field (when the server is booted with
    # --reasoning-parser); the per-call degrade seam READS this
    # declaration (a text-carrying wire never needs the note), and
    # the per-model bundled row's reasoning_text field
    # (_reasoning_declared) is the fail-closed layer that gates
    # extraction.
    capabilities = ProviderCapabilities(
        reasoning=True, reasoning_text=True, supports_model_list=True)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        allow_insecure_http: bool = False,
        **_unused: Any,
    ) -> None:
        # Reject unknown kwargs so typos fail at construction
        # rather than at first call (the fail-closed law).
        self._reject_unknown_kwargs(_unused)
        # Env resolution BEFORE super().__init__: the openai
        # constructor resolves OPENAI_API_KEY/OPENAI_BASE_URL by
        # name; passing the resolved vllm values through its
        # explicit kwargs means the openai env vars are never
        # consulted on this route -- an unset VLLM_BASE_URL fails
        # loud here rather than silently borrowing OPENAI_BASE_URL.
        resolved_key = api_key or os.getenv(VLLM_API_KEY) or "EMPTY"
        resolved_base = base_url or os.getenv(VLLM_BASE_URL)
        if not resolved_base:
            raise LLMKitConfigurationError(
                "VLLM_BASE_URL is not set and no base_url was passed; "
                "vLLM has no canonical endpoint -- pass base_url= or "
                "export VLLM_BASE_URL (e.g. http://your-host:8001)"
            )
        super().__init__(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=timeout,
            stream_timeout=stream_timeout,
            stream_connect_timeout=stream_connect_timeout,
            allow_insecure_http=allow_insecure_http,
        )

    def exact_tokens(self, text: str, model: str | None = None) -> int:
        """Exact count via the vLLM server's own tokenizer: the
        ``POST /tokenize`` route, mounted on every serve
        deployment (0.32 and 0.35 alike). The count is the server's
        ground truth for the named model -- no client-side tokenizer
        table can stand in (vLLM serves arbitrary models).
        ``model`` is REQUIRED (per-model, like Anthropic's
        count_tokens tier). ``add_special_tokens=False`` keeps the
        count a raw-text count, comparable to the openai tier's
        tiktoken semantic; the server default (True) folds in
        BOS/special-token conventions per model family.
        """
        if not isinstance(text, str):
            # The caller-input taxonomy: exact_tokens() takes prose.
            raise LLMKitRequestError(
                f"exact_tokens() expected str, got {type(text).__name__}")
        if model is None:
            raise LLMKitConfigurationError(
                "exact_tokens() requires model= for the vllm provider "
                "(the /tokenize route counts with the named model's "
                "own tokenizer)")
        # The vllm/ route prefix is naming, not the served id: strip
        # it exactly as the chat face strips profile.route_prefix.
        # Org-slash model ids (Qwen/Qwen3-8B) stay whole; only the
        # route spelling sheds.
        wire_model = model
        if wire_model.startswith("vllm/"):
            wire_model = wire_model[len("vllm/"):]
        resp = self._transport.post(
            f"{self.base_url}/tokenize",
            json={"prompt": text,
                  "model": wire_model,
                  "add_special_tokens": False},
            headers=self._headers(),
        )
        if resp.status_code >= 400:
            raise self._http_error(resp, context={"model": model})
        data = self._transport.parse_json(resp)
        n = data.get("count")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            # bool subclasses int: True would read as a count of 1
            # from a malformed payload. The count is the server's
            # ground truth -- a bool or a negative is not an honest
            # count, refused typed.
            raise LLMKitProviderError(
                self.provider_key, resp.status_code,
                "tokenize response count is not a usable token count: "
                f"{n!r}")
        return n

    # -- family hook overrides ------------------------------------------

    def _chat_callables(self) -> tuple[Any, Any]:
        """The vLLM wire identity: the profile-partial payload
        builder and the vllm response parser."""
        return (_build_complete_payload, _vllm_response_to_chat)

    def _reasoning_face(self, request: "CompletionRequest") -> Any:
        """The pre-face: the per-model fail-closed guard runs
        BEFORE any wire call -- an include_reasoning ask on a row
        that does not declare reasoning_text refuses here, never
        at the strip site."""
        _check_include_reasoning(request.model, request.include_reasoning)
        return None

    def _chat_response_post_face(
        self, resp: ChatResponse, request: "CompletionRequest",
        handle: Any) -> ChatResponse:
        """The post-face: the canonical strip, ONE home (the strip
        law) -- False strips even when the server deliberated; None
        and True never do."""
        return _apply_include_reasoning(resp, request.include_reasoning)

    def _chunk_final_face(
        self, chunk: "StreamChunk | None", request: "CompletionRequest",
        handle: Any) -> "StreamChunk | None":
        """The stream final face rides through: the per-chunk strip
        already ran in the step."""
        return chunk

    def _stream_prepare_kwargs(
        self, request: "CompletionRequest", handle: Any,
    ) -> dict[str, Any]:
        """The serving profile rides the stream payload build."""
        return {"profile": VLLM_PROFILE}

    def _stream_step_kwargs(
        self, request: "CompletionRequest", handle: Any,
    ) -> dict[str, Any]:
        """The reasoning extraction faces: the profile, the strip
        law's include flag, and the per-model declaration."""
        return {
            "profile": VLLM_PROFILE,
            "include_reasoning": request.include_reasoning,
            "reasoning_declared": _reasoning_declared(request.model),
        }
    # -- list_models ----------------------------------------------------

    def list_models_full(self) -> "list[ModelInfo]":
        """Full model metadata, built as live-sourced PARTIAL rows.

        Each entry translates through the openai translate into a
        partial row off the API's own fields; every entry stamps
        live-served -- source ``SOURCE_LIVE`` + the fetch
        timestamp (the live-source fact is unconditional -- it is
        not conditional on one optional field's presence) -- and
        an entry carrying a positive integer ``max_model_len``
        (the SERVING truth: actual ``--max-model-len`` + rope
        scaling at boot) additionally gets its context window
        set, so a consumer can tell serving truth from bundle
        truth by the structured fields.
        Bundling is NOT this listing's job: ``compose()`` /
        ``resolve()`` -- not the listing -- overlays these partials
        on the bundled row (the claims ladder's composition half).
        A caller handing the partials out raw gets exactly what the
        wire said: no bundled display name, caps, or output limit
        ride along.
        """
        from llmkit.models import translate_openai_entry

        cached = self._private_cached_models()
        if cached is not None:
            return cached
        with self._listing_lock:
            cached = self._private_cached_models()
            if cached is not None:
                return cached
            url = f"{self.base_url}/v1/models"
            resp = self._transport.get(url, headers=self._headers())
            if resp.status_code >= 400:
                raise self._http_error(resp)
            data = self._transport.parse_json(resp)
            infos = []
            # Full UTC ISO 8601 (the compose()/resolve() convention):
            # a local date would collide with the row stamps near
            # midnight and miss the zone entirely.
            fetched_at = (
                datetime.datetime.now(datetime.timezone.utc).isoformat()
            )
            container = data.get("data")
            if container is not None and not isinstance(container, list):
                # parse_json guarantees the BODY is an object, not
                # each field: a truthy non-list container row would
                # crash list() or mis-iterate below.
                raise LLMKitProviderError(
                    self.provider_key, None,
                    f"listing container is {type(container).__name__}, "
                    "not a list (malformed payload)",
                )
            for entry in list(container or []):
                info = translate_openai_entry(
                    entry, provider_key=self.provider_key
                )
                max_model_len = entry.get("max_model_len")
                if (
                    isinstance(max_model_len, int)
                    and not isinstance(max_model_len, bool)
                    and max_model_len > 0
                ):
                    info.context_window = max_model_len
                # Every LIVE listing row stamps source/fetched_at: the
                # live-source fact is not conditional on one optional
                # field's presence or validity.
                info.source = SOURCE_LIVE
                info.fetched_at = fetched_at
                infos.append(info)
            self._set_cached_models(infos)
            # The cache keeps its own instances; every caller
            # hands out private copies of the just-built rows
            # (the private-copy law).
            return [self._private_info_copy(m) for m in infos]