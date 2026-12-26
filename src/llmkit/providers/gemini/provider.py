"""Google Gemini provider.

Endpoint used:
* ``POST {base_url}/{self._api_version}/models/{model}:generateContent``
* ``POST {base_url}/{self._api_version}/models/{model}:streamGenerateContent``
* ``POST {base_url}/{self._api_version}/models/{model}:batchEmbedContents``
* ``POST {base_url}/{self._api_version}/models/{model}:embedContent``
* ``GET  {base_url}/{self._api_version}/models``
* ``GET  {base_url}/{self._api_version}/models/{id}``

Uses the Gemini REST API directly (not the OpenAI compatibility shim)
to access Gemini-specific features: system instructions, safety
settings, multimodal parts, grounding, and native tool calling.

The pure helpers live beside this module: ``convert`` (request side),
``parse`` (response, usage and SSE side), ``models`` (model-list entry
translation) and ``media`` (the audio codec and media payload faces);
this module keeps the ``GeminiProvider`` transport + public API.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest

import os
import threading

from typing import Any, AsyncGenerator, Callable, Generator

import httpx
import logging
import urllib.parse

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.messages import AudioBlock, ImageBlock, Message, Role, TextBlock
from llmkit.model_info import ModelInfo
from llmkit.provider import LLMProvider, _apply_include_reasoning
from llmkit.capabilities import ProviderCapabilities
from llmkit.security import is_loopback_hostname, normalized_hostname
from llmkit.types import (
    ChatResponse,
    ResponseSchema,
    StreamChunk,
    SynthesisResult,
    ToolChoice,
    TranscriptionResult,
)


def _quote(model: str) -> str:
    """Percent-escape a model id for URL-path interpolation.

    ``safe=""`` so even ``:`` and ``/`` ride escaped -- a model id
    can never reshape the request path to another endpoint.
    """
    return urllib.parse.quote(model, safe="")


_GENERATION_ENDPOINT = ":generateContent"

from llmkit.providers.gemini.media import (
    _audio_container_mime,
    _build_image_payload,
    _build_media_payload,
    _build_music_payload,
    _build_media_payload_for_audio_input,
    _extract_media_part,
    _synthesis_result,
    _transcription_result,
)

from llmkit.stream_pump import iter_sse_lines, aiter_sse_lines
from llmkit.stream_template import _preflight, astream_template, stream_template, StreamHooks, build_stream_timeout, stream_http_error
from llmkit.constants import GEMINI_API_KEY

from llmkit.providers.gemini.convert import _build_chat_payload, _build_embed_payload
from llmkit.providers.gemini.models import translate_gemini_entry

_log = logging.getLogger("llmkit.providers.gemini")
from llmkit.providers.gemini.parse import (
    _handle_gemini_sse_event,
    _parse_embed_response,
    _parse_response,
    _prompt_block_reason,
)

#: Bound for the per-instance single-model fetch cache (oldest-first eviction).
_FETCH_INFO_CACHE_MAX_ENTRIES = 256

from llmkit.providers.concurrency import _idle_singleflight_sweep

#: Default API root (env var GEMINI_BASE_URL overrides; the class Config
#: documents it).
_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"


# ---------------------------------------------------------------------------
# Streaming step helper
# ---------------------------------------------------------------------------


def _step_gemini_sse_event(
    data: dict[str, Any] | None,
    lc: StreamLifecycle,
    provider_key: str,
    include_reasoning: bool | None = None,
) -> Generator[StreamChunk, None, None]:
    """Per-event Gemini streaming step (shared sync/async).

    Driven by the pump combinator (:func:`llmkit.stream_pump.pump` /
    :func:`llmkit.stream_pump.apump`). Yields the StreamChunk (if any)
    and marks the lifecycle clean-exit on the terminal (finishReason)
    event; the pump's ``stop_after=lc.clean_exit`` then stops iteration.

    The terminal chunk (the one carrying finishReason) is marked
    ``final=True`` so a consumer inspecting ``chunk.final`` can detect the
    stream end without ambiguity; non-terminal chunks leave ``final=False``.
    """
    # A DONE frame (data=None) is a no-op for this provider:
    # Gemini streams end on finishReason, never ``[DONE]``.
    if data is None:
        return
    result = _handle_gemini_sse_event(data, provider_key, include_reasoning)
    if result.chunk is not None:
        yield StreamChunk(
            text=result.chunk.text,
            reasoning=result.chunk.reasoning,
            raw=result.chunk.raw,
            finish_reason=result.chunk.finish_reason,
            usage=result.chunk.usage,
            tool_calls=result.chunk.tool_calls,
            final=result.is_message_stop,
        )
    if result.is_message_stop:
        lc.mark_clean_exit()


# ---------------------------------------------------------------------------
# Provider class
# ---------------------------------------------------------------------------


def _gemini_stream_final(lc: StreamLifecycle) -> "StreamChunk | None":
    """The finally contract for Gemini's stream pair.

    The truncated-marker closure the stream template calls from its
    finally: detect the exit cause via the shared lifecycle helper
    (note_finally_exception), then -- when the
    stream ended without finishReason and no typed error was raised
    -- build the truncated=True marker. For a real httpx SSE response
    a clean connection close and a network cut are indistinguishable
    (both end the line iterator without an exception), so the marker
    is preserved as a safety signal; the mock-stream false-positive
    is resolved by the final=True flag on the terminal chunk. Gemini
    buffers no tool calls, so none are passed. Returns the chunk or
    None; the template yields it.
    """
    lc.note_finally_exception()
    return lc.truncated_final_chunk()


def _gemini_stream_prepare(
    base_url: str,
    api_version: str,
    model: str,
    messages: list[Message],
    *,
    method: str,
    stream_connect_timeout: float,
    stream_timeout: float,
    options: dict[str, Any] | None,
    format_schema: dict[str, Any] | ResponseSchema | None,
    tools: list[Any] | None,
    tool_choice: ToolChoice | str | dict[str, Any] | None,
    seed: int | None,
    stop: list[str] | None,
    reasoning: str | dict[str, Any] | None,
    output_cap: int | None,
    model_info: "ModelInfo | None",
) -> tuple[dict[str, Any], str, httpx.Timeout]:
    """Shared preflight for complete_stream / acomplete_stream
    (the ``_openai_stream_prepare`` precedent).

    Both twins opened with the same block: build the wire payload,
    resolve the stream URL, and build the no-read-deadline timeout.
    That block is transport-agnostic -- the only sync/async divergence
    is the HTTP client and the line iterator, which the caller owns.
    Returns ``(payload, url, timeout)``.
    """
    # Validate before the payload build (error precedence
    # matches the non-streaming path).
    _preflight(method, messages)
    payload = _build_chat_payload(
        model, messages, stream=True,
        options=options,
        format_schema=format_schema,
        tools=tools,
        tool_choice=tool_choice,
        seed=seed, stop=stop,
        reasoning=reasoning,
        output_cap=output_cap,
        model_info=model_info,
    )
    # alt=sse is REQUIRED for SSE framing. Without it Gemini
    # streams a JSON array (application/json, no data: lines) and the
    # SSE parser sees nothing.
    url = (
        f"{base_url}/{api_version}/models/{_quote(model)}"
        ":streamGenerateContent?alt=sse"
    )
    timeout = build_stream_timeout(stream_connect_timeout, stream_timeout)
    return payload, url, timeout


def _parse_embed_content(provider_key: str, data: Any) -> list[list[float]]:
    """Shared embedContent response parser.

    The sync/async ``_embed_single`` twins differ only in the HTTP
    call (``post``/``apost``); the response shaping -- the
    null-embedding guard and the non-numeric wrap -- lives here once.
    """
    # Malformed-envelope gate below the transport's own object gate
    # (defense-in-depth for doubles/hand-built bodies): a non-object
    # body refuses with the batch face's message -- the guard below
    # would name the same defect as a missing 'values' row.
    if not isinstance(data, dict):
        raise LLMKitProviderError(
            provider_key,
            None,
            f"embed response body is a {type(data).__name__}, "
            "not an object (malformed envelope)",
        )
    # ``"embedding": null`` is a malformed response shape,
    # not a code path -- guard before .get so it raises the typed
    # LLMKitProviderError below, not AttributeError on None.get("values").
    embedding = data.get("embedding")
    vals = (
        embedding.get("values") if isinstance(embedding, dict) else None
    )
    if not isinstance(vals, list):
        # A null/missing values row is a broken envelope, matching
        # the batch path's malformed-envelope law (both parse
        # surfaces refuse the same shape one way).
        raise LLMKitProviderError(
            provider_key,
            None,
            "embedding response has no valid 'values' list",
        )
    try:
        return [[float(x) for x in vals]]
    except (TypeError, ValueError) as e:
        raise LLMKitProviderError(
            provider_key,
            None,
            f"embedding vector contained a non-numeric value: {e}",
        ) from e


def _build_embed_single_payload(model: str, texts: list[str]) -> dict[str, Any]:
    """The single-text embedContent payload, through the shared orchestrator.

    Kept params: the orchestrator's build callbacks share one
    ``(model, texts)`` signature across the batch and single-text
    endpoints, and the single-text URL itself carries the model.
    """
    return {"content": {"parts": [{"text": texts[0]}]}}


def _parse_embed_content_response(provider_key: str, model: str, data: Any) -> list[list[float]]:
    """Parse the embedContent response for one text.

    Kept param: the orchestrator's parse callbacks share one
    ``(provider_key, model, data)`` signature with the batch parser.
    """
    return _parse_embed_content(provider_key, data)


class GeminiProvider(LLMProvider):
    """Google Gemini API provider.

    Wire endpoints (v1beta): generateContent, streamGenerateContent
    (SSE), batchEmbedContents (+ embedContent for the single-text
    embed call), GET /models (the list), GET /models/{id}
    (fetch_model_info's targeted retrieve).

    Config:
        api_key: Gemini API key. Falls back to ``GEMINI_API_KEY``.
        base_url: API root. Default
            ``https://generativelanguage.googleapis.com``. A custom
            host rides the allowlist law: the official googleapis
            family or a loopback host passes; anything else is
            refused unless ``allow_custom_base_url=True`` (logged).
        timeout: request timeout in seconds. Default 300.
    """

    provider_key = "gemini"
    _api_version = "v1beta"
    # Normalized reasoning (off/on/max + native dicts) + the 050
    # ladder's live step: GET /v1beta/models/{id} is a targeted
    # one-model retrieve (unknown id -> HTTP 404). Declared through
    # the one capability object.
    capabilities = ProviderCapabilities(
        reasoning=True, supports_model_info_fetch=True,
        reasoning_text=True, supports_model_list=True,
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        allow_insecure_http: bool = False,
        allow_custom_base_url: bool = False,
        **_unused: Any,
    ) -> None:
        # Reject unknown kwargs so typos fail at construction
        # rather than at first call. See LLMProvider._reject_unknown_kwargs.
        self._reject_unknown_kwargs(_unused)
        super().__init__(
            timeout=timeout,
            stream_timeout=stream_timeout,
            stream_connect_timeout=stream_connect_timeout,
        )
        # `or ""` keeps the attribute `str` (validated below -- the
        # LLMKitAuthError guard fires on the empty string exactly as it did
        # on None).
        self.api_key: str = api_key or os.getenv(GEMINI_API_KEY) or ""
        if not self.api_key:
            raise LLMKitConfigurationError(
                "GEMINI_API_KEY is not set; pass api_key= or export the env var"
            )
        self.base_url = (
            base_url
            or os.getenv("GEMINI_BASE_URL")
            or _DEFAULT_BASE_URL
        ).rstrip("/")
        self.allow_insecure_http = allow_insecure_http
        # The base-url transport law: the API key must only ride to
        # the official endpoint family or a loopback host. A custom
        # host is refused unless confessed
        # (allow_custom_base_url=True); the confession logs loud.
        host = normalized_hostname(self.base_url)
        allowed = (
            host == "googleapis.com"
            or host.endswith(".googleapis.com")
            or is_loopback_hostname(host)
        )
        if not allowed:
            if not allow_custom_base_url:
                raise LLMKitConfigurationError(
                    f"refusing custom gemini base_url "
                    f"{self.base_url!r}: it is not the official "
                    "endpoint or a loopback host; pass "
                    "allow_custom_base_url=True to accept proxying the "
                    "API key to this host."
                )
            _log.warning(
                "gemini custom base_url %s accepted via "
                "allow_custom_base_url", self.base_url,
            )
        # Validate-then-allocate. The base class does not create
        # the httpx.Client eagerly; the subclass validates its config
        # first (API key, base URL) and only then creates the
        # transport, so a construction failure does not leak an open
        # connection pool.
        # Single-model fetch cache (bounded, oldest-first eviction)
        # with per-id single-flight locks: concurrent first calls pay
        # ONE round trip.
        self._fetch_info_cache: dict[str, ModelInfo] = {}
        self._fetch_inflight: dict[str, Any] = {}
        self._init_client()

    # -- headers ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "content-type": "application/json",
        }

    # -- shared twin wiring -----------------------------------------------

    def _complete_call_kwargs(
        self,
        model: str,
    ) -> tuple[str, dict[str, str], Callable[..., Any], Callable[..., ChatResponse]]:
        """Shared transport wiring for the complete/acomplete pair.

        Both twins pass identical url/headers/build/parse kwargs; the
        only divergence is the sync/async ``_do_*`` call, which each
        twin keeps. Returns ``(url, headers, build_payload,
        parse_response)``.
        """
        return (
            f"{self.base_url}/{self._api_version}/models/{_quote(model)}:generateContent",
            self._headers(),
            _build_chat_payload,
            _parse_response,
        )

    def _embed_call_kwargs(
        self,
        model: str,
        texts: list[str],
    ) -> tuple[str, list[str], Callable[..., Any], Callable[..., list[list[float]]]]:
        """The one single-vs-batch branch for the embed/aembed pair.

        One text -> the embedContent endpoint with its single-text
        payload/response callbacks (``texts[:1]``); multiple ->
        batchEmbedContents with the batch callbacks. Returns
        ``(url, texts, build_payload, parse_response)``; the twins keep
        their sync/async ``_do_*`` calls.
        """
        # Single text: use embedContent. Multiple: use batchEmbedContents.
        if len(texts) == 1:
            return (
                f"{self.base_url}/{self._api_version}/models/{_quote(model)}:embedContent",
                texts[:1],
                _build_embed_single_payload,
                _parse_embed_content_response,
            )
        return (
            f"{self.base_url}/{self._api_version}/models/{_quote(model)}:batchEmbedContents",
            texts,
            _build_embed_payload,
            _parse_embed_response,
        )

    # -- error handling ---------------------------------------------------

    def _http_error(self, resp: "httpx.Response", *, context: dict[str, Any] | None = None) -> LLMKitError:
        """Override for Gemini-specific error mapping.

        The body is read exactly once via ``_response_body``
        (shared by the prompt-block check and extraction via
        ``_code_and_message_from_body``), then status routing delegates to
        the base ``_map_http_error`` on the already-extracted primitives --
        so no error path re-parses ``resp.json()``. Behavior is unchanged:
        401/403 -> LLMKitAuthError; 429 -> the base billing algorithm (Gemini's
        error_taxonomy is empty: Google's RESOURCE_EXHAUSTED is a retryable
        rate-limit status -- RPM/TPM quota, free-tier exhaustion -- not a
        billing signal, so every Gemini 429 falls to LLMKitRateLimitError; a
        distinct billing code would be a data edit to the JSON, not a code
        change); a prompt-level safety block -> LLMKitProviderError; everything
        else -> the base default.
        """
        status = resp.status_code
        # Message hygiene: source the exception message from the
        # extracted error-message field, never the raw response body -- the
        # raw body can echo the request payload or carry a huge HTML error
        # page into the exception text. The body is parsed once here and
        # reused for both the prompt-block check and extraction.
        body = self._response_body(resp)
        if isinstance(body, dict):
            block_reason = _prompt_block_reason(body, self.provider_key)
            if block_reason:
                return LLMKitProviderError(
                    self.provider_key,
                    status,
                    f"prompt blocked: {block_reason}",
                )
        code, message = self._code_and_message_from_body(body, status)
        return self._map_http_error(status=status, code=code, message=message)

    # -- complete ---------------------------------------------------------

    def complete(self, request: "CompletionRequest") -> ChatResponse:
        # Empty-list validation lives in the orchestrator
        # (aop_complete); the "at least one non-system message" rule is
        # enforced by _build_chat_payload.
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        url, headers, build_payload, parse_response = (
            self._complete_call_kwargs(model)
        )
        resp = self._do_complete(
            model, messages,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        resp = _apply_include_reasoning(resp, include_reasoning)
        return resp

    # -- acomplete ---------------------------------------------------

    async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
        # Empty-list validation lives in the orchestrator
        # (aop_complete); the "at least one non-system message" rule is
        # enforced by _build_chat_payload.
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        url, headers, build_payload, parse_response = (
            self._complete_call_kwargs(model)
        )
        resp = await self._do_acomplete(
            model, messages,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        resp = _apply_include_reasoning(resp, include_reasoning)
        return resp

    # -- complete_stream --------------------------------------------------

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Stream chat completion from Gemini's streamGenerateContent."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        # Shared preflight (the openai/anthropic stream-prepare
        # precedent): payload build, the alt=sse URL, and the stream
        # timeout live in :func:`_gemini_stream_prepare`, shared with
        # acomplete_stream; this method supplies only the sync hooks.
        payload, url, timeout = _gemini_stream_prepare(
            self.base_url, self._api_version, model, messages,
            method="complete_stream",
            stream_connect_timeout=self.stream_connect_timeout,
            stream_timeout=self.stream_timeout,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed, stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        lc = StreamLifecycle(self.provider_key)
        # The shared stream skeleton: this method owns the
        # payload and the SSE wiring; the template owns the HTTP context,
        # error mapping, pump close (H3 -- the per-except-arm closes are
        # gone), and the truncated-chunk finally. Gemini buffers no tool
        # calls, so the final closure passes none.
        yield from stream_template(
            provider_key=self.provider_key,
            method="complete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=timeout,
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: iter_sse_lines(resp, provider_key=self.provider_key),
                step_fn=lambda evt: _step_gemini_sse_event(
                    evt.data, lc, self.provider_key,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _gemini_stream_final(lc),
            ),
        )

    # -- acomplete_stream -------------------------------------------

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async stream via SSE using aiter_sse_lines."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        # Shared preflight (the openai/anthropic stream-prepare
        # precedent), shared with complete_stream; this method
        # supplies only the async hooks.
        payload, url, timeout = _gemini_stream_prepare(
            self.base_url, self._api_version, model, messages,
            method="acomplete_stream",
            stream_connect_timeout=self.stream_connect_timeout,
            stream_timeout=self.stream_timeout,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed, stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        lc = StreamLifecycle(self.provider_key)
        async for chunk in astream_template(
            provider_key=self.provider_key,
            method="acomplete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.async_client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=timeout,
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: aiter_sse_lines(resp, provider_key=self.provider_key),
                step_fn=lambda evt: _step_gemini_sse_event(
                    evt.data, lc, self.provider_key,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _gemini_stream_final(lc),
            ),
        ):
            yield chunk

    # -- embed ------------------------------------------------------------

    def embed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        # The ABC signature carries input_type for the providers that
        # use it (gated client-side by supports_embed_input_type); the
        # Gemini API has no query/document concept, so a direct
        # provider-level call refuses typed instead of dropping the
        # value silently.
        if input_type is not None:
            raise LLMKitRequestError(
                f"gemini embed: input_type={input_type!r} is not "
                "supported (the Gemini embedding API has no "
                "query/document concept)")
        if not texts:
            return []
        url, call_texts, build_payload, parse_response = (
            self._embed_call_kwargs(model, texts)
        )
        result = self._do_embed(
            model, call_texts,
            url=url,
            headers=self._headers(),
            build_payload=build_payload,
            parse_response=parse_response,
        )
        return result

    async def aembed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        if input_type is not None:
            raise LLMKitRequestError(
                f"gemini aembed: input_type={input_type!r} is not "
                "supported (the Gemini embedding API has no "
                "query/document concept)")
        if not texts:
            return []
        url, call_texts, build_payload, parse_response = (
            self._embed_call_kwargs(model, texts)
        )
        result = await self._do_aembed(
            model, call_texts,
            url=url,
            headers=self._headers(),
            build_payload=build_payload,
            parse_response=parse_response,
        )
        return result

    # -- media doors: generate_image / generate_audio / speak / transcribe -
    # (spec 117: the typed media faces ride the completion envelope's
    # shapes; the direct transport call mirrors the embed doors --
    # status gate + http_error + parse_json at the call site.)

    def _generation_call_kwargs(self, model: str) -> tuple[str, dict[str, str]]:
        """URL + headers for the media-generation completion call
        (the image and music doors share the generateContent seam)."""
        return (
            f"{self.base_url}/{self._api_version}/models/{_quote(model)}{_GENERATION_ENDPOINT}",
            self._headers(),
        )

    def generate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Generate media on a ``generateContent`` completion; the
        generated bytes return on ``ChatResponse.media`` beside any
        prose the model wrote (spec 117).

        The wire rides the completion machinery's template
        (``_do_complete``) with an IMAGE-modality wrapper.
        ``options`` rides through the chat payload's own option
        validation. ``input`` present means the edit face: one
        inlineData part (the resolved bytes, their sniffed media
        type) rides beside the text part -- the engine is the
        resolver, the wire never re-sniffs.
        """
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini generate_image: text must be a non-empty "
                f"string, got {type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini generate_image: options must be a dict or "
                f"None, got {type(options).__name__}"
            )
        if input is not None:
            if not input:
                raise LLMKitRequestError(
                    "gemini generate_image: input must be non-empty "
                    "image bytes")
            if not input_mime:
                raise LLMKitRequestError(
                    "gemini generate_image: input_mime is required with "
                    "input (the engine hands the resolved pair)")
        messages = (
            [Message(Role.USER, [TextBlock(text),
                                 ImageBlock(data=input,
                                            media_type=input_mime or "")])]
            if input is not None else [Message(Role.USER, text)]
        )
        url, headers = self._generation_call_kwargs(model)
        resp = self._do_complete(
            model, messages,
            url=url,
            headers=headers,
            build_payload=_build_image_payload,
            parse_response=_parse_response,
            options=options,
        )
        if len(resp.media) != 1:
            raise LLMKitProviderError(
                self.provider_key, None,
                f"expected exactly one generated image, got "
                f"{len(resp.media)} (the typed image door claims one "
                "image face per response)",
            )
        return resp

    async def agenerate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Async twin of :meth:`generate_image` (the async template
        owns the transport). The ``input``/``input_mime`` pair is
        the edit face (the sync twin's law)."""
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini agenerate_image: text must be a non-empty "
                f"string, got {type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini agenerate_image: options must be a dict or "
                f"None, got {type(options).__name__}"
            )
        if input is not None:
            if not input:
                raise LLMKitRequestError(
                    "gemini agenerate_image: input must be non-empty "
                    "image bytes")
            if not input_mime:
                raise LLMKitRequestError(
                    "gemini agenerate_image: input_mime is required with "
                    "input (the engine hands the resolved pair)")
        messages = (
            [Message(Role.USER, [TextBlock(text),
                                 ImageBlock(data=input,
                                            media_type=input_mime or "")])]
            if input is not None else [Message(Role.USER, text)]
        )
        url, headers = self._generation_call_kwargs(model)
        resp = await self._do_acomplete(
            model, messages,
            url=url,
            headers=headers,
            build_payload=_build_image_payload,
            parse_response=_parse_response,
            options=options,
        )
        if len(resp.media) != 1:
            raise LLMKitProviderError(
                self.provider_key, None,
                f"expected exactly one generated image, got "
                f"{len(resp.media)} (the typed image door claims one "
                "image face per response)",
            )
        return resp

    def generate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Generate music on a ``generateContent`` completion; the
        generated audio returns on ``ChatResponse.media`` (spec 117).

        The music door rides the completion machinery's template
        (``_do_complete``) with an AUDIO-modality wrapper; the
        exactly-one law holds (the typed music door claims one audio
        face per response). ``options`` rides the chat payload's own
        option validation.
        """
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini generate_audio: text must be a non-empty "
                f"string, got {type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini generate_audio: options must be a dict or "
                f"None, got {type(options).__name__}"
            )
        url, headers = self._generation_call_kwargs(model)
        resp = self._do_complete(
            model, [Message(Role.USER, text)],
            url=url,
            headers=headers,
            build_payload=_build_music_payload,
            parse_response=_parse_response,
            options=options,
        )
        if len(resp.media) != 1:
            raise LLMKitProviderError(
                self.provider_key, None,
                f"expected exactly one generated audio, got "
                f"{len(resp.media)} (the typed music door claims one "
                "audio face per response)",
            )
        return resp

    async def agenerate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Async twin of :meth:`generate_audio` (the async template
        owns the transport)."""
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini agenerate_audio: text must be a non-empty "
                f"string, got {type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini agenerate_audio: options must be a dict or "
                f"None, got {type(options).__name__}"
            )
        url, headers = self._generation_call_kwargs(model)
        resp = await self._do_acomplete(
            model, [Message(Role.USER, text)],
            url=url,
            headers=headers,
            build_payload=_build_music_payload,
            parse_response=_parse_response,
            options=options,
        )
        if len(resp.media) != 1:
            raise LLMKitProviderError(
                self.provider_key, None,
                f"expected exactly one generated audio, got "
                f"{len(resp.media)} (the typed music door claims one "
                "audio face per response)",
            )
        return resp

    def speak(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> SynthesisResult:
        """Synthesize speech on a TTS model (spec 117).

        The wire rides one audio face (``responseModalities: AUDIO``
        plus the voice's seat inside ``speechConfig``); the response's
        single media part (raw PCM at the mime's rate) returns as the
        canonical :class:`~llmkit.types.SynthesisResult` (rate,
        duration). ``options`` accepts ``voice``; the
        local engine's pause/volume knobs have no wire face -- the
        unknown-option refusal names them.
        """
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini speak: text must be a non-empty string, got "
                f"{type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini speak: options must be a dict or None, "
                f"got {type(options).__name__}"
            )
        unknown = set(options or {}) - {"voice"}
        if unknown:
            raise LLMKitRequestError(
                f"gemini speak: unsupported option(s) {sorted(unknown)}; "
                "supported: voice"
            )
        voice_name = (options or {}).get("voice")
        if voice_name is not None and (
            not isinstance(voice_name, str) or not voice_name
        ):
            raise LLMKitRequestError(
                f"gemini speak: voice must be a non-empty string, "
                f"got {voice_name!r}"
            )
        url, headers, payload = self._speech_call_kwargs(model, text, voice_name)
        resp = self._transport.post(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise self.http_error(resp, context={"model": model})
        data = self._transport.parse_json(resp)
        mt, raw = _extract_media_part(self.provider_key, data)
        return _synthesis_result(self.provider_key, model, mt, raw)

    async def aspeak(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> SynthesisResult:
        """Async twin of :meth:`speak` (the async transport owns the call)."""
        if not isinstance(text, str) or not text:
            raise LLMKitRequestError(
                f"gemini aspeak: text must be a non-empty string, got "
                f"{type(text).__name__}"
            )
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini aspeak: options must be a dict or None, "
                f"got {type(options).__name__}"
            )
        unknown = set(options or {}) - {"voice"}
        if unknown:
            raise LLMKitRequestError(
                f"gemini aspeak: unsupported option(s) "
                f"{sorted(unknown)}; supported: voice"
            )
        voice_name = (options or {}).get("voice")
        if voice_name is not None and (
            not isinstance(voice_name, str) or not voice_name
        ):
            raise LLMKitRequestError(
                f"gemini aspeak: voice must be a non-empty string, "
                f"got {voice_name!r}"
            )
        url, headers, payload = self._speech_call_kwargs(model, text, voice_name)
        resp = await self._transport.apost(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise self.http_error(resp, context={"model": model})
        data = self._transport.parse_json(resp)
        mt, raw = _extract_media_part(self.provider_key, data)
        return _synthesis_result(self.provider_key, model, mt, raw)

    def _speech_call_kwargs(
        self, model: str, text: str, voice_name: str | None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """URL + headers + TTS payload (the voice face inside speechConfig)."""
        return (
            f"{self.base_url}/{self._api_version}/models/{_quote(model)}{_GENERATION_ENDPOINT}",
            self._headers(),
            _build_media_payload(model, text, voice_name=voice_name),
        )

    def transcribe(
        self, model: str, audio: "bytes | list[bytes]", *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Transcribe audio bytes with a speech-capable model (spec 117).

        ``options`` accepts ``language`` (the prompt steers the wire's
        transcription; the wire has no detection face, so the result
        echoes the requested language). A list input rides one request
        per item and the results keep the order.
        """
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini transcribe: options must be a dict or None, "
                f"got {type(options).__name__}"
            )
        unknown = set(options or {}) - {"language"}
        if unknown:
            raise LLMKitRequestError(
                f"gemini transcribe: unsupported option(s) "
                f"{sorted(unknown)}; supported: language"
            )
        language = (options or {}).get("language")
        if language is not None and not isinstance(language, str):
            raise LLMKitRequestError(
                f"gemini transcribe: language must be a string or None, "
                f"got {type(language).__name__}"
            )

        def _one(item: Any) -> TranscriptionResult:
            if isinstance(item, (bytes, bytearray)):
                if not item:
                    raise LLMKitRequestError(
                        "gemini transcribe: an audio item is empty"
                    )
            else:
                raise LLMKitRequestError(
                    f"gemini transcribe: audio items must be bytes, "
                    f"got {type(item).__name__}"
                )
            url, headers, payload = self._transcribe_call_kwargs(
                model, bytes(item), language
            )
            resp = self._transport.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise self.http_error(resp, context={"model": model})
            data = self._transport.parse_json(resp)
            return _transcription_result(self.provider_key, model, data, language)

        results = [_one(item) for item in (
            audio if isinstance(audio, list) else [audio]
        )]
        return results if isinstance(audio, list) else results[0]

    async def atranscribe(
        self, model: str, audio: "bytes | list[bytes]", *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Async twin of :meth:`transcribe` (one request per item,
        awaiting the async transport)."""
        if options is not None and not isinstance(options, dict):
            raise LLMKitRequestError(
                f"gemini atranscribe: options must be a dict or None, "
                f"got {type(options).__name__}"
            )
        unknown = set(options or {}) - {"language"}
        if unknown:
            raise LLMKitRequestError(
                f"gemini atranscribe: unsupported option(s) "
                f"{sorted(unknown)}; supported: language"
            )
        language = (options or {}).get("language")
        if language is not None and not isinstance(language, str):
            raise LLMKitRequestError(
                f"gemini atranscribe: language must be a string or None, "
                f"got {type(language).__name__}"
            )

        async def _one(item: Any) -> TranscriptionResult:
            if isinstance(item, (bytes, bytearray)):
                if not item:
                    raise LLMKitRequestError(
                        "gemini atranscribe: an audio item is empty"
                    )
            else:
                raise LLMKitRequestError(
                    f"gemini atranscribe: audio items must be bytes, "
                    f"got {type(item).__name__}"
                )
            url, headers, payload = self._transcribe_call_kwargs(
                model, bytes(item), language
            )
            resp = await self._transport.apost(
                url, json=payload, headers=headers
            )
            if resp.status_code >= 400:
                raise self.http_error(resp, context={"model": model})
            data = self._transport.parse_json(resp)
            return _transcription_result(self.provider_key, model, data, language)

        results = [await _one(item) for item in (
            audio if isinstance(audio, list) else [audio]
        )]
        return results if isinstance(audio, list) else results[0]

    def _transcribe_call_kwargs(
        self, model: str, audio: bytes, language: str | None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """URL + headers + STT payload (the audio rides inlineData; a
        language prompt steers the transcription)."""
        return (
            f"{self.base_url}/{self._api_version}/models/{_quote(model)}{_GENERATION_ENDPOINT}",
            self._headers(),
            _build_media_payload_for_audio_input(
                model,
                [Message(Role.USER, [AudioBlock(data=audio, media_type=_audio_container_mime(audio))])],
            language
            ),
        )

    # -- list_models ------------------------------------------------------

    def list_models_full(self) -> list[ModelInfo]:
        """GET /{self._api_version}/models — return full ModelInfo list."""
        # Double-checked listing build on the dedicated build
        # lock: only one thread pays the paginated network
        # listing; it is NOT ``self._lock`` (a stalled listing
        # must not block the per-request machinery), and cache
        # reads/writes stay on ``_cache_lock`` inside the helpers.
        cached = self._private_cached_models()
        if cached is not None:
            return cached
        with self._listing_lock:
            cached = self._private_cached_models()
            if cached is not None:
                return cached
            entries_raw: list[Any] = []
            url = f"{self.base_url}/{self._api_version}/models"
            # Follow nextPageToken until absent -- a truncated first
            # page silently under-reports the catalog. The walk is
            # bounded at 100 pages: a server that never clears its
            # token refuses typed (a broken listing endpoint must
            # not loop forever).
            page = 0
            while True:
                # The bound guards the door: at most 100 pages are
                # fetched; a page-101 request never fires.
                if page >= 100:
                    raise LLMKitProviderError(
                        self.provider_key, None,
                        "list_models_full: the server never "
                        "cleared nextPageToken in 100 pages")
                resp = self._transport.get(url, headers=self._headers())
                if resp.status_code >= 400:
                    raise self._http_error(resp)
                data = self._transport.parse_json(resp)
                if not isinstance(data, dict):
                    # Every response path refuses wrong-shaped bodies
                    # typed (the malformed-envelope law): a list or
                    # scalar listing page is a malformed envelope,
                    # never a bare AttributeError from .get.
                    raise LLMKitProviderError(
                        self.provider_key, resp.status_code,
                        f"list_models_full: expected a JSON object "
                        f"model listing, got {type(data).__name__}")
                models_field = data.get("models")
                if models_field is not None and not isinstance(
                        models_field, list):
                    raise LLMKitProviderError(
                        self.provider_key, resp.status_code,
                        f"list_models_full: 'models' must be a list, "
                        f"got {type(models_field).__name__}")
                entries_raw.extend(models_field or [])
                next_token = data.get("nextPageToken")
                if not next_token:
                    break
                page += 1
                # The url is REBUILT FROM SCRATCH here, so it
                # always needs "?": the page-1 url carries its own
                # separator, but a page-2+ rebuilt url has no query
                # yet -- inspecting the PREVIOUS separator writes
                # "&" where "?" belongs and pagination fails on
                # any catalog past two pages.
                url = (
                    f"{self.base_url}/{self._api_version}/models"
                    f"?pageToken={_quote(next_token)}"
                )
            # A tunedModels/ entry carries the tuned namespace, which
            # the models/{id} endpoint cannot resolve -- translated to
            # None and dropped here (its capability facts stay reachable
            # via the bundled rows at compose()). One malformed listing
            # ENTRY degrades alone: logged and skipped -- the discovery
            # path must not abort a whole paginated catalog on one bad
            # row (the envelope itself stays fail-loud).
            infos = []
            for e in entries_raw:
                try:
                    _t = translate_gemini_entry(
                        e, provider_key=self.provider_key,
                    )
                except LLMKitProviderError as exc:
                    _log.warning(
                        "gemini listing: skipped a malformed entry: %s", exc
                    )
                    continue
                if _t is not None:
                    infos.append(_t)
            self._set_cached_models(infos)
            # The cache keeps its own instances; every caller
            # hands out private copies of the just-built rows
            # (the private-copy law).
            return [self._private_info_copy(m) for m in infos]

    def fetch_model_info(self, model_id: str) -> ModelInfo | None:
        """Live metadata for ONE model via ``GET /{api_version}/models/{id}``.

        Failure honesty (the resolution ladder's law): 404 -> ``None`` (an honest
        negative); any other HTTP error or a transport failure RAISES, so
        "couldn't check" never masquerades as "not there". Cached per id
        on the instance, bounded; a negative is not cached.
        Single-flight so concurrent first calls pay ONE round
        trip.
        """
        with self._lock:
            hit = self._fetch_info_cache.get(model_id)
            if hit is not None:
                # The private-copy law: the cache never leaks its
                # instances.
                return self._private_info_copy(hit)
            flight = self._fetch_inflight.setdefault(
                model_id, threading.Lock())
        with flight:
            # The in-flight re-check: the first caller may have
            # stored the row while this one waited on the flight
            # lock.
            with self._lock:
                hit = self._fetch_info_cache.get(model_id)
                if hit is not None:
                    return self._private_info_copy(hit)
            # No pop in the holder's finally: the per-id flight
            # lock stays registered (the metadata seam's law) --
            # queued callers serialize behind the holder and
            # re-check the cache; popping a HELD lock here would
            # let a latecomer spin a second lock while a waiter
            # still holds the first (a duplicate /models/{id}
            # fetch).
            _idle_singleflight_sweep(self._fetch_inflight, self._lock)
            return self._fetch_model_info_uncached(model_id)

    def _fetch_model_info_uncached(self, model_id: str) -> ModelInfo | None:
        """One GET + translate + bounded cache store (see fetch_model_info)."""
        url = f"{self.base_url}/{self._api_version}/models/{_quote(model_id)}"
        resp = self._transport.get(url, headers=self._headers())
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise self._http_error(resp)
        entry = self._transport.parse_json(resp)
        info = translate_gemini_entry(entry, provider_key=self.provider_key)
        if info is None:
            # A tunedModels/ namespace id does not resolve through the
            # models/{id} endpoint: an honest negative (the 404 lane),
            # never cached.
            return None
        with self._lock:
            self._fetch_info_cache[model_id] = info
            while len(self._fetch_info_cache) > _FETCH_INFO_CACHE_MAX_ENTRIES:
                # FIFO by construction: a plain dict iterates insertion
                # order (guaranteed since Python 3.7), so next(iter(...))
                # is the OLDEST cached id — the first-set one, not a
                # recent hit.
                self._fetch_info_cache.pop(next(iter(self._fetch_info_cache)))
        # The cache keeps its own instance; the caller gets a
        # private copy (the private-copy law).
        return self._private_info_copy(info)