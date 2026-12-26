"""OpenAI provider.

Implements ``LLMProvider`` for OpenAI's chat completions and
embeddings APIs. Supports the standard ``/v1/chat/completions`` and
``/v1/embeddings`` endpoints and ``/v1/models`` for the model list.

Endpoints used:
* ``POST https://api.openai.com/v1/chat/completions`` -- chat
* ``POST https://api.openai.com/v1/embeddings``        -- embeddings
* ``GET  https://api.openai.com/v1/models``            -- list models

Auth: ``Authorization: Bearer <api_key>``.

The legacy sampling parameters (``temperature``, ``top_p``) are
fully supported on OpenAI's API. ``top_k`` is NOT supported by
OpenAI and is rejected with :class:`LLMKitRequestError`
(per-call caller-input taxonomy) with an unsupported-option hint
when passed through options.
The provider does not pre-flight sampling params like
``AnthropicProvider`` does, because OpenAI has not deprecated any
of its sampling parameters.
"""


from __future__ import annotations

from llmkit.request import CompletionRequest

import datetime

from llmkit.model_info_parse import SOURCE_LIVE

from typing import Any, AsyncGenerator, Generator, TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo

import os


from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)

from llmkit.provider import LLMProvider
from llmkit.capabilities import ProviderCapabilities
from llmkit.types import ChatResponse, StreamChunk
from llmkit.constants import OPENAI_API_KEY, OPENAI_BASE_URL
from llmkit.stream_pump import aiter_sse_lines, iter_sse_lines
from llmkit.stream_template import astream_template, stream_template, StreamHooks, build_stream_timeout, stream_http_error
from llmkit.providers.openai.convert import (
    _build_complete_payload,
    _build_embed_payload,
    _openai_response_to_chat,
    _parse_embed_response_wrapper,
)
from llmkit.providers.openai.sse import (
    _openai_stream_final,
    _openai_stream_prepare,
    _openai_stream_step,
)


# ---------------------------------------------------------------------------
# Tokenizer routing (exact_tokens) -- one home for the encoding choice
# ---------------------------------------------------------------------------

# Model prefixes that resolve to the o200k encoding; anything else
# falls back to cl100k (the 4/3.5 generation).
_O200K_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-5", "gpt-4o", "chatgpt-4o", "o1", "o3", "o4",
)
_ENCODING_O200K = "o200k_base"
_ENCODING_CL100K = "cl100k_base"


def _degrade_include_reasoning(include_reasoning: bool | None) -> str | None:
    """THE HONEST DEGRADE: chat completions exposes no thinking text,
    so include_reasoning=True can never be honored -- but the
    reasoning EFFORT still rides (reasoning= sets the effort) and the
    ask DEGRADES with a named note instead of refusing. None and
    False need nothing and pass (False strips, None never strips --
    the strip law unchanged)."""
    if include_reasoning is True:
        return ("include_reasoning=True is not honored on openai "
                "chat completions (no thinking text is returned); "
                "the reasoning effort still rides -- the Responses "
                "API (a future transport) restores the text")
    return None


class OpenAIProvider(LLMProvider):
    """OpenAI chat + embeddings provider.

    Config:
        api_key: OpenAI API key. Falls back to ``OPENAI_API_KEY``.
        base_url: API root. Default ``https://api.openai.com``.
        timeout: request timeout in seconds. Default 300.
        organization: optional ``OpenAI-Organization`` header value.
    """

    provider_key = "openai"
    # Normalized reasoning (off/on/max + native dicts)
    # REASONING_TEXT IS FALSE: chat completions never returns thinking
    # text -- the ask DEGRADES (the effort still rides), never refuses
    # The cached list call is the ladder's live-list source.
    capabilities = ProviderCapabilities(
        reasoning=True, reasoning_text=False, supports_model_list=True)

    def _degraded_reasoning_note(self, request: Any) -> "str | None":
        """The frozen seam: the honest-degrade note for THIS
        request (None when there is nothing to degrade).

        The class declaration is the read: a reasoning_text=True
        wire carries the text, nothing degrades (the note is the
        degradation of an un-honored ask); the chat wire declares
        False and degrades with the note."""
        if self.capabilities.reasoning_text:
            return None
        return _degrade_include_reasoning(request.include_reasoning)

    def _with_reasoning_note(self, resp: "ChatResponse",
                             note: "str | None") -> "ChatResponse":
        """complete/acomplete: the note rides the response's raw
        (the debug surface callers already read) -- honest,
        never a refusal."""
        if note and resp is not None:
            resp.raw = dict(resp.raw or {})
            resp.raw["degraded_reasoning"] = note
        return resp

    def _noted_final(self, chunk: "StreamChunk | None",
                     note: "str | None") -> "StreamChunk | None":
        """The streams' face: the note rides the final chunk's
        raw (None chunk = nothing to stamp)."""
        if note and chunk is not None:
            chunk.raw = dict(chunk.raw or {})
            chunk.raw["degraded_reasoning"] = note
        return chunk



    # -- family hook seams ---------------------------------------------

    # The hook law: the four chat faces are the FAMILY's -- the base's
    # bodies are their only homes. An OpenAI-compatible subclass
    # specializes the wire identity by overriding these seams, never
    # by copying a chat body (the body-copy is the drift trap).

    def _chat_callables(self) -> tuple[Any, Any]:
        """The template callables for the chat faces:
        (payload builder, response parser)."""
        return (_build_complete_payload, _openai_response_to_chat)

    def _reasoning_face(self, request: "CompletionRequest") -> Any:
        """The pre-face, computed before the wire call: the base
        computes the degrade note; a text-carrying subclass may run
        its per-model guard instead and return its own handle."""
        return self._degraded_reasoning_note(request)

    def _chat_response_post_face(
        self, resp: ChatResponse, request: "CompletionRequest",
        handle: Any) -> ChatResponse:
        """The response post-face: a truthy handle stamps the note
        under the shared raw key; None rides through."""
        return self._with_reasoning_note(resp, handle)

    def _chunk_final_face(
        self, chunk: "StreamChunk | None", request: "CompletionRequest",
        handle: Any) -> "StreamChunk | None":
        """The final-chunk post-face, the stream twins' one home:
        a truthy handle stamps the note onto the final chunk."""
        return self._noted_final(chunk, handle)

    def _stream_prepare_kwargs(
        self, request: "CompletionRequest", handle: Any,
    ) -> dict[str, Any]:
        """Extra kwargs for the shared stream prepare."""
        return {}

    def _stream_step_kwargs(
        self, request: "CompletionRequest", handle: Any,
    ) -> dict[str, Any]:
        """Extra kwargs for the stream step."""
        return {}

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        allow_insecure_http: bool = False,
        organization: str | None = None,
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
        resolved_key = api_key or os.getenv(OPENAI_API_KEY)
        if not resolved_key:
            raise LLMKitConfigurationError(
                "OPENAI_API_KEY is not set; pass api_key= or export the env var"
            )
        resolved_base = (
            base_url
            or os.getenv(OPENAI_BASE_URL)
            or "https://api.openai.com"
        )
        self.api_key = resolved_key
        self.base_url = resolved_base.rstrip("/")
        self.allow_insecure_http = allow_insecure_http
        self.organization = organization
        # Validate-then-allocate (see gemini.py).
        self._init_client()

    # -- headers --------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        """Build the standard request headers."""
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "content-type": "application/json",
        }
        if self.organization:
            h["OpenAI-Organization"] = self.organization
        return h

    # -- complete -------------------------------------------------------

    def complete(self, request: "CompletionRequest") -> ChatResponse:
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        handle = self._reasoning_face(request)
        build_payload, parse_response = self._chat_callables()
        resp = self._do_complete(
            model, messages,
            url=f"{self.base_url}/v1/chat/completions",
            headers=self._headers(),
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
        return self._chat_response_post_face(resp, request, handle)

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Stream chat completion from OpenAI.

        OpenAI streams via Server-Sent Events. Each ``data:`` line
        carries a JSON object with ``choices[0].delta.content`` for
        text deltas; the stream terminates with ``data: [DONE]``.

        The final ``usage`` block arrives on the last chunk by
        default (``stream_options.include_usage`` is set
        automatically).

        Streaming-with-tools: tool calls are accumulated by
        ``tool_calls[i].index`` (OpenAI may stream multiple tool
        calls in parallel). On ``finish_reason: "tool_calls"``,
        each tool call's accumulated ``function.arguments`` JSON
        is parsed (via ``partialjson`` for defensive cut-off
        handling) and emitted in the final ``[DONE]`` chunk as
        a list of ``ToolCall`` objects. The caller never sees
        partial JSON.

        ``partialjson`` is only imported when ``tools=`` is
        supplied; the deferred import raises
        :class:`LLMKitNotSupportedError` only when tools are actually
        requested and partialjson is missing.
        """
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        handle = self._reasoning_face(request)
        # Shared preflight: message validation, the deferred
        # partialjson import, payload build, URL, and stream-state init
        # live in :func:`_openai_stream_prepare`, shared with
        # acomplete_stream. The stream skeleton (HTTP context, 4xx body
        # read, pump drive, error mapping, truncated-chunk finally) is
        # the shared template; this method supplies only
        # OpenAI's hooks.
        (partialjson, payload, url, state) = _openai_stream_prepare(
            self.provider_key, self.base_url,
            model, messages,
            method="complete_stream",
            **self._stream_prepare_kwargs(request, handle),
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop, reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        step_kwargs = self._stream_step_kwargs(request, handle)
        yield from stream_template(
            provider_key=self.provider_key,
            method="complete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=build_stream_timeout(self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: iter_sse_lines(
                    resp, provider_key=self.provider_key),
                step_fn=lambda line: _openai_stream_step(
                    line,
                    state=state,
                    partialjson_module=partialjson,
                    provider_key=self.provider_key,
                    **step_kwargs,
                ),
                stop_after=lambda: state["lifecycle"].clean_exit,
                lifecycle=state["lifecycle"],
                final_chunk_fn=lambda: self._chunk_final_face(
                    _openai_stream_final(state, partialjson),
                    request, handle),
            ),
        )
    # -- embed ----------------------------------------------------------

    def embed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        result = self._do_embed(
            model, texts,
            url=f"{self.base_url}/v1/embeddings",
            headers=self._headers(),
            build_payload=_build_embed_payload,
            parse_response=_parse_embed_response_wrapper,
            input_type=input_type,
        )
        return result

    # -- acomplete -------------------------------------------------

    async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
        """Async version of :meth:`complete`."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        handle = self._reasoning_face(request)
        build_payload, parse_response = self._chat_callables()
        resp = await self._do_acomplete(
            model, messages,
            url=f"{self.base_url}/v1/chat/completions",
            headers=self._headers(),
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
        return self._chat_response_post_face(resp, request, handle)

    # -- acomplete_stream ------------------------------------------

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async streaming version of :meth:`complete_stream`.

        ``partialjson`` import is deferred until tools are
        actually requested -- mirrors the sync path.
        """
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        reasoning = request.reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        handle = self._reasoning_face(request)
        # Shared preflight, then the shared stream
        # skeleton with the async hooks.
        (partialjson, payload, url, state) = _openai_stream_prepare(
            self.provider_key, self.base_url,
            model, messages,
            method="acomplete_stream",
            **self._stream_prepare_kwargs(request, handle),
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop, reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        step_kwargs = self._stream_step_kwargs(request, handle)
        async for chunk in astream_template(
            provider_key=self.provider_key,
            method="acomplete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.async_client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=build_stream_timeout(self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: aiter_sse_lines(
                    resp, provider_key=self.provider_key),
                step_fn=lambda line: _openai_stream_step(
                    line,
                    state=state,
                    partialjson_module=partialjson,
                    provider_key=self.provider_key,
                    **step_kwargs,
                ),
                stop_after=lambda: state["lifecycle"].clean_exit,
                lifecycle=state["lifecycle"],
                final_chunk_fn=lambda: self._chunk_final_face(
                    _openai_stream_final(state, partialjson),
                    request, handle),
            ),
        ):
            yield chunk

    # -- embed ----------------------------------------------------------

    async def aembed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        """Async version of :meth:`embed`."""
        if not texts:
            return []
        result = await self._do_aembed(
            model, texts,
            url=f"{self.base_url}/v1/embeddings",
            headers=self._headers(),
            build_payload=_build_embed_payload,
            parse_response=_parse_embed_response_wrapper,
            input_type=input_type,
        )
        return result

    # -- list_models ----------------------------------------------------

    def exact_tokens(self, text: str, model: str | None = None) -> int:
        """Exact count via the local tiktoken tokenizer.

        Free and instant: OpenAI publishes its tokenizers, so the
        exact tier is a local encode. ``model`` picks the encoding
        (o200k for gpt-4o+/gpt-5/o-series, cl100k for the 4/3.5
        generation); ``None`` defaults to o200k (the current family).
        """
        try:
            import tiktoken
        except ImportError as e:
            raise LLMKitNotSupportedError(
                provider=self.provider_key,
                capability="exact_tokens",
                hint="the tiktoken package is not installed (pip install tiktoken); "
                     "estimate_tokens() needs no extra package",
            ) from e

        if not isinstance(text, str):
            # The caller-input taxonomy: exact_tokens() takes prose.
            raise LLMKitRequestError(
                f"exact_tokens() expected str, got {type(text).__name__}")
        m = (model or "").split("/", 1)[-1].lower()
        # Boundary-safe prefix match via the module's public door
        # (bundled_prefix_matches -> ModelInfoLookup.prefix_matches;
        # the loader and pricing follow the same rule -- no inline
        # copy here).
        from llmkit.model_info import bundled_prefix_matches
        o200k = any(
            bundled_prefix_matches(self.provider_key, p, m)
            for p in _O200K_MODEL_PREFIXES
        )
        if o200k or not m:
            enc = tiktoken.get_encoding(_ENCODING_O200K)
        else:
            enc = tiktoken.get_encoding(_ENCODING_CL100K)
        return len(enc.encode(text, disallowed_special=()))

    def list_models_full(self) -> list["ModelInfo"]:
        """Return the full model metadata in canonical ModelInfo shape.

        Hits ``GET /v1/models`` once per provider instance. The
        payload is cached on the instance. Each entry is translated
        via :func:`llmkit.models.translate_openai_entry`.
        """
        from llmkit.models import translate_openai_entry

        # Double-checked lock around the lazy
        # cache init.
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
            container = data.get("data")
            if container is not None and not isinstance(container, list):
                # parse_json guarantees the BODY is an object, not
                # each field: a truthy non-list container row would
                # crash list() or mis-iterate below (the vllm sibling
                # carries the same gate, same class).
                raise LLMKitProviderError(
                    self.provider_key, None,
                    f"listing container is {type(container).__name__}, "
                    "not a list (malformed payload)")
            entries_raw = list(container or [])
            infos = [translate_openai_entry(e, provider_key=self.provider_key)
                     for e in entries_raw]
            # Every LIVE listing row stamps source/fetched_at: the
            # live-source fact is not conditional on an optional
            # translate-time field (the vllm sibling rides the same
            # law).
            fetched_at = (
                datetime.datetime.now(datetime.timezone.utc).isoformat()
            )
            for info in infos:
                info.source = SOURCE_LIVE
                info.fetched_at = fetched_at
            self._set_cached_models(infos)
            # The cache keeps its own instances; every caller
            # hands out private copies of the just-built rows
            # (the private-copy law).
            return [self._private_info_copy(m) for m in infos]

    # -- lifecycle ------------------------------------------------------
    # close() is provided by LLMProvider base class.
