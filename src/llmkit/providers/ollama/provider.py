"""Ollama provider.

Speaks the canonical ``Message`` / ``complete()`` shape over the
Ollama HTTP API.

Endpoints used:
* ``POST /api/chat``       -- chat completions (with optional images)
* ``POST /api/embed``      -- batch embeddings
* ``GET  /api/tags``       -- list installed models
* ``POST /api/generate``   -- exact token counts (``exact_tokens`` probes
  a loaded server model with ``num_predict=1``)

Single-prompt completion requests map to ``/api/chat`` with a
one-message list; ``/api/generate`` serves only the token-count tier.

The models-API face (the full-listing walk with its ``POST
/api/show`` fan-out + the single-model live fetch) lives in the
sibling mixin (``models_api.py``) that ``OllamaProvider`` composes on.
"""


from __future__ import annotations

from llmkit.request import CompletionRequest
from llmkit.finish_reason import normalize_finish_reason

from typing import Any, AsyncGenerator, Callable, Generator, TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo

import asyncio
import os

import httpx

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
)
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_template import _preflight, astream_template, stream_template, StreamHooks, build_stream_timeout, stream_http_error
from llmkit.messages import Message
from llmkit.provider import LLMProvider, _apply_include_reasoning
from llmkit.capabilities import ProviderCapabilities
from llmkit.types import ChatResponse, ResponseSchema, StreamChunk, ToolCall
from llmkit.provider_billing import is_billing_signal
from llmkit.providers.ollama.convert import (
    _ollama_response_to_chat,
)
from llmkit.providers.ollama.models_api import OllamaModelsApi, _API_TAGS_PATH
from llmkit.providers.ollama.payload import (
    _build_chat_payload,
    _build_complete_payload,
    _build_embed_payload,
    _parse_embed_basic,
    _parse_stream_line,
)
from llmkit.stream_pump import aiter_ndjson_lines, iter_ndjson_lines

#: Ollama API endpoint paths: the chat/embed/generate set lives here;
#: the tags + show paths ride models_api.py (their faces' home).
_API_CHAT_PATH = "/api/chat"
_API_EMBED_PATH = "/api/embed"
_API_GENERATE_PATH = "/api/generate"

#: Cloud-model tag conventions: the live ``model:cloud`` tag and the
#: older ``-cloud`` suffix form.
_CLOUD_MODEL_TAG = "cloud"
_CLOUD_MODEL_TAG_SUFFIX = "-cloud"

#: Default ``/api/show`` fan-out concurrency (OLLAMA_SHOW_CONCURRENCY
#: overrides).
_DEFAULT_SHOW_CONCURRENCY = 3

#: ``num_predict`` cap for the ``exact_tokens`` probe (a real generate
#: call that must not generate anything beyond the count).
_EXACT_TOKENS_PROBE_NUM_PREDICT = 1



def _is_cloud_model(model: str) -> bool:
    """Return True when an Ollama model id is a Cloud model.

    Cloud models are identified by the ``cloud`` tag (the live
    server convention is ``model:cloud`` -- glm-5.3:cloud,
    kimi-k2.7-code:cloud; the older ``-cloud`` suffix form, e.g.
    gpt-oss:120b-cloud, is also accepted). Without a tag, the whole
    id is the tag. A local model that happens to be tagged ``cloud``
    is misgated -- an accepted tradeoff for a fail-loud gate.

    This is a provider-level routing concern (the gate selects which
    requests the provider refuses to send), not a payload-conversion
    detail.
    """
    tag = model.rsplit(":", 1)[-1] if ":" in model else model
    return tag in (_CLOUD_MODEL_TAG,) or tag.endswith(_CLOUD_MODEL_TAG_SUFFIX)


def _cloud_gate_caps(model: str) -> dict[str, Any]:
    """The cloud gate's capability read: the resolution ladder's
    live step (one targeted /api/show on a cache miss), fail-closed
    on a typed library failure (no flag means the gate refuses; the
    warning leaves the diagnostic trail; anything else is a
    programming error and surfaces)."""
    from llmkit.model_resolve import resolve

    _base = model.split(":")[0]
    try:
        _info = resolve("ollama", _base)
        return (_info.capabilities if _info is not None else None) or {}
    except LLMKitError as e:
        from llmkit.diagnostics import log_warning

        log_warning(
            f"ollama cloud gate: resolve({_base!r}) failed ({e}); "
            "treating as no structured_output capability (fail-closed)"
        )
        return {}


def _refuse_cloud_structured(model: str, caps: dict[str, Any]) -> None:
    """Raise the typed refusal when the model's metadata carries no
    structured_output capability (the metadata flag is the library's
    promise; the per-call override is the consumer's)."""
    if not caps.get("structured_output"):
        raise LLMKitNotSupportedError(
            provider="ollama",
            capability=f"structured outputs on cloud model {model!r}",
            hint=(
                "This model has no structured_output metadata "
                "(Ollama Cloud's historical failure mode is "
                "SILENT IGNORE -- 200 OK with non-JSON text). If "
                "you have verified this model honors format "
                "yourself, pass structured_output=True on the "
                "call to override; the metadata flag is the "
                "library's promise, the override is yours."
            ),
        )


async def _acheck_cloud_structured_output(
    model: str,
    format_schema: dict[str, Any] | ResponseSchema | None,
    structured_output_override: bool | None = None,
) -> None:
    """Async twin of the cloud gate: the live step's /api/show rides
    a worker thread (the event loop and every task on it never block
    the fetch); the refusal face is the sync gate's own."""
    if format_schema is not None and _is_cloud_model(model) \
            and not structured_output_override:
        # Capability is PER-MODEL: the twin reads the same per-model
        # metadata the sync gate reads.
        _caps = await asyncio.to_thread(_cloud_gate_caps, model)
        _refuse_cloud_structured(model, _caps)


def _check_cloud_structured_output(
    model: str,
    format_schema: dict[str, Any] | ResponseSchema | None,
    structured_output_override: bool | None = None,
) -> None:
    """Fail loud when a ``format_schema`` targets a Cloud model.

    Ollama Cloud does not support structured outputs, and its
    failure mode is SILENT IGNORE (200 OK with non-JSON text, no
    error -- verified via ollama/ollama#16563, #15260, #10937). A
    silent ignore violates the library contract, so the gate raises
    up front instead of sending a request whose result we know we
    cannot trust. The gate starts working automatically once Ollama
    ships the backend -- it is keyed off the tag convention, not a
    hard-coded model list.

    The gate itself can run the resolution ladder's live step (an
    HTTP ``/api/show`` fetch for the model id) when no resolved
    model_info exists yet: a structured-output request to a cloud
    model without a pre-resolved row pays that round trip before
    the refusal. Cost is one targeted metadata GET, not a
    completion call.

    The gate runs at the top of all four complete/stream variants
    (sync+async), in identical order everywhere -- before payload
    building AND before the empty-messages check.
    """
    if format_schema is not None and _is_cloud_model(model) \
            and not structured_output_override:
        # Capability is PER-MODEL: the guard reads per-model
        # metadata (structured_output capability, tag-stripped),
        # and the consumer's structured_output=True override
        # asserts a tested capability the data lacks.
        # glm-5.3:cloud, minimax-m3:cloud, and kimi-k2.7-code:cloud
        # do NOT honor the format field (plain prose under
        # format_schema with the override forcing the call through)
        # -- the silent-ignore failure mode
        # holds on those routes; the flags stay honestly OFF in the
        # data rows (only the qwen3.8/qwen3.5 rows carry
        # structured_output, and their probes pass).
        _caps = _cloud_gate_caps(model)
        _refuse_cloud_structured(model, _caps)

    # The read and the refusal are the shared helpers' face: the
    # async twin (_acheck_cloud_structured_output) composes the exact
    # same gate through them, with its live step off the event loop.



def _step_ollama_stream_line(
    line: str,
    provider_key: str,
    lc: StreamLifecycle,
    pending_tool_calls: list[Any],
    include_reasoning: bool | None = None,
) -> Generator[StreamChunk, None, None]:
    """Per-line Ollama streaming step (shared sync/async).

    Driven by the pump combinator (:func:`llmkit.stream_pump.pump` /
    :func:`llmkit.stream_pump.apump`). Ollama uses NDJSON (one JSON
    object per line), so the step function does the JSON decode and
    semantic extraction.

    On the final snapshot (``is_done``) it marks the lifecycle clean-exit and
    yields the terminal chunk (``final=True``) carrying finish_reason, usage,
    and accumulated tool_calls; the pump's ``stop_after=lc.clean_exit`` then
    stops iteration. Non-final snapshots yield only when there is new
    text OR a reasoning delta (thinking chunks ride ``reasoning``
    whenever ``include_reasoning`` is not False, so the consumer sees
    the model's thinking stream instead of a silent stall; the skip
    applies to empty chunks with neither face).
    """
    delta, finish_reason, usage, data, is_done, tcs = _parse_stream_line(
        provider_key, line,
    )
    pending_tool_calls.extend(tcs)
    # Think deltas ride chunk.reasoning whenever include_reasoning
    # is not False -- None preserves (the caller did not opt
    # out); explicit False strips. Content deltas stay
    # byte-identical.
    reasoning_delta: str | None = None
    if include_reasoning is not False:
        _msg = data.get("message")
        if isinstance(_msg, dict):
            # The same typed envelope law the non-stream translate
            # carries: thinking is string-or-absent.
            _thinking = _msg.get("thinking")
            if _thinking is not None and not isinstance(_thinking, str):
                raise LLMKitProviderError(
                    provider_key, None,
                    f"message thinking is {type(_thinking).__name__}, not a "
                    "string (malformed envelope)",
                )
            reasoning_delta = _thinking or None
    if is_done:
        lc.mark_clean_exit()
        yield StreamChunk(
            text=delta,
            raw=data,
            finish_reason=normalize_finish_reason(
                provider_key, finish_reason, bool(pending_tool_calls)),
            usage=usage,
            tool_calls=pending_tool_calls,
            final=True,
            reasoning=reasoning_delta,
        )
    elif delta or reasoning_delta:
        yield StreamChunk(text=delta, raw=data, reasoning=reasoning_delta)


def _ollama_stream_final(
    lc: StreamLifecycle,
    pending_tool_calls: list[ToolCall],
) -> "StreamChunk | None":
    """The finally contract for Ollama's stream pair.

    The truncated-marker closure the stream template calls from its
    finally: detect the exit cause via the shared lifecycle helper
    (note_finally_exception), then -- when the
    stream ended without ``done`` and no typed error was raised --
    build the truncated=True marker carrying accumulated tool calls.
    Returns the chunk or None; the template yields it.
    """
    lc.note_finally_exception()
    return lc.truncated_final_chunk(pending_tool_calls)


class OllamaProvider(OllamaModelsApi, LLMProvider):
    """Ollama-backed provider.

    Config:
        base_url: Ollama base URL. Falls back to ``OLLAMA_BASE_URL``
            env var, then ``http://localhost:11434``.
        api_key: Bearer token. Falls back to ``OLLAMA_API_KEY``;
            None (the default) leaves requests unauthenticated.
        timeout: request timeout in seconds. Default 300.
        stream_timeout: mid-stream stall fence -- the max gap between
            consecutive wire events, in seconds. Default 900.
        stream_connect_timeout: connection + header-phase fence, in
            seconds. Default 5.
        allow_insecure_http: permit plain ``http://`` against remote
            hosts (the scheme law refuses insecure non-loopback by
            default).
        show_concurrency: worker width for concurrent ``/api/show``
            fetches during listing. None reads ``OLLAMA_SHOW_CONCURRENCY``
            when set, else the class default.
    """

    provider_key = "ollama"

    #: Ollama's ``/api/show`` ``capabilities`` array is authoritative AND
    #: complete -- a flag the array does not list is genuinely absent.
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        allow_insecure_http: bool = False,
        show_concurrency: int | bool | None = None,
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
        resolved_base = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        )
        self.base_url = resolved_base.rstrip("/")
        # Per-model /api/show cache for fetch_model_info -- the
        # live step's targeted fetch. Guarded by self._lock alongside the
        # full-list cache; a second resolve (e.g. a route swap)
        # must not re-pay the round trip.
        # /api/show cache rows ride (stored_at, info) tuples: the TTL
        # read face (models_api) drops an entry older than
        # _SHOW_INFO_TTL_S, positive or 404-negative alike.
        self._show_info_cache: dict[
            str, "tuple[float, ModelInfo | None]"
        ] = {}
        # Per-id single-flight locks for fetch_model_info
        self._show_inflight: dict[str, Any] = {}
        # API key for Ollama cloud service. None for local Ollama (no auth).
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")
        self.allow_insecure_http = allow_insecure_http
        # The /api/show fan-out concurrency: a constructor kwarg
        # with an OLLAMA_SHOW_CONCURRENCY env override and a default
        # of 3. None = "not set" so the env var can fill in; an int
        # (including 1 for fully-serial) is used as-is. A
        # non-positive int is a programming error and raises rather
        # than silently clamping.
        if show_concurrency is None:
            env = os.getenv("OLLAMA_SHOW_CONCURRENCY")
            try:
                show_concurrency = int(env) if env else _DEFAULT_SHOW_CONCURRENCY
            except ValueError:
                raise LLMKitConfigurationError(
                    f"OLLAMA_SHOW_CONCURRENCY must be an integer, got {env!r}"
                ) from None
        # bool subclasses int (True rides 1 past a < 1 guard) and a
        # non-int crashes the pool with a bare TypeError later: the
        # standing number law reads both here -- a worker count is a
        # real int >= 1, refused typed at the boundary like every
        # other count face.
        if isinstance(show_concurrency, bool):
            raise LLMKitConfigurationError(
                f"OllamaProvider: show_concurrency must be an int >= 1, "
                f"got a bool ({show_concurrency})"
            )
        if not isinstance(show_concurrency, int):
            raise LLMKitConfigurationError(
                f"OllamaProvider: show_concurrency must be an int >= 1, "
                f"got {type(show_concurrency).__name__}"
            )
        if show_concurrency < 1:
            raise LLMKitConfigurationError(
                f"OllamaProvider: show_concurrency must be an int >= 1, "
                f"got {show_concurrency}"
            )
        self._show_concurrency = show_concurrency
        # Validate-then-allocate (see gemini.py).
        self._init_client()

    def _headers(self) -> dict[str, str]:
        """Return request headers. Includes Bearer auth if api_key is set."""
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # -- shared twin preflights -------------------------------------------

    def _complete_preflight(
        self,
        model: str,
        format_schema: dict[str, Any] | "ResponseSchema" | None,
        structured_output: bool | None,
        *,
        run_gate: bool = True,
    ) -> tuple[
        str,
        dict[str, str],
        "Callable[..., Any]",
        "Callable[..., ChatResponse]",
    ]:
        """Shared preflight for complete/acomplete: the cloud gate +
        the transport wiring (url/headers/build/parse kwargs).

        The gate rides THIS preflight -- omission-proof: every
        variant passes through here, so a new caller cannot skip
        it (the gate beats the empty-message error in all four
        variants). ``run_gate=False`` exists for the async twins
        only: their loop-safe preamble awaited the gate's async
        twin off the loop, and the sync read would block the event
        loop on the same cold resolve. The twins keep their
        sync/async ``_do_*`` calls and the per-twin reasoning
        strip.
        """
        if run_gate:
            _check_cloud_structured_output(
                model, format_schema, structured_output,
            )
        return (
            f"{self.base_url}{_API_CHAT_PATH}",
            self._headers(),
            _build_complete_payload,
            _ollama_response_to_chat,
        )

    def _stream_preflight(
        self,
        model: str,
        messages: list[Message],
        *,
        method: str,
        format_schema: dict[str, Any] | "ResponseSchema" | None,
        structured_output: bool | None,
        options: dict[str, Any] | None,
        tools: list[Any] | None,
        tool_choice: Any,
        seed: int | None,
        stop: list[str] | None,
        reasoning: str | dict[str, Any] | None,
        output_cap: int | None,
        model_info: "ModelInfo | None",
        run_gate: bool = True,
    ) -> tuple[dict[str, Any], str, StreamLifecycle, list[ToolCall]]:
        """Payload build, URL, lifecycle, and the pending-tool-calls
        accumulator in one place; the cloud gate rides HERE first
        (omission-proof: the gate beats the empty-message error and
        the payload build; ``run_gate=False`` exists for the async
        twins only -- their loop-safe preamble awaited the gate's
        async twin off the event loop), and the twins supply only
        their sync/async hooks to the stream template (the client,
        the line iterator, and the method name).
        """
        if run_gate:
            _check_cloud_structured_output(
                model, format_schema, structured_output,
            )
        url = f"{self.base_url}{_API_CHAT_PATH}"
        # Validate before the payload build; the gate above keeps
        # its documented first position (the ordering pin).
        _preflight(method, messages)
        payload = _build_chat_payload(
            model, messages, stream=True, options=options,
            format_schema=format_schema, tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop, reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
        lc = StreamLifecycle(self.provider_key)
        pending_tool_calls: list[ToolCall] = []
        return payload, url, lc, pending_tool_calls

    def _embed_preflight(
        self,
    ) -> tuple[
        str,
        dict[str, str],
        "Callable[..., Any]",
        "Callable[..., list[list[float]]]",
    ]:
        """Shared wiring for embed/aembed: the twins keep their
        sync/async ``_do_*`` calls; the count invariant is enforced by
        the orchestrator's return-site check."""
        return (
            f"{self.base_url}{_API_EMBED_PATH}",
            self._headers(),
            _build_embed_payload,
            _parse_embed_basic,
        )

    def _tags_models_field(self, data: dict[str, Any]) -> list[Any]:
        """The /api/tags ``models`` shape guard, three levels:

        the BODY must be an object, the ``models`` FIELD a list;
        every ROW must be an object -- a scalar row would crash the
        callers' ``m.get(name)`` reads with a raw AttributeError.
        Any violation raises the typed LLMKitProviderError
        (list_models and list_models_full previously carried the same
        validation twice).
        """
        if not isinstance(data, dict):
            raise LLMKitProviderError(
                self.provider_key, None,
                f"Ollama /api/tags returned a non-object body "
                f"({type(data).__name__}); expected a JSON object",
            )
        models = data.get("models", [])
        if models is None or not isinstance(models, list):
            raise LLMKitProviderError(
                self.provider_key, None,
                f"Ollama /api/tags returned a malformed 'models' field "
                f"({type(models).__name__}); expected a list",
            )
        bad = [m for m in models if not isinstance(m, dict)]
        if bad:
            # A scalar row would crash the callers' m.get(name) reads:
            # malformed payload, refuse typed.
            raise LLMKitProviderError(
                self.provider_key, None,
                f"Ollama /api/tags models entry is {type(bad[0]).__name__}, "
                "not an object (malformed payload)",
            )
        return models

    # -- complete -------------------------------------------------------

    # Ollama supports the thinking capability -- ``think`` is a
    # top-level request field; the per-call structured_output override
    # is read by the cloud gate. Embedding-only models keep
    # ``completion: False``; the ladder's defaults do not fill it
    # in. And the resolution ladder's live
    # step: the API can report one model's metadata on demand
    # (``POST /api/show``), consulted FIRST for any model id.
    # All through the one capability object.
    capabilities = ProviderCapabilities(
        reasoning=True,
        # The transport CARRIES reasoning text: /api/chat's
        # message.thinking field arrives per reply
        # whenever the model thinks (live-probed across the
        # server's chat fleet: every model returns a thinking
        # block on think=true/default and folds the text into
        # content on think=false). include_reasoning=False is
        # a CLIENT-side strip (the strip law: None preserves,
        # explicit False strips), never the wire's absence.
        reasoning_text=True,
        structured_output_override=True,
        api_capabilities_exhaustive=True,
        supports_model_info_fetch=True,
        supports_model_list=True,
    )

    def _request_fields(
        self, request: "CompletionRequest",
    ) -> tuple[Any, ...]:
        """The one request-field extraction the four variants share.
        Adding a knob touches the return tuple here AND the 13-name
        unpack at each of the four variant sites (kept in lockstep:
        reordering the tuple would bind wrong values silently --
        adjacent fields share compatible types)."""
        return (
            request.model,
            request.messages,
            request.options,
            request.format_schema,
            request.tools,
            request.tool_choice,
            request.seed,
            request.stop,
            request.reasoning,
            request.include_reasoning,
            request.output_cap,
            request.model_info,
            request.structured_output,
        )

    def complete(self, request: "CompletionRequest") -> ChatResponse:
        """Run a chat completion against Ollama.

        The shared request-field extraction feeds the omission-proof
        preflight: the cloud structured-output gate, URL/headers, and
        the payload-builder/parse pair ride ``_complete_preflight``
        before any wiring or network face. ``_do_complete`` runs the
        transport call; ``_apply_include_reasoning`` then strips
        ``ChatResponse.reasoning`` when ``include_reasoning`` asked
        the honest no (the default is true for non-streaming).
        """
        (model, messages, options, format_schema, tools, tool_choice,
         seed, stop, reasoning, include_reasoning, output_cap,
         model_info, structured_output) = self._request_fields(request)
        # The gate rides the preflight (omission-proof): this variant
        # passes through it before any wiring or network face.
        url, headers, build_payload, parse_response = self._complete_preflight(
            model, format_schema, structured_output,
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
        # Thinking rides ChatResponse.reasoning on the response axis:
        # reasoning, orthogonal to the request -- include_reasoning
        # defaults TRUE for non-streaming; False strips it honestly.
        resp = _apply_include_reasoning(resp, include_reasoning)
        return resp

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Stream chat completion from Ollama.

        Ollama's streaming protocol sends ``message.content`` as
        the **delta** since the previous chunk, NOT a cumulative
        snapshot. Chunks with ``content=""`` (the vast majority
        during thinking-capable model streaming) are silently
        skipped so the consumer doesn't see a flood of zero-length
        deltas.

        The final snapshot has ``done: true`` and includes
        ``done_reason``, ``prompt_eval_count`` (input tokens), and
        ``eval_count`` (output tokens). Usage is reported on the
        final chunk.

        ``tool_choice`` is forwarded to Ollama's request body via
        ``_build_chat_payload``; the actual gate on tool use is
        ``tools=``.
        """
        (model, messages, options, format_schema, tools, tool_choice,
         seed, stop, reasoning, include_reasoning, output_cap,
         model_info, structured_output) = self._request_fields(request)
        # The gate rides the preflight (omission-proof): the shared
        # wiring (payload, URL, lifecycle, pending-tool-calls) and
        # the gate ride :meth:`_stream_preflight`, shared with
        # acomplete_stream. This method supplies only the sync hooks.
        payload, url, lc, pending_tool_calls = self._stream_preflight(
            model, messages,
            method="complete_stream",
            format_schema=format_schema,
            structured_output=structured_output,
            options=options,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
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
                events=lambda resp: iter_ndjson_lines(
                    resp, provider_key=self.provider_key
                ),
                step_fn=lambda line: _step_ollama_stream_line(
                    line, self.provider_key, lc, pending_tool_calls,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _ollama_stream_final(lc, pending_tool_calls),
            ),
        )

    # -- acomplete -------------------------------------------------

    async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
        """Async version of :meth:`complete`."""
        (model, messages, options, format_schema, tools, tool_choice,
         seed, stop, reasoning, include_reasoning, output_cap,
         model_info, structured_output) = self._request_fields(request)
        # The gate's async twin runs first, off the loop (the live
        # step's /api/show rides a worker thread); the preflight's
        # sync gate arm is skipped for this variant (run_gate=False).
        await _acheck_cloud_structured_output(
            model, format_schema, structured_output,
        )
        url, headers, build_payload, parse_response = self._complete_preflight(
            model, format_schema, structured_output,
            run_gate=False,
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

    # -- acomplete_stream ------------------------------------------

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async streaming version of :meth:`complete_stream`."""
        (model, messages, options, format_schema, tools, tool_choice,
         seed, stop, reasoning, include_reasoning, output_cap,
         model_info, structured_output) = self._request_fields(request)
        # The gate's async twin runs first, off the loop; the
        # preflight's sync gate arm is skipped for this variant
        # (run_gate=False) -- the live step's /api/show fetch rides
        # a worker thread, never the loop.
        await _acheck_cloud_structured_output(
            model, format_schema, structured_output,
        )
        payload, url, lc, pending_tool_calls = self._stream_preflight(
            model, messages,
            method="acomplete_stream",
            run_gate=False,
            format_schema=format_schema,
            structured_output=structured_output,
            options=options,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
        )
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
                events=lambda resp: aiter_ndjson_lines(
                    resp, provider_key=self.provider_key
                ),
                step_fn=lambda line: _step_ollama_stream_line(
                    line, self.provider_key, lc, pending_tool_calls,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _ollama_stream_final(lc, pending_tool_calls),
            ),
        ):
            yield chunk

    # -- embed ----------------------------------------------------------

    def embed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        """Embed texts on the local server (one vector per text).

        An empty ``texts`` list returns ``[]``; the result count is
        verified against the input count before returning.
        """
        if not texts:
            return []
        url, headers, build_payload, parse_response = self._embed_preflight()
        result = self._do_embed(
            model, texts,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            input_type=input_type,
        )
        return result

    async def aembed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        """Async version of :meth:`embed`."""
        if not texts:
            return []
        url, headers, build_payload, parse_response = self._embed_preflight()
        result = await self._do_aembed(
            model, texts,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            input_type=input_type,
        )
        return result

    # -- list_models ----------------------------------------------------

    def exact_tokens(self, text: str, model: str | None = None) -> int:
        """Exact prompt-token count via a loaded server model.

        Mechanism: a real generate call with num_predict=1 against a
        model already loaded on the Ollama server; the response's
        prompt_eval_count is the model's own tokenizer count.
        ``model`` is REQUIRED (providers are model-agnostic routers).
        Near-free but server-bound, so this tier is opt-in.
        """
        if model is None:
            raise LLMKitConfigurationError(
                "exact_tokens() requires model= for the ollama "
                "provider (the count comes from the named model)"
            )
        url = f"{self.base_url}{_API_GENERATE_PATH}"
        payload = {"model": model, "prompt": text, "stream": False,
                   "options": {"num_predict": _EXACT_TOKENS_PROBE_NUM_PREDICT}}
        try:
            resp = self._transport.post(url, json=payload, headers=self._headers())
            if resp.status_code >= 400:
                raise self._http_error(resp, context={"model": model})
            data = self._transport.parse_json(resp)
        except (httpx.HTTPError, OSError) as e:
            # The LLMKitError contract: transport and OS faces land
            # typed (the same wrap models_api applies to its fetches).
            raise LLMKitProviderError(
                self.provider_key, None, f"ollama transport failed: {e}"
            ) from e
        n = data.get("prompt_eval_count")
        # bool is an int subclass: a JSON true/false would pass the
        # plain int check and ride as a 1/0 token count.
        if not (isinstance(n, int) and not isinstance(n, bool)) or n < 0:
            raise LLMKitProviderError(self.provider_key, resp.status_code,
                                "generate response missing prompt_eval_count")
        return n

    def list_models(self) -> list[str]:
        """List model names from the Ollama /api/tags face.

        A non-2xx raises through ``_http_error`` (typed); transport
        and OS faces land typed LLMKitProviderError. Returns the
        sorted, deduplicated model names -- sorted + deduplicated
        per the base listing contract.
        """
        url = f"{self.base_url}{_API_TAGS_PATH}"
        try:
            resp = self._transport.get(url, headers=self._headers())
            if resp.status_code >= 400:
                raise self._http_error(resp)
            data = self._transport.parse_json(resp)
        except (httpx.HTTPError, OSError) as e:
            # The LLMKitError contract: transport and OS faces land
            # typed (the same wrap models_api applies to its fetches).
            raise LLMKitProviderError(
                self.provider_key, None, f"ollama transport failed: {e}"
            ) from e
        models = self._tags_models_field(data)
        return sorted(
            {
                # The VALUE resolves against both fields, str-faced:
                # an explicit {"name": null, "model": ...} row would
                # hand a None into the set (dict.get only fills the
                # default on an ABSENT key) and a truthy NON-string
                # name would raw-TypeError sorted() -- the truthy
                # string face decides on both sides.
                m.get("name")
                if isinstance(m.get("name"), str)
                else (
                    m.get("model")
                    if isinstance(m.get("model"), str) else ""
                )
                for m in models
                if m.get("name") or m.get("model")
            }
        )  # sorted + deduplicated per the base contract

    def _http_error(self, resp: "httpx.Response", *, context: dict[str, Any] | None = None) -> "LLMKitError":
        """Override for Ollama's non-standard billing status codes.

        Ollama Cloud returns non-standard status codes for billing
        issues (402, 403, or 429 depending on config). The base class
        handles 402 (always ``LLMKitQuotaError``, HTTP-semantics-driven),
        403 (billing detection; a non-billing match stays
        ``LLMKitAuthError``), and 429 (JSON-sourced billing detection).
        This override mirrors the 403 branch with the SAME
        JSON-sourced billing-signal match on the error field: Ollama
        Cloud uses 403 for billing issues; the intercept is idempotent
        with the base arm -- both faces land the same typed error for
        the same extracted primitives.

        Message hygiene: the exception message is sourced
        from the extracted error-message field (never the raw body),
        via a single ``_error_code_and_message`` call reused for both the
        403 billing check and the returned message.
        """
        status = resp.status_code
        code, message = self._error_code_and_message(resp)

        # 403: the shared billing-signal check runs first, before the
        # base delegation; the base runs billing detection on 403 the
        # same as on 429 (the errors.py contract), so this mirror is
        # idempotent -- it just owns the decision before any base arm.
        # (Ollama has no billing codes, so in practice this is the
        # tight-phrase check on the error string field.)
        if status == 403:
            from llmkit.model_info import billing_vocabulary
            if is_billing_signal(
                code, message,
                *billing_vocabulary(self.provider_key),
            ):
                return LLMKitQuotaError(self.provider_key, status, message)

        # 402 (always LLMKitQuotaError), 429 (billing detection -> LLMKitQuotaError /
        # LLMKitRateLimitError), and every other status delegate to the base
        # routing on the already-extracted primitives -- no second
        # body parse.
        return self._map_http_error(status=status, code=code, message=message)

    # -- lifecycle ------------------------------------------------------
    # close() is provided by LLMProvider base class.
