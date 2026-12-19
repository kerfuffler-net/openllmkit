"""Anthropic provider.

Endpoint used:
* ``POST {base_url}/v1/messages``
* ``GET  {base_url}/v1/models`` (the model listing; implemented in
  ``models_api.py``, the mixin ``AnthropicProvider`` composes)
* ``GET  {base_url}/v1/models/{id}`` (the single-model live fetch;
  implemented in ``models_api.py``)
* ``POST {base_url}/v1/messages/count_tokens`` (``exact_tokens``)

Anthropic has no first-class embeddings API -- ``embed()`` raises
:class:`llmkit.errors.LLMKitNotSupportedError` with a pointer to providers
that do support it.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest

from typing import Any, AsyncGenerator, Generator, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo
    from llmkit.types import ResponseSchema, ToolChoice

import base64
import dataclasses
import hashlib
import json
import logging
import os
import re
from collections import OrderedDict


import httpx

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
)
from llmkit.messages import Message, Role
from llmkit.provider import LLMProvider, _apply_include_reasoning
from llmkit.capabilities import ProviderCapabilities
from llmkit.security import _refuse_cleartext
from llmkit.types import ChatResponse, StreamChunk
from llmkit.stream_pump import iter_sse_lines, aiter_sse_lines
from llmkit.stream_template import _preflight, astream_template, stream_template, StreamHooks, build_stream_timeout, stream_http_error
from llmkit.constants import ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL
from llmkit.model_resolve import resolve
from llmkit.providers.anthropic.convert import (
    _anthropic_response_to_chat,
    _build_chat_payload,
    _ERROR_SCAN_BYTES,
    _is_sampling_rejection,
    _SAMPLING_PARAM_NAMES,
)
from llmkit.providers.anthropic.models_api import AnthropicModelsApi
from llmkit.providers.anthropic.sse import (
    _new_anthropic_stream_state,
    _process_anthropic_stream_event,
)


# The caching-seam degrade warns through this module logger
# (the openai/sse.py ``__name__`` idiom).
_log = logging.getLogger(__name__)

# Anthropic API version pinned to a stable, widely-deployed value.
ANTHROPIC_API_VERSION = "2023-06-01"

# Models empirically observed to reject the legacy sampling parameters
# (`temperature`, `top_p`, `top_k`). Anthropic rolled out the
# deprecation across the 4.7+ / 5.x line; earlier models still
# accept them. The set is data-driven — it lives in
# data/anthropic_models.json as the `sampling_deprecated` row field,
# read through the ModelInfoLookup (which caches the parsed file).
# The lookup is the canonical cache: a resolve() call through a loaded
# lookup is a lock-free read that reflects data reloads
# automatically, so a second module-level cache would only serve
# staleness. The per-instance cache still self-updates on observed
# 400s (see _record_sampling_rejection), so a missing data entry
# just means a one-shot 400 the first time someone uses the new
# model.


# Maximum entries in the per-model capability cache. The seed set is
# small (~10 models); observed entries are added on 400s. 128 is plenty
# for any realistic model rotation while bounding memory in long-running
# processes.
_MODEL_CAPS_MAX: int = 128

# Sampling parameter names that Anthropic has deprecated on 4.7+/5.x
# (one home: providers/anthropic/convert.py). Pre-flight in
# complete() rejects these on a per-model basis.

def _cache_identity(content: Any) -> str:
    """The remembered identity: a sha256 hex digest over a CANONICAL
    serialization -- dict keys sort at serialization, block
    dataclasses unfold through asdict, bytes encode base64 -- so two
    equal contents hash equal whatever member order they arrived
    in. Nothing reconstructable (text or image bytes) is retained
    past the request, and mutable caller content cannot
    change under the comparison."""
    try:
        payload = json.dumps(
            content, sort_keys=True, default=_identity_json_default)
    except Exception:
        # A shape json.dumps refuses (deep recursion, exotic
        # leaves) stringifies by repr; an object whose __repr__ is
        # itself broken falls to a fixed sentinel. The digest only
        # needs to be stable for the same input shape.
        try:
            payload = repr(content)
        except Exception:
            payload = "<unrepresentable>"
    h = hashlib.sha256()
    h.update(payload.encode("utf-8", errors="replace"))
    return h.hexdigest()


def _identity_json_default(obj: Any) -> Any:
    """json.dumps' default hook for the identity serialization:
    dataclass content blocks unfold to their fields, bytes ride
    base64, anything else stringifies by repr (the encoder never
    sees a raise)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, (bytes, bytearray)):
        return base64.b64encode(bytes(obj)).decode("ascii")
    return repr(obj)

def _anthropic_stream_final(state: dict[str, Any]) -> "StreamChunk | None":
    """The finally contract for Anthropic's stream pair.

    The truncated-marker closure the stream template calls from its
    finally: detect the exit cause via the shared lifecycle helper
    (note_finally_exception -- the shared lifecycle contract), then -- when the
    stream ended without ``message_stop`` and no typed error was
    raised -- build the truncated=True marker carrying any buffered
    tool calls. Returns the chunk or None; the template yields it.
    """
    state["lifecycle"].note_finally_exception()
    return cast(
        "StreamChunk | None",
        state["lifecycle"].truncated_final_chunk(
            state["pending_tool_calls"],
        ),
    )



class AnthropicProvider(AnthropicModelsApi, LLMProvider):
    """Anthropic Messages API provider.

    Config:
        api_key: Anthropic API key. Falls back to ``ANTHROPIC_API_KEY``.
        base_url: API root. Default ``https://api.anthropic.com``.
        timeout: request timeout in seconds. Default 300.
    """

    provider_key = "anthropic"
    # Normalized reasoning (off/on/max + native dicts) + the
    # resolution ladder's live step: GET /v1/models/{id} is a targeted one-model
    # retrieve that also resolves aliases to the dated id. Declared
    # through the one capability object.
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
        **_unused: Any,
    ) -> None:
        # Reject unknown kwargs so typos fail at construction
        # rather than at first call. See LLMProvider docstring.
        if _unused:
            raise TypeError(
                f"AnthropicProvider got unexpected keyword argument(s): "
                f"{', '.join(sorted(_unused))}"
            )
        super().__init__(
            timeout=timeout,
            stream_timeout=stream_timeout,
            stream_connect_timeout=stream_connect_timeout,
        )
        # _http_error receives the per-call context explicitly via
        # its ``context`` kwarg (see the base LLMProvider._http_error
        # and the template methods / streaming paths below) -- there
        # is no thread-local side-channel.
        resolved_key = api_key or os.getenv(ANTHROPIC_API_KEY)
        if not resolved_key:
            raise LLMKitConfigurationError(
                "ANTHROPIC_API_KEY is not set; pass api_key= or export the env var"
            )
        resolved_base = (
            base_url
            or os.getenv(ANTHROPIC_BASE_URL)
            or "https://api.anthropic.com"
        ).rstrip("/")
        self.api_key = resolved_key
        self.base_url = resolved_base
        _refuse_cleartext(
            self.base_url, self.api_key,
            allow_insecure_http=allow_insecure_http,
        )
        self.allow_insecure_http = allow_insecure_http

        # Per-model capability cache, built lazily. Maps model_id ->
        # {"supports_sampling": bool, "source": "observed"}.
        # Pre-flight reads the resolved `sampling_deprecated` row flag
        # (data-driven: ``data/anthropic_models.json``
        # ``prefixes.sampling_deprecated`` -- models we know reject
        # the legacy params) on every cache miss, without writing an
        # entry for it. Additional entries are added
        # when we observe a 400 from the API. Capped at _MODEL_CAPS_MAX
        # entries (oldest-entry eviction) to bound memory in
        # long-running processes that cycle through many model IDs.
        self._model_caps: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # PROMPT CACHING STATE: the remembered previous request's
        # message identities -- (role, sha256
        # hex digest) via _cache_identity; nothing reconstructable
        # (no text, no image bytes) is retained past the request --
        # plus the previous history-mark index. Per-instance, one
        # slot, written under ``self._lock`` at payload build; on
        # interleaved conversations one instance re-primes the cache
        # on every swap. Best-effort economics: the seam
        # NEVER fails a call.
        self._cache_prev: list[tuple[Any, str]] | None = None
        self._cache_prev_mark: int | None = None
        # The degrade warns once per distinct error; the last
        # seam-failure text is remembered here.
        self._cache_warned: str | None = None
        # Single-model fetch state (resolve-once law). Per-id
        # cache, bounded (oldest-first eviction), plus per-id single-flight
        # locks so concurrent first calls pay ONE round trip.
        self._fetch_info_cache: dict[str, ModelInfo | None] = {}
        self._fetch_inflight: dict[str, Any] = {}
        # Validate-then-allocate (see gemini.py).
        self._init_client()

    # -- headers --------------------------------------------------------

    def _headers(
        self, *, content_type: bool = True, sse: bool = False
    ) -> dict[str, str]:
        """Build the request headers -- one home (the OpenAI family's
        ``_headers`` pattern) for ``x-api-key`` and ``anthropic-version``.

        ``content_type=False`` for the bare GET model-listing calls
        (they send no body); ``sse=True`` adds the event-stream accept
        header for the streaming POSTs.
        """
        h: dict[str, str] = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        }
        if content_type:
            h["content-type"] = "application/json"
        if sse:
            h["accept"] = "text/event-stream"
        return h

    # -- complete -------------------------------------------------------

    def _check_sampling_params(
        self,
        model: str,
        messages: list[Message],
        options: dict[str, Any] | None,
        format_schema: dict[str, Any] | "ResponseSchema" | None,
        tools: list[Any] | None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None",
        seed: int | None = None,
        stop: list[str] | None = None,
    ) -> None:
        """Pre-flight: reject deprecated sampling params on unsupported models.

        Passed as ``pre_flight`` to the template methods.

        The orchestrator calls pre_flight with the full
        first-class call state (``seed``/``stop`` included). They are
        accepted here for signature compatibility; the sampling check
        only needs ``options``.

        ``_http_error`` receives the per-call context explicitly via
        its ``context`` kwarg, which the template methods / streaming
        paths build from the same model/options -- nothing is stashed
        on the instance.
        """
        opts = dict(options or {})
        for param in _SAMPLING_PARAM_NAMES:
            if opts.get(param) is not None and not self._supports_sampling(model):
                raise LLMKitNotSupportedError(
                    provider=self.provider_key,
                    capability=param,
                    hint=(
                        f"model {model!r} does not accept the {param!r} parameter "
                        f"(deprecated on Anthropic's 4.7+/5.x model line; "
                        f"omit it or pick a 4.5/4.6 model). Newer models use "
                        f"`effort` and `thinking` instead."
                    ),
                )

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
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        resp = self._do_complete(
            model, messages,
            url=f"{self.base_url}/v1/messages",
            headers=self._headers(),
            build_payload=self._build_payload_cached,
            parse_response=_anthropic_response_to_chat,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
            pre_flight=self._check_sampling_params,
        )
        resp = _apply_include_reasoning(resp, include_reasoning)
        return resp

    def _anthropic_stream_prepare(
        self,
        model: str,
        messages: list[Message],
        *,
        options: dict[str, Any] | None,
        format_schema: dict[str, Any] | "ResponseSchema" | None,
        tools: list[Any] | None,
        tool_choice: Any,
        seed: int | None,
        stop: list[str] | None,
        reasoning: str | dict[str, Any] | None,
        output_cap: int | None,
        model_info: "ModelInfo | None",
        method: str,
    ) -> tuple[Any, dict[str, Any], dict[str, str], str, dict[str, Any]]:
        """Shared preflight for complete_stream / acomplete_stream.

        Both stream bodies opened with the same ~40-line block: the
        sampling-param preflight, the deferred optional ``partialjson``
        import (ONE home -- the OpenAI family's ``_openai_stream_prepare``
        precedent; the text-only path never pays for the import), the
        payload build via the caching seam, the SSE headers, the URL,
        and the per-call stream state. The block is transport-agnostic
        -- the only sync/async divergence is the HTTP context
        manager, the line iterator, and the template call, which each
        twin owns (the template's own law: the sync/async split
        lives in the per-twin wiring, not the preflight).

        Returns ``(partialjson_module_or_None, payload, headers, url,
        state)``. Raises :class:`LLMKitNotSupportedError` when tools were
        requested without the optional ``partialjson`` install.
        """
        self._check_sampling_params(
            model, messages, options, format_schema, tools, tool_choice,
        )
        # Deferred optional-dep import; the rebind is intentional.
        # The text-only streaming path never pays for it.
        partialjson: Any = None
        if tools:
            try:
                import partialjson as _pj  # deferred optional import
                partialjson = _pj
            except ImportError as e:
                raise LLMKitNotSupportedError(
                    provider=self.provider_key,
                    capability="streaming with tools",
                    hint=(
                        "streaming with tools requires the 'partialjson' "
                        "package; install it with "
                        'pip install "llmkit[streaming]"'
                    ),
                ) from e

        # Validate before the payload build (error precedence
        # matches the non-streaming path; the sampling gate above
        # keeps its documented first position).
        _preflight(method, messages)

        payload = self._build_payload_cached(
            model, messages, stream=True,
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
        headers = self._headers(sse=True)
        url = f"{self.base_url}/v1/messages"
        state = _new_anthropic_stream_state(self.provider_key)
        return partialjson, payload, headers, url, state

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Stream chat completion from Anthropic's Messages API.

        Anthropic streams via Server-Sent Events (SSE). Event types:
        ``message_start`` (initial envelope + input usage),
        ``content_block_start`` / ``content_block_delta`` /
        ``content_block_stop`` (block lifecycle; text deltas carry
        ``delta.text``), ``message_delta`` (``stop_reason`` + final
        cumulative ``usage``), ``message_stop`` (done). The final
        chunk has ``finish_reason`` set and may carry ``usage`` --
        Anthropic always emits the usage block in ``message_delta``
        events; no special option needed.

        Tool calls ARE supported in streaming: ``tool_use`` blocks
        stream via ``content_block_start``, ``input_json_delta``, and
        ``content_block_stop``; incremental JSON arguments are parsed
        with ``partialjson`` and emitted as ``ToolCall`` objects in
        the final chunk.

        ``partialjson`` is only required when the caller passes
        ``tools=``; the deferred import raises
        :class:`LLMKitNotSupportedError` only then, so plain text
        streaming does not require the optional install.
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
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        # Shared preflight (sampling gate, deferred partialjson
        # import, payload build via the caching seam, SSE headers,
        # URL, stream state) lives in _anthropic_stream_prepare,
        # shared with acomplete_stream. The stream skeleton is the
        # shared template; this method supplies only the sync
        # transport wiring and Anthropic's hooks.
        (partialjson, payload, headers, url, state) = (
            self._anthropic_stream_prepare(
                model, messages,
                method="complete_stream",
                options=options, format_schema=format_schema,
                tools=tools, tool_choice=tool_choice,
                seed=seed, stop=stop,
                reasoning=reasoning, output_cap=output_cap, model_info=model_info,
            )
        )
        # The shared stream skeleton: this method owns the
        # SSE event wiring and the truncated-chunk closure
        # (pending tool calls); the template owns the rest.
        lc = state["lifecycle"]
        yield from stream_template(
            provider_key=self.provider_key,
            method="complete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.client().stream(
                    "POST", url, json=payload, headers=headers,
                    timeout=build_stream_timeout(self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: iter_sse_lines(resp, provider_key=self.provider_key),
                step_fn=lambda evt: _process_anthropic_stream_event(
                    evt.event_type, evt.data,
                    state=state,
                    partialjson_module=partialjson,
                    provider_key=self.provider_key,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _anthropic_stream_final(state),
            ),
        )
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
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        resp = await self._do_acomplete(
            model, messages,
            url=f"{self.base_url}/v1/messages",
            headers=self._headers(),
            build_payload=self._build_payload_cached,
            parse_response=_anthropic_response_to_chat,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
            pre_flight=self._check_sampling_params,
        )
        resp = _apply_include_reasoning(resp, include_reasoning)
        return resp

    # -- acomplete_stream ------------------------------------------

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async streaming version of :meth:`complete_stream`.

        Same SSE parsing, tool call buffering, and truncated chunk
        logic as the sync version; the shared skeleton
        owns the HTTP context and error mapping.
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
        include_reasoning = request.include_reasoning
        output_cap = request.output_cap
        model_info = request.model_info
        # Shared preflight -- the async mirror of the sync twin's call
        # (see _anthropic_stream_prepare). Only the transport wiring
        # (async client, aiter_sse_lines, astream_template) differs.
        (partialjson, payload, headers, url, state) = (
            self._anthropic_stream_prepare(
                model, messages,
                method="acomplete_stream",
                options=options, format_schema=format_schema,
                tools=tools, tool_choice=tool_choice,
                seed=seed, stop=stop,
                reasoning=reasoning, output_cap=output_cap, model_info=model_info,
            )
        )
        lc = state["lifecycle"]
        async for chunk in astream_template(
            provider_key=self.provider_key,
            method="acomplete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.async_client().stream(
                    "POST", url, json=payload, headers=headers,
                    timeout=build_stream_timeout(self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: aiter_sse_lines(resp, provider_key=self.provider_key),
                step_fn=lambda evt: _process_anthropic_stream_event(
                    evt.event_type, evt.data,
                    state=state,
                    partialjson_module=partialjson,
                    provider_key=self.provider_key,
                    include_reasoning=include_reasoning,
                ),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _anthropic_stream_final(state),
            ),
        ):
            yield chunk

    # -- embed (not supported) ------------------------------------------

    def embed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        raise LLMKitNotSupportedError(
            provider=self.provider_key,
            capability="embeddings",
            hint="Anthropic has no embeddings API; use ollama/<model> or openai/<model>",
        )

    async def aembed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        """Async version of :meth:`embed`. Anthropic has no embeddings API."""
        raise LLMKitNotSupportedError(
            provider=self.provider_key,
            capability="embeddings",
            hint="Anthropic has no embeddings API; use ollama/<model> or openai/<model>",
        )

    # -- prompt caching --------------------------------------------------

    def _build_payload_cached(
        self, model: str, messages: list[Message], **kwargs: Any
    ) -> dict[str, Any]:
        """The prompt-caching payload seam: every call path builds its
        payload here so the caching marks ride one home. Best-effort
        economics (the law): a caching-seam failure NEVER fails the
        call -- the request proceeds uncached."""
        payload = _build_chat_payload(model, messages, **kwargs)
        try:
            self._apply_prompt_caching(payload, messages)
        except Exception as e:
            # The named law: caching is economics; a broken seam
            # degrades to an uncached (correct, pricier) request.
            # The degrade warn is NOT silent: a caching bug warns
            # once per distinct error; a silent catch-all hides
            # programming defects entirely.
            if self._cache_warned != str(e):
                self._cache_warned = str(e)
                _log.warning(
                    "prompt caching degraded (the request proceeds "
                    "uncached): %s", e,
                )
        return payload

    def _apply_prompt_caching(
        self, payload: dict[str, Any], messages: list[Message]
    ) -> None:
        """Apply the three explicit cache_control breakpoints
        (explicit marks only -- the top-level automatic cache_control
        is a trap for varying-tail wires).

        1. HEAD: system wraps as a marked block list (caching
           tools+system, the turn-stable head); no system but tools
           -> the last tool carries the mark.
        2. HISTORY: the longest common prefix of the current turns
           with the remembered previous request's turns -- the mark
           sits on the last message OF the prefix, never the new
           tail. The prefix is the run from index 0: the first
           divergence ends it (a mid-list edit keeps the shared head
           marked -- the server still holds that head), while an
           edit at the head or a trim yields no history mark (a
           miss, then re-prime); append-only conversations mark
           exactly at the boundary.
        3. SAFETY: the previous history-mark position stays marked
           one more request -- the 20-block lookback guard (a heavy
           tool turn can push the prior write out of the window).

        State: per-instance, one slot, under ``self._lock``.
        Interleaved conversations on one instance re-prime the cache
        on every swap.

        TWO-PHASE marking: phase 1 plans every mark
        (head, history index, safety index, state) WITHOUT
        touching the payload; phase 2 applies them in one pass.
        A plan-time failure degrades to the CLEAN payload, never
        a half-marked wire shape. The remembered
        identity is (role, sha256 digest) via ``_cache_identity``
        -- nothing reconstructable is retained past the request,
        and mutable caller content cannot change under the
        comparison.
        """
        turns = payload.get("messages") or []
        # PHASE 1: PLAN. No payload mutation -- any failure here
        # (the identity comparison included) leaves the payload
        # exactly as the converter built it.
        sys_field = payload.get("system")
        head_is_system = isinstance(sys_field, str)
        head_is_tool = sys_field is None and bool(payload.get("tools"))
        cur = [
            (m.role, _cache_identity(m.content)) for m in messages
            if m.role != Role.SYSTEM
        ]
        with self._lock:
            prev = self._cache_prev
            k = 0
            if prev is not None:
                # The common prefix is the run of equal turns from
                # index 0: the first divergence IS its end, so the
                # mark rides only content the server's cache actually
                # holds.
                for i in range(min(len(prev), len(cur))):
                    if cur[i] != prev[i]:
                        break
                    k = i + 1
            new_mark: int | None = None
            if k >= 1 and turns:
                idx = min(k - 1, len(turns) - 1)
                blocks = turns[idx].get("content")
                if (isinstance(blocks, list) and blocks
                        and isinstance(blocks[-1], dict)):
                    new_mark = idx
            safety_mark: int | None = None
            prev_mark = self._cache_prev_mark
            if (prev_mark is not None and prev_mark != new_mark
                    and prev_mark < k and prev_mark < len(turns)):
                blocks = turns[prev_mark].get("content")
                if (isinstance(blocks, list) and blocks
                        and isinstance(blocks[-1], dict)):
                    safety_mark = prev_mark
            # STATE UPDATE (always -- even a miss re-baselines).
            self._cache_prev = cur
            self._cache_prev_mark = new_mark
        # PHASE 2: APPLY. Planning is complete; the marks land in
        # one pass -- a seam failure mid-apply can leave earlier
        # marks in place; unmarked blocks read the same either way,
        # so this degrades gracefully rather than shipping anything
        # wrong.
        if head_is_system:
            payload["system"] = [{
                "type": "text", "text": sys_field,
                "cache_control": {"type": "ephemeral"},
            }]
        elif head_is_tool:
            payload["tools"][-1]["cache_control"] = {"type": "ephemeral"}
        for mark_idx in (new_mark, safety_mark):
            if mark_idx is None:
                continue
            blocks = turns[mark_idx].get("content")
            if (isinstance(blocks, list) and blocks
                    and isinstance(blocks[-1], dict)):
                blocks[-1]["cache_control"] = {"type": "ephemeral"}

    # -- capability cache ----------------------------------------------

    def _supports_sampling(self, model: str) -> bool:
        """Return True if ``model`` accepts the legacy sampling params.

        Consults the per-instance cache. An entry carries the
        observed verdict: on a 400 for sampling deprecation,
        ``_record_sampling_rejection`` flips the entry to False and
        subsequent calls are rejected pre-flight. On a cache miss the
        bundled model rows decide: a deprecated-sampling prefix
        refuses pre-flight; an id with no bundled row keeps the
        historical optimistic send (no observation, no refusal).

        Read is held under ``self._lock`` so a concurrent
        ``_record_sampling_rejection`` write is observed by the
        next call. The cache is small (one entry per model) so the
        lock is uncontended in practice.
        """
        with self._lock:
            entry = self._model_caps.get(model)
        if entry is not None:
            return bool(entry.get("supports_sampling", True))
        # No observed rejection: the data's deprecated-sampling PREFIXES decide, by the shared
        # boundary-safe rule, so dated and variant ids (claude-opus-5-5, ...-20261001) match too.
        info = resolve("anthropic", model)
        return not bool(info is not None and info.sampling_deprecated)

    def _record_sampling_rejection(self, model: str) -> None:
        """Mark ``model`` as rejecting the legacy sampling params.

        Called when the API returns a 400 with a "X is deprecated
        for this model" message. Idempotent: safe to call multiple
        times for the same model.

        Write is held under ``self._lock`` (paired with
        ``_supports_sampling``). Oldest-entry eviction when the cache
        exceeds ``_MODEL_CAPS_MAX``: re-recording an existing model
        pops it and re-inserts at the end, pushing it out of the
        oldest window.
        """
        with self._lock:
            # If already present, remove so re-insertion moves to end.
            self._model_caps.pop(model, None)
            self._model_caps[model] = {
                "supports_sampling": False,
                "source": "observed",
            }
            # Evict oldest entries if over cap.
            while len(self._model_caps) > _MODEL_CAPS_MAX:
                self._model_caps.popitem(last=False)

    # -- exact_tokens  ----------------------------------------------------

    def exact_tokens(self, text: str, model: str | None = None) -> int:
        """Exact count via Anthropic's count_tokens endpoint.

        An API round-trip (the only mechanism this provider offers --
        no published tokenizer), so this tier is opt-in. ``model`` is
        REQUIRED (the endpoint is per-model; providers are
        model-agnostic routers, so the caller names it). The count is
        the server's ground truth, so it can disagree with reported
        usage.input_tokens on identical samples.
        """
        if model is None:
            raise LLMKitConfigurationError(
                "exact_tokens() requires model= for the anthropic "
                "provider (the count_tokens endpoint is per-model)"
            )
        payload = {"model": model,
                   "messages": [{"role": "user", "content": text}]}
        headers = self._headers()
        resp = self._transport.post(f"{self.base_url}/v1/messages/count_tokens",
                                    json=payload, headers=headers)
        if resp.status_code >= 400:
            raise self._http_error(resp, context={"model": model})
        data = self._transport.parse_json(resp)
        n = data.get("input_tokens")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            # bool subclasses int: True would read as a token count of
            # 1 from a malformed payload. The count is the server's
            # ground truth -- a bool or a negative is not an honest
            # count, refused typed.
            raise LLMKitProviderError(self.provider_key, resp.status_code,
                                "count_tokens response input_tokens is not "
                                "a non-negative integer (malformed payload)")
        return n

    def _http_error(
        self, resp: "httpx.Response", *, context: dict[str, Any] | None = None
    ) -> "LLMKitError":
        """Override for Anthropic's sampling-deprecation errors.

        Billing detection on 429 is shared with the base class: the
        structured ``error.type`` is checked against the JSON
        ``billing_codes`` allowlist (``billing_limit_error`` /
        ``over_limit_error``) and billing cases surface as
        ``LLMKitQuotaError``. The mid-stream SSE path sources the
        same allowlist, so no billing type names are hardcoded here.

        400 responses that mention sampling parameter deprecation
        (temperature, top_p, top_k) are surfaced as
        ``LLMKitNotSupportedError`` and the model is recorded in the
        capability cache (centralized in _http_error so the template
        methods can call it).
        """

        status = resp.status_code
        # The 400 sampling-deprecation branch below uses this to locate the
        # rejected param name in the response. It intentionally reads the
        # raw body (not the extracted field) so it can find the param name
        # in the error (the scan and the message ride the bounded prefix,
        # _ERROR_SCAN_BYTES in convert.py). This is NOT an exception message
        # -- the 400 branch raises LLMKitNotSupportedError, which carries no body --
        # so the raw-body reading here is not the error-message face.
        # The scan intentionally keeps the raw head: the extracted
        # message field alone cannot carry the rejected param name on
        # a non-JSON 400 body (it falls back to "HTTP 400").
        try:
            raw_head = resp.content[:_ERROR_SCAN_BYTES]
        except AttributeError:
            # A body without the .content face degrades to the
            # status line -- the same law _response_body enforces;
            # error mapping never crashes on a lying double.
            raw_head = b""
        message = (
            raw_head.decode("utf-8", "replace").strip()
            or f"HTTP {status}"
        )

        # 400 sampling-param deprecation: self-learn and return
        # LLMKitNotSupportedError. The response text contains the
        # deprecated param name (e.g. "`temperature` is deprecated").
        if status == 400 and _is_sampling_rejection(resp):
            # Context is passed explicitly (no thread-local
            # side-channel). The template methods / streaming paths
            # build it from the same model/options as pre_flight.
            model = (context or {}).get("model", "")
            if model:
                self._record_sampling_rejection(model)

            # Extract the rejected param name from the response text
            # or from the per-call options.
            opts = (context or {}).get("options") or {}
            # The API names the rejected parameter in its response text.
            # Text matches are token-aware in two passes (backticked
            # names first, then whole-word mentions -- a bare substring
            # would ride prose like "sampling parameters"). A named
            # AND sent parameter settles ahead of the pass order; the
            # options join only speaks when the text names nothing.
            text_lower = message.lower()
            backticked = [
                p for p in _SAMPLING_PARAM_NAMES
                if re.search(rf"`{re.escape(p)}`", text_lower)
            ]
            bare = [
                p for p in _SAMPLING_PARAM_NAMES
                if p not in backticked
                and re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text_lower)
            ]
            text_hits = backticked + bare
            opts_hits = [p for p in _SAMPLING_PARAM_NAMES if p in opts]
            if text_hits:
                # The API's word about what it rejected. The capability
                # stays one name; the caller's own sent set rides the
                # hint when the text names something it did not send.
                rejected = next(
                    (p for p in text_hits if p in opts_hits), text_hits[0]
                )
                sent_note = (
                    f"; caller sent {', '.join(opts_hits)}"
                    if opts_hits and rejected not in opts_hits else ""
                )
            else:
                # An explicit-None options row must read as absent (the
                # family's or-{} face): `p in opts` would raise TypeError.
                rejected = ", ".join(opts_hits) or "sampling parameter"
                sent_note = ""

            return LLMKitNotSupportedError(
                provider=self.provider_key,
                capability=rejected,
                hint=(
                    f"model {model!r} rejected {rejected}{sent_note} "
                    f"(deprecated on Anthropic 4.7+/5.x; omit it or "
                    f"pick a 4.5/4.6 model)"
                ),
            )

        # 429 (billing vs rate-limit) and every other status route
        # through the base algorithm; the billing taxonomy is JSON-
        # sourced there.
        # Explicit base call, not super(). The MRO gap
        # (AnthropicModelsApi -> AnthropicModelsApiHost) is
        # annotation-only by law; super() stays correct only while
        # the gap carries no bodies.
        return LLMProvider._http_error(self, resp, context=context)

    # -- lifecycle ------------------------------------------------------
    # close() is provided by the LLMProvider base class.
