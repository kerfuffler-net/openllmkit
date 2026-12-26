"""Anthropic SSE event machinery.

Handlers for the streaming event protocol: content-block lifecycle,
tool-call accumulation (partialjson), usage extraction, and the
stream state factory. Pure-Python; the sync and async stream loops
in :mod:`llmkit.providers.anthropic.provider` share these.
"""

from __future__ import annotations

from typing import Any, Iterator, NoReturn

from dataclasses import dataclass

import logging

from llmkit.finish_reason import normalize_finish_reason
from llmkit.errors import (
    _cap_error_message,
    LLMKitAuthError,
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)
from llmkit.types import StreamChunk, ToolCall
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.providers.anthropic.convert import (
    _canonical_usage,
    _fold_input_tokens,
    _guard_output_tokens,
    _thinking_tokens,
)

_log = logging.getLogger("llmkit.providers.anthropic")



# ---------------------------------------------------------------------------
# Wire vocabularies -- one home for the Anthropic SSE protocol
# ---------------------------------------------------------------------------

# SSE event names emitted by the Messages streaming API.
_EVENT_CONTENT_BLOCK_START = "content_block_start"
_EVENT_CONTENT_BLOCK_DELTA = "content_block_delta"
_EVENT_CONTENT_BLOCK_STOP = "content_block_stop"
_EVENT_MESSAGE_START = "message_start"
_EVENT_MESSAGE_DELTA = "message_delta"
_EVENT_MESSAGE_STOP = "message_stop"
_EVENT_ERROR = "error"

# Content-block delta types.
_DELTA_TEXT = "text_delta"
_DELTA_THINKING = "thinking_delta"
_DELTA_INPUT_JSON = "input_json_delta"

# Content-block types.
_BLOCK_TOOL_USE = "tool_use"

# Error types that map to LLMKitAuthError / LLMKitRateLimitError respectively
# (billing types come from the JSON billing_codes, never inlined).
_ERR_AUTHENTICATION = "authentication_error"
_ERR_RATE_LIMIT = ("rate_limit_error", "overloaded_error")


def _flush_tool_call(
    block: dict[str, Any],
    partialjson_module: Any,
    provider_key: str,
) -> ToolCall:
    """Parse accumulated partial JSON from a tool_use block into a ToolCall.

    Called on ``content_block_stop`` for tool_use blocks.  Uses
    ``partialjson`` for defensive cut-off handling (the model may emit
    incomplete JSON if max_tokens truncates the output).
    """
    raw = block["partial_json_buffer"]
    if not raw:
        # Some edge case where no JSON arrived (e.g. the model emitted
        # an empty tool call). Use {}.
        parsed = {}
    elif partialjson_module is None:
        # The flush needs the parser whatever path produced the
        # buffer; the content_block_start guard is the only route
        # here, so an absent module is a malformed stream face.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            "tool_use arguments arrived without the partialjson "
            "module loaded (stream state desynced)",
        )
    else:
        # partialjson is defensive: if the buffer is incomplete (e.g.
        # cut off by max_tokens), it returns the best-effort valid tree.
        parser = partialjson_module.JSONParser()
        try:
            parsed = parser.parse(raw)
        except (ValueError, KeyError) as e:
            raise LLMKitProviderError(
                provider_key,
                200,
                f"Failed to parse tool_use "
                f"arguments: {e}; raw: {raw!r}",
            ) from e
    _tid = block.get("id", "")
    _tname = block.get("name", "")
    # An explicit wire null beats the .get default: a null id/name
    # is a malformed block (an unmatchable id desyncs tool-result
    # pairing), refuse typed; the empty-string arm stays the
    # absent-field face.
    if _tid is None or _tname is None:
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"tool_use block id={_tid!r} name={_tname!r} "
            "(malformed envelope)")
    if not isinstance(parsed, dict):
        # The flush's arguments face: ToolCall.arguments is a dict by
        # contract -- a parser result that is not an object is a
        # malformed block (the same malformed-envelope law the
        # id/name gate above reads), never a coercion into a wrong
        # shape.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"tool_use arguments are {type(parsed).__name__}, "
            "not an object (malformed payload)")
    try:
        return ToolCall(
            id=_tid,
            name=_tname,
            arguments=parsed,
        )
    except LLMKitError as e:
        # A residual gate refusal (a non-str id/name shape past the
        # null gate) is the malformed-envelope law's construction
        # face: the refusal names the block.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"tool_use block rejected at construction: {e}",
        ) from e


def _extract_usage(
    data: dict[str, Any],
    provider_key: str | None = None,
) -> dict[str, Any] | None:
    """Extract usage info from an Anthropic streaming ``message_delta`` event.

    Anthropic puts usage in a top-level ``usage`` field on
    ``message_delta`` events. The values are cumulative -- later
    events supersede earlier ones.
    """
    if "usage" in data:
        u = data["usage"] or {}
        if not isinstance(u, dict):
            # The malformed-slot law: a non-object usage payload
            # refuses typed instead of crashing on the reads below.
            raise LLMKitMalformedResponseError(
                provider_key or "anthropic", None,
                f"message_delta carries a non-object usage "
                f"({type(u).__name__})",
            )
        # The dict shape lives in _canonical_usage (convert.py -- one
        # home for the family, shared with the non-streaming extractor);
        # the fold stays here.
        return _canonical_usage(
            input_tokens=_fold_input_tokens(u),
            output_tokens=_guard_output_tokens(
                u.get("output_tokens"), provider_key),
            cached_input_tokens=u.get("cache_read_input_tokens"),
            cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
            reasoning_tokens=_thinking_tokens(u),
        )
    return None


@dataclass
class SSEEventResult:
    """Result of processing one Anthropic SSE event.

    Fields default to no-op values. A handler that has nothing to
    contribute returns ``SSEEventResult()``.
    """
    stop_reason: str | None = None
    stop_details: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    chunk: StreamChunk | None = None
    is_message_stop: bool = False


def _handle_content_block_start(
    data: dict[str, Any], open_blocks: dict[int, dict[str, Any]],
    provider_key: str | None = None,
) -> SSEEventResult:
    """Register a new content block in open_blocks.

    An absent index still carries a block: the next free slot is
    synthesized (logged at WARNING); the block is never silently
    dropped. Deltas and stops reach the synthesized slot only when
    they carry its integer; a fully index-less wire degrades to the
    WARNING face alone.
    """
    block = data.get("content_block") or {}
    if not isinstance(block, dict):
        # The malformed-slot law: a wire shape this seam cannot read
        # refuses typed instead of crashing on the reads below.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            "content_block_start carries a non-object content_block "
            f"({type(block).__name__})",
        )
    block_type = block.get("type")
    index = data.get("index")
    if index is not None and (isinstance(index, bool)
                              or not isinstance(index, int)):
        # The bool-exclusion law, the same face the delta and stop
        # handlers already carry: True hashes as 1 and would
        # silently address open block 1 instead of refusing.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            f"content_block_start carries a non-integer index "
            f"({type(index).__name__})",
        )
    if index is None:
        # The absent-index arm: synthesize the next free slot so the
        # block reaches the delta/stop faces (a silent drop would
        # vanish tool calls); the degradation logs loudly.
        index = max(open_blocks, default=-1) + 1
        _log.warning(
            "%s content_block_start carries no index; synthesized %d",
            provider_key or "anthropic", index,
        )
    open_blocks[index] = {
        "type": block_type,
        "id": block.get("id"),
        "name": block.get("name"),
        "partial_json_buffer": "",
    }
    return SSEEventResult()


def _handle_content_block_delta(
    data: dict[str, Any], open_blocks: dict[int, dict[str, Any]],
    include_reasoning: bool | None = None,
    provider_key: str | None = None,
) -> SSEEventResult:
    """Process a delta for an open content block.

    Returns a StreamChunk for text deltas; accumulates partial JSON
    for tool_use blocks (side effect on open_blocks). Reasoning
    deltas ride ``chunk.reasoning`` behind ``include_reasoning``;
    text stays byte-identical in ``chunk.text``.
    """
    delta = data.get("delta") or {}
    index = data.get("index")
    if not isinstance(delta, dict):
        # The malformed-slot law: refuse the unreadable wire shape
        # typed instead of crashing on the reads below.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            "content_block_delta carries a non-object delta "
            f"({type(delta).__name__})",
        )
    if index is not None and (isinstance(index, bool)
                              or not isinstance(index, int)):
        # The bool-exclusion law: True hashes as 1 and would
        # silently address open block 1 instead of refusing.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            f"content_block_delta carries a non-integer index "
            f"({type(index).__name__})",
        )
    block = open_blocks.get(index) if index is not None else None
    if block is not None:
        if delta.get("type") == _DELTA_TEXT:
            text = delta.get("text", "")
            if not isinstance(text, str):
                # The malformed-slot law: a non-string text delta
                # refuses typed instead of carrying the wrong type
                # into chunk.text (which is str by contract).
                raise LLMKitMalformedResponseError(
                    provider_key or "anthropic", None,
                    f"text delta is {type(text).__name__}, "
                    "not a string (malformed payload)")
            if text:
                return SSEEventResult(chunk=StreamChunk(text=text, raw=data))
        elif delta.get("type") == _DELTA_THINKING:
            # Thinking rides chunk.reasoning whenever
            # include_reasoning is not False -- None
            # preserves (the caller did not opt out); explicit
            # False strips; True includes. In strip mode the
            # thinking slots are never populated, so the slot
            # gates below have no surface there.
            if include_reasoning is not False:
                think = delta.get("thinking", "")
                if not isinstance(think, str):
                    # The malformed-slot law, same face as the text
                    # arm: reasoning rides chunk.reasoning (str).
                    raise LLMKitMalformedResponseError(
                        provider_key or "anthropic", None,
                        f"thinking delta is {type(think).__name__}, "
                        "not a string (malformed payload)")
                if think:
                    return SSEEventResult(chunk=StreamChunk(
                        text="", reasoning=think, raw=data))
        elif delta.get("type") == _DELTA_INPUT_JSON:
            if block.get("type") == _BLOCK_TOOL_USE:
                _pj = delta.get("partial_json", "")
                # A non-string fragment would TypeError the += here:
                # the wire's malformed payload refuses typed (the
                # same malformed-slot law the stop handler reads).
                if not isinstance(_pj, str):
                    raise LLMKitMalformedResponseError(
                        provider_key or "anthropic", None,
                        f"partial_json is {type(_pj).__name__}, "
                        "not a string (malformed payload)")
                block["partial_json_buffer"] += _pj
    return SSEEventResult()


def _handle_content_block_stop(
    data: dict[str, Any],
    open_blocks: dict[int, dict[str, Any]],
    pending_tool_calls: list[ToolCall],
    partialjson_module: Any,
    provider_key: str,
) -> SSEEventResult:
    """Close a content block. For tool_use, parse JSON and append ToolCall."""
    index = data.get("index")
    # A stop for an index the stream never opened (or already
    # closed) is tolerated: pop-with-default keeps the stream
    # alive, matching _handle_content_block_delta's .get read for
    # a missing index. A bool rides the same malformed-slot law
    # the delta guard enforces: True hashes as 1 and would
    # silently close block 1 -- refuse typed, never address it.
    if isinstance(index, bool) or (index is not None and not isinstance(index, int)):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"content_block_stop index is {type(index).__name__}, "
            "not an int (malformed slot)",
        )
    block = open_blocks.pop(index, None) if index is not None else None
    if block is not None and block.get("type") == _BLOCK_TOOL_USE:
        tc = _flush_tool_call(block, partialjson_module, provider_key)
        pending_tool_calls.append(tc)
    return SSEEventResult()


def _extract_usage_from_message_start(
    data: dict[str, Any],
    provider_key: str | None = None,
) -> dict[str, Any] | None:
    """Extract usage from a ``message_start`` event.

    Unlike ``message_delta`` (top-level ``usage`` field), the
    ``message_start`` event nests usage under ``message.usage``::

        {"type": "message_start",
         "message": {"id": "...", "usage": {"input_tokens": 25}}}

    ``_extract_usage`` (the message_delta extractor) only looks at the
    top-level ``usage`` key, so it returns ``None`` for message_start.
    This dedicated extractor reads the nested path and normalizes to the
    same 5-key canonical shape as ``_extract_usage`` so the two can be
    merged by :meth:`StreamLifecycle.merge_initial_usage`.
    """
    message = data.get("message") or {}
    if not isinstance(message, dict):
        # The malformed-slot law: a non-object message payload
        # refuses typed instead of crashing on the reads below.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            f"message_start carries a non-object message "
            f"({type(message).__name__})",
        )
    u = message.get("usage") or {}
    if not u:
        return None
    # Same dict-shape home as _extract_usage (convert.py's
    # _canonical_usage); only the nested read path differs here.
    return _canonical_usage(
        input_tokens=_fold_input_tokens(u),
        output_tokens=_guard_output_tokens(
            u.get("output_tokens"), provider_key),
        cached_input_tokens=u.get("cache_read_input_tokens"),
        cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
        reasoning_tokens=_thinking_tokens(u),
    )


def _handle_message_start(
    data: dict[str, Any],
    provider_key: str | None = None,
) -> SSEEventResult:
    """Extract usage from a ``message_start`` event.

    Anthropic's ``message_start`` event carries the initial
    ``usage.input_tokens`` (the prompt) nested under ``message.usage``.
    Without a branch for this event, input_tokens are silently lost --
    only ``message_delta`` is consulted via ``_extract_usage``. The
    usage is returned on the result so the caller
    (``_process_anthropic_stream_event``) can stash it on the lifecycle
    for merging with the ``message_delta`` usage before the final chunk
    is emitted.
    """
    usage = _extract_usage_from_message_start(data, provider_key)
    return SSEEventResult(usage=usage)

def _handle_message_delta(
    data: dict[str, Any],
    provider_key: str | None = None,
) -> SSEEventResult:
    """Extract stop_reason, stop_details, and usage from a message_delta event."""
    delta = data.get("delta") or {}
    if not isinstance(delta, dict):
        # The malformed-slot law: refuse the unreadable wire shape
        # typed instead of crashing on the reads below.
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            f"message_delta carries a non-object delta "
            f"({type(delta).__name__})",
        )
    stop_reason = None
    stop_details = None
    if "stop_reason" in delta:
        stop_reason = delta["stop_reason"]
    sd = delta.get("stop_details")
    if isinstance(sd, dict):
        stop_details = sd
    usage = _extract_usage(data, provider_key)
    return SSEEventResult(stop_reason=stop_reason, stop_details=stop_details, usage=usage)


def _handle_message_stop() -> SSEEventResult:
    """Signal end of stream."""
    return SSEEventResult(is_message_stop=True)


def _sse_billing_codes(provider_key: str) -> frozenset[str]:
    """The provider's JSON ``billing_codes`` allowlist for SSE errors.

    Sourced from the bundled ``error_taxonomy``: a mid-stream
    ``error.type`` is billing iff the same allowlist the non-streaming
    429 path uses contains it -- a second hardcoded copy of the
    billing type names is banned. The check reads the shared
    per-provider singleton (stateless frozenset, so sharing it across
    streams is safe); a fresh lookup per error event would re-read
    the bundled JSON every time.
    """
    from llmkit.model_info import get_lookup

    # An unknown key reads the empty allowlist: classification
    # degrades to not-billing and never replaces the error face.
    return get_lookup(provider_key, allow_unknown=True).billing_codes()


def _handle_error(data: dict[str, Any], provider_key: str) -> NoReturn:
    """Raise the appropriate typed exception for an error event.

    Always raises — never returns: ``NoReturn`` is the PEP 484
    annotation, and the dispatch table stays type-correct because it
    reads the caller's returned handler result, not this function's.
    """
    err = data.get("error") or {}
    if not isinstance(err, dict):
        # A truthy non-dict error payload is a malformed wire
        # envelope: fail with the parser's own typed law instead of
        # dying on the .get below.
        raise LLMKitProviderError(
            provider_key, None,
            f"error event payload is {type(err).__name__}, not an object "
            f"(malformed envelope); raw: {str(data)[:200]}",
        )
    _raw_type = err.get("type")
    etype = _raw_type.strip() if isinstance(_raw_type, str) else ""
    # The 2000-char cap applies here too (one home,
    # llmkit.errors._cap_error_message): a hostile stream error
    # must not ride a multi-megabyte message into the exception.
    # The base class _code_and_message_from_body guards the message
    # with an isinstance law: a truthy non-string (a hostile 123 or
    # True) would ride len() as a bare TypeError -- a non-string
    # message rides the raw event instead.
    _raw_msg = err.get("message")
    emsg = _cap_error_message(
        _raw_msg if isinstance(_raw_msg, str) else str(data)
    )
    if etype == _ERR_AUTHENTICATION:
        raise LLMKitAuthError(provider_key, None, emsg)
    # Billing errors surface as LLMKitQuotaError (mirrors the non-streaming
    # _http_error path) so callers can distinguish a non-retryable
    # billing exhaustion from a transient rate limit. The allowlist is
    # the JSON billing_codes (see _sse_billing_codes), not a hardcoded
    # pair.
    if etype and etype.lower() in _sse_billing_codes(provider_key):
        raise LLMKitQuotaError(provider_key, None, emsg)
    if etype in _ERR_RATE_LIMIT:
        raise LLMKitRateLimitError(provider_key, None, emsg)
    raise LLMKitProviderError(
        provider_key, None,
        f"stream error: {etype or 'unknown'}: {emsg}",
    )


def _handle_sse_event(
    event_type: str,
    data: dict[str, Any],
    *,
    open_blocks: dict[int, dict[str, Any]],
    pending_tool_calls: list[ToolCall],
    partialjson_module: Any,
    provider_key: str,
    include_reasoning: bool | None = None,
) -> SSEEventResult:
    """Dispatch one SSE event to the appropriate handler.

    Returns an :class:`SSEEventResult` with named fields. Error
    events raise directly from the handler.
    """
    if event_type == _EVENT_CONTENT_BLOCK_START:
        return _handle_content_block_start(data, open_blocks, provider_key=provider_key)
    elif event_type == _EVENT_CONTENT_BLOCK_DELTA:
        return _handle_content_block_delta(
            data, open_blocks, include_reasoning, provider_key=provider_key,
        )
    elif event_type == _EVENT_CONTENT_BLOCK_STOP:
        return _handle_content_block_stop(
            data, open_blocks, pending_tool_calls,
            partialjson_module, provider_key,
        )
    elif event_type == _EVENT_MESSAGE_START:
        return _handle_message_start(data, provider_key)
    elif event_type == _EVENT_MESSAGE_DELTA:
        return _handle_message_delta(data, provider_key)
    elif event_type == _EVENT_MESSAGE_STOP:
        return _handle_message_stop()
    elif event_type == _EVENT_ERROR:
        return _handle_error(data, provider_key)
    # Unknown event type (ping, etc.) — no-op.
    return SSEEventResult()



def _process_anthropic_stream_event(
    event_type: str,
    data: dict[str, Any] | None,
    *,
    state: dict[str, Any],
    partialjson_module: Any,
    provider_key: str,
    include_reasoning: bool | None = None,
) -> Iterator[StreamChunk]:
    """One step of the Anthropic SSE stream dispatch.

    Mutates ``state`` in place (``state["open_blocks"]``,
    ``state["pending_tool_calls"]``, ``state["lifecycle"]``) and
    yields zero or more :class:`StreamChunk` objects.

    The shared piece is deliberately the per-event step rather
    than the whole loop -- a sync generator cannot consume an
    async line iterator, so the sync/async wrappers each iterate
    their own line primitive (``iter_sse_lines`` /
    ``aiter_sse_lines``) and call this function on each event.

    Shared by ``complete_stream`` / ``acomplete_stream``:
    the two stream bodies are ~95% identical (HTTP open + SSE
    dispatch + lifecycle + truncated contract), and the SSE
    providers are the most likely site for the "fixed in one
    path, missed in the other" bug class. Sharing the per-event
    processor eliminates that class at the source.

    Args:
        event_type: SSE event type (``message_start``,
            ``content_block_start``, etc.); unknown event types
            (``ping``, etc.) are a no-op.
        data: Parsed JSON payload for the event.
        state: Mutable dict with keys ``open_blocks``,
            ``pending_tool_calls``, ``lifecycle``. The caller owns
            the dict; we mutate it.
        partialjson_module: The ``partialjson`` module (deferred
            import). ``None`` when ``tools=`` was not passed; the
            caller must guard before calling us with a tool event.
        provider_key: Provider key for error messages.

    Yields:
        Zero or more :class:`StreamChunk` objects. The
        ``is_message_stop`` event yields the final accumulated
        chunk (with ``pending_tool_calls``) and signals end of
        stream via :class:`StopIteration`.
    """
    # A DONE frame (data=None) is a no-op for this provider:
    # Anthropic streams end on ``message_stop``, never
    # ``[DONE]``.
    if data is None:
        return
    if not isinstance(data, dict):
        # A truthy non-dict event payload (a bare string/scalar)
        # would crash .get below: malformed envelope, refuse typed
        # one law with the sibling provider streams.
        raise LLMKitProviderError(
            provider_key, None,
            f"SSE event payload is {type(data).__name__}, not an "
            "object (malformed envelope)",
        )
    # If the server emits tool-use blocks despite the caller not
    # supplying ``tools=``, partialjson is still None. Raise a
    # clear LLMKitNotSupportedError rather than crashing with
    # AttributeError inside the handler.
    block = data.get("content_block")
    if partialjson_module is None and isinstance(block, dict) and block.get("type") == _BLOCK_TOOL_USE:
        raise LLMKitNotSupportedError(
            provider=provider_key,
            capability="streaming tool_use without tools",
            hint=(
                "server emitted a tool_use block but the "
                "caller passed tools=None; either pass "
                'tools= or install partialjson for '
                'auto-detection (pip install "llmkit[streaming]")'
            ),
        )

    result = _handle_sse_event(
        event_type, data,
        open_blocks=state["open_blocks"],
        pending_tool_calls=state["pending_tool_calls"],
        partialjson_module=partialjson_module,
        provider_key=provider_key,
        include_reasoning=include_reasoning,
    )
    lifecycle = state["lifecycle"]
    if result.stop_reason is not None:
        lifecycle.mark_stop_reason(normalize_finish_reason(
            "anthropic", result.stop_reason))
    if result.stop_details is not None:
        lifecycle.mark_stop_details(result.stop_details)
    if result.usage is not None:
        # Route usage by event type. message_start carries the
        # initial input_tokens; message_delta carries the final
        # output_tokens. Stashing both on ``final_usage`` would let
        # the later event's usage clobber the earlier one. Instead
        # message_start stashes on lifecycle.initial_usage and
        # message_delta updates lifecycle.final_usage; the two are
        # merged at message_stop (see below) so the final chunk
        # carries both.
        if event_type == _EVENT_MESSAGE_START:
            lifecycle.mark_initial_usage(result.usage)
        else:
            lifecycle.mark_final_usage(result.usage)
    if result.chunk is not None:
        yield result.chunk
    if result.is_message_stop:
        # End of stream. Emit the final chunk with accumulated
        # state -- including all buffered tool_calls from this
        # turn. Merge the message_start usage (input_tokens) with
        # the message_delta usage (output_tokens) so the final
        # chunk carries both.
        lifecycle.mark_clean_exit()
        # A call flushed under a length finish may be cut mid-JSON:
        # mark it (the executor sees the truncation).
        if lifecycle.stop_reason == "length":
            for tc in state["pending_tool_calls"]:
                tc.truncated = True
        merged_usage = lifecycle.merge_initial_usage(lifecycle.final_usage)
        # Mark the terminal chunk final=True so consumers can
        # detect stream end without filtering on ``chunk.text``
        # (the terminal chunk has empty text). Gemini sets
        # ``final=result.is_message_stop``; this brings Anthropic
        # in line.
        yield StreamChunk(
            text="",
            raw=data,
            finish_reason=lifecycle.stop_reason,
            stop_details=lifecycle.stop_details,
            usage=merged_usage,
            tool_calls=state["pending_tool_calls"],
            final=True,
        )


def _new_anthropic_stream_state(provider_key: str) -> dict[str, Any]:
    """Fresh state dict for an Anthropic SSE stream.

    Lives next to :func:`_process_anthropic_stream_event` so the
    sync/async wrappers can initialize their per-call state
    identically. ``open_blocks`` tracks in-flight content blocks
    (keyed by index); ``pending_tool_calls`` accumulates
    ``ToolCall`` objects until the final ``message_stop``;
    ``lifecycle`` is the shared :class:`StreamLifecycle` that
    tracks clean_exit / errored / stop_reason / final_usage +
    the truncated-chunk finally contract.
    """
    return {
        "open_blocks": {},
        "pending_tool_calls": [],
        "lifecycle": StreamLifecycle(provider_key),
    }


