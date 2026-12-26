"""OpenAI SSE event machinery.

Delta extraction, in-flight tool-call accumulation and flushing,
usage extraction, and the stream state factory. The raw framing
(the ``data:`` strip, the JSON decode, the ``[DONE]`` sentinel)
rides the shared stream pump (:mod:`llmkit.stream_pump`); this
module owns the wire's per-event policy. Pure-Python; the sync and
async stream loops in :mod:`llmkit.providers.openai.provider`
share these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

from typing import Any, Iterator, cast

import logging

from llmkit.finish_reason import normalize_finish_reason
from llmkit.errors import (
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
)
from llmkit.types import StreamChunk, ToolCall, empty_usage
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_pump import SSEEvent, SSEKind
from llmkit.stream_template import _preflight
from llmkit.providers.openai.profile import OPENAI_PROFILE, ProtocolProfile
from llmkit.providers.openai.convert import (
    _WIRE_USAGE_CACHED_TOKENS,
    _WIRE_USAGE_COMPLETION_TOKENS,
    _WIRE_USAGE_COMPLETION_TOKENS_DETAILS,
    _WIRE_USAGE_PROMPT_TOKENS,
    _WIRE_USAGE_PROMPT_TOKENS_DETAILS,
    _WIRE_USAGE_REASONING_TOKENS,
    _require_usage_shape,
)

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wire literals -- one home for the OpenAI streaming protocol
# ---------------------------------------------------------------------------

# The OpenAI stream terminator sentinel. The shared framing
# (stream_pump) dispatches the literal ``data: [DONE]`` frame as
# SSEKind.DONE; the constant keeps the raw face on the terminal
# chunk.
_SSE_DONE_SENTINEL = "[DONE]"


def _openai_stream_prepare(
    provider_key: str,
    base_url: str,
    model: str,
    messages: list[Any],
    *,
    method: str,
    options: dict[str, Any] | None,
    format_schema: Any,
    tools: list[Any] | None,
    tool_choice: Any,
    seed: int | None,
    stop: list[str] | None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
    profile: ProtocolProfile = OPENAI_PROFILE,
) -> tuple[Any, dict[str, Any], str, dict[str, Any]]:
    """Shared preflight for complete_stream / acomplete_stream.

    Both transports' methods used to open with the same ~35-line block:
    validate the message list, defer the optional ``partialjson`` import
    until tools are actually requested, build the wire payload, resolve
    the URL, and initialize the per-call stream state. That block is
    transport-agnostic -- the only sync/async divergence is the HTTP
    context manager, line iteration, and body read, which the caller
    owns. Extracting the preflight removes the "fixed in one path, missed
    in the other" drift surface at its largest source.

    Returns ``(partialjson_module_or_None, payload, url, state)``.
    The preflight validates FIRST (the method-named
    empty-list guard + full ``validate_messages`` via the template's
    ``_preflight``) so bad input raises the typed request error
    before the payload build can crash in conversion; the template's
    own preflight remains the skeleton's boundary.
    :class:`LLMKitNotSupportedError` is raised here when tools were
    requested without the optional ``partialjson`` install.
    """
    from llmkit.providers.openai.convert import _build_payload

    # Validate BEFORE the payload build so bad input raises the
    # typed request error before conversion can crash (error
    # precedence matches the non-streaming path); the template's
    # preflight remains the skeleton's boundary.
    _preflight(method, messages)

    # Deferred optional-dep import (spec 102); rebind intentional.
    # The text-only streaming path never pays for the import.
    partialjson: Any = None
    if tools:
        try:
            import partialjson as _pj  # deferred optional import
            partialjson = _pj
        except ImportError as e:
            raise LLMKitNotSupportedError(
                provider=provider_key,
                capability="streaming with tools",
                hint=(
                    "streaming with tools requires the "
                    "'partialjson' package; install it "
                    'with pip install "llmkit[streaming]"'
                ),
            ) from e

    payload = _build_payload(
        model, messages, stream=True, options=options,
        format_schema=format_schema, tools=tools, tool_choice=tool_choice,
        seed=seed, stop=stop, reasoning=reasoning, output_cap=output_cap, model_info=model_info,
        profile=profile,
    )
    url = f"{base_url}/v1/chat/completions"
    state = _new_openai_stream_state(provider_key)
    return partialjson, payload, url, state


def _openai_stream_final(
    state: dict[str, Any],
    partialjson_module: Any,
) -> "StreamChunk | None":
    """Shared truncated-chunk contract for a stream's finally block.

    Both transports' finally blocks ran the same three-step contract:
    detect an early close (GeneratorExit in flight) and mark it, then --
    when the stream did not exit cleanly and no typed error was raised --
    flush any in-flight tool calls (cut-off-tolerant) and build the final
    ``truncated=True`` chunk. The only thing the generator itself must do
    is yield the returned chunk (a helper cannot yield on the generator's
    behalf), so this returns the chunk or ``None``.

    ``sys.exc_info()`` is queried here because this runs from inside the
    generator's finally block, so the active exception (if any) is the one
    that triggered the finally -- exactly the context the inline code
    relied on.
    """
    state["lifecycle"].note_finally_exception()
    if not state["lifecycle"].clean_exit and not state["lifecycle"].errored:
        flushed = _flush_in_flight(state["in_flight"], partialjson_module)
        return cast("StreamChunk | None", state["lifecycle"].truncated_final_chunk(flushed))
    return None


def _extract_delta(
    choice: dict[str, Any], provider_key: str = "openai"
) -> tuple[str, list[dict[str, Any]] | None, str | None]:
    """Extract (text, tool_call_deltas, finish_reason) from a choice dict.

    - ``text``: the ``delta.content`` value (may be ``""``).
    - ``tool_call_deltas``: the ``delta.tool_calls`` list (may be ``None``).
    - ``finish_reason``: the ``choice.finish_reason`` value (may be ``None``).

    The delta envelope is not trusted: a truthy non-object delta (a
    bare string, a list) would crash the ``.get`` reads below, and a
    truthy non-string content would break every text consumer -- both
    refuse with the typed malformed-envelope error, one law with the
    choice and tool-call accumulation faces.
    """
    delta = choice.get("delta") or {}
    if not isinstance(delta, dict):
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"stream choice carries a non-object delta "
            f"({type(delta).__name__}; malformed envelope)",
        )
    content = delta.get("content")
    if content is not None and not isinstance(content, str):
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"stream delta content is {type(content).__name__}, not a "
            "string (malformed envelope)",
        )
    text = content or ""
    tcs = delta.get("tool_calls") or None
    finish_reason = choice.get("finish_reason")
    return text, tcs, finish_reason


def _accumulate_tool_call_delta(
    in_flight: dict[int, dict[str, Any]],
    tc_delta: dict[str, Any],
    provider_key: str = "openai",
) -> None:
    """Accumulate a single tool-call delta into the ``in_flight`` buffer.

    OpenAI streams tool calls incrementally: each delta carries a
    fragment of the ``function.arguments`` JSON string, and the id/name
    may appear only on the first delta.  We buffer by ``index``.
    """
    if not isinstance(tc_delta, dict):
        # A non-object tool_calls entry (a bare string) would crash
        # .get below: malformed envelope, refuse typed.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"tool-call delta is {type(tc_delta).__name__}, not an "
            "object (malformed envelope)",
        )
    idx = tc_delta.get("index")
    if idx is None:
        # The index is the correlation key associating streamed
        # argument fragments; a delta without one cannot be
        # associated. Fail loud with the typed malformed-envelope
        # error (retryable-transient per retry.py).
        raise LLMKitMalformedResponseError(
            provider_key,
            200,
            f"tool-call delta carries no index (cannot associate "
            f"argument fragments); delta: {tc_delta!r}",
        )
    if not isinstance(idx, int) or isinstance(idx, bool):
        # The index is the correlation key fragments buffer under, so
        # it must be the real int face before anything buffers: a
        # string index would fork them into a second key space and the
        # call would never assemble; an unhashable index would raise
        # bare TypeError out of setdefault; a bool would happily
        # collide with 0/1. One law with the no-index face.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"tool-call delta index is {type(idx).__name__}, not an "
            f"int (malformed envelope); delta: {tc_delta!r}",
        )
    entry = in_flight.setdefault(idx, {
        "id": "",
        "name": "",
        "arguments_buffer": "",
    })
    if "id" in tc_delta and tc_delta["id"]:
        entry["id"] = tc_delta["id"]
    func = tc_delta.get("function")
    if func is not None and not isinstance(func, dict):
        # A truthy non-dict function would crash the reads below --
        # malformed envelope, typed refuse one law with the
        # non-string-arguments face.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "tool-call delta carries a non-object function field "
            f"({type(func).__name__}; malformed envelope)",
        )
    if func is None:
        func = {}
    if "name" in func and func["name"]:
        entry["name"] = func["name"]
    if "arguments" in func and func["arguments"] is not None:
        # Append the partial JSON string -- a non-string fragment
        # cannot concatenate and refuses with this accumulator's typed
        # malformed-envelope face, never a bare TypeError.
        fragment = func["arguments"]
        if not isinstance(fragment, str):
            raise LLMKitMalformedResponseError(
                provider_key,
                200,
                f"tool-call delta carries non-string arguments: "
                f"{type(fragment).__name__}; delta: {tc_delta!r}",
            )
        entry["arguments_buffer"] += fragment


def _flush_in_flight_strict(
    in_flight: dict[int, dict[str, Any]],
    partialjson_module: Any,
    provider_key: str,
) -> list[ToolCall]:
    """Flush accumulated tool calls, raising on parse failure.

    Used in the ``[DONE]`` handler where a parse failure should raise
    ``LLMKitProviderError`` rather than silently falling back to empty args.
    partialjson is defensive: if the buffer is incomplete (e.g.
    the chunk with finish_reason=tool_calls was cut off), it returns
    the best-effort valid tree. The parse loop itself lives once in
    :func:`_flush_in_flight_core` (``strict=True``) -- the tolerant
    twin differs only in error policy.
    """
    return _flush_in_flight_core(
        in_flight, partialjson_module, provider_key, strict=True,
    )


def _flush_in_flight(
    in_flight: dict[int, dict[str, Any]],
    partialjson_module: Any,
) -> list[ToolCall]:
    """Flush accumulated tool calls, tolerating parse failure.

    Used in the truncated-chunk ``finally`` block.  On parse failure,
    falls back to an empty dict rather than raising. Same parse loop
    as the strict twin (:func:`_flush_in_flight_core`,
    ``strict=False``) -- only the error policy differs.
    """
    return _flush_in_flight_core(
        in_flight, partialjson_module, "", strict=False,
    )


def _flush_in_flight_core(
    in_flight: dict[int, dict[str, Any]],
    partialjson_module: Any,
    provider_key: str,
    *,
    strict: bool,
) -> list[ToolCall]:
    """The in-flight tool-call flush loop -- one home for both policies.

    Walks the buffered entries in index order, parses each
    ``arguments_buffer`` (empty buffer -> ``{}``; partialjson for the
    defensive cut-off-tolerant parse) and builds a :class:`ToolCall`.
    Only the ERROR POLICY differs between the two call sites:

    - ``strict=True`` (the ``[DONE]`` handler): a missing partialjson
      install with a non-empty buffer, a parse failure, a non-object
      tree, or a malformed entry raises ``LLMKitProviderError`` -- fail
      loud.
    - ``strict=False`` (the truncated-chunk ``finally``): the same
      loop degrades -- empty args on parse failure / no module, drop
      the entry on a construction failure -- logging at debug so the
      silent fallback stays visible in diagnostics. The finally block
      must never crash the generator unwind.
    """
    tool_calls: list[ToolCall] = []
    for _idx, entry in sorted(in_flight.items()):
        raw = entry["arguments_buffer"] if strict else (entry.get("arguments_buffer") or "")
        parsed: dict[str, Any]
        if not raw:
            parsed = {}
        elif partialjson_module is None:
            if strict:
                # No partialjson installed and a non-empty buffer —
                # cannot parse; fail loud (the caller already raised
                # LLMKitNotSupportedError when it could, so a buffer here
                # means tools= was passed and the buffer is real).
                raise LLMKitProviderError(
                    provider_key,
                    200,
                    f"Failed to parse tool_call arguments: "
                    f"partialjson is not installed; raw: {raw!r}",
                )
            # Tolerant path — an incomplete buffer cannot be parsed
            # without the module; fall back to an empty dict instead of
            # crashing the truncated-chunk finally with AttributeError.
            _log.debug(
                "openai sse: partialjson not installed; emitting "
                "in-flight tool call %r with empty arguments",
                entry.get("name"),
            )
            parsed = {}
        else:
            try:
                _parser = partialjson_module.JSONParser()
                _parsed = _parser.parse(raw)
                if isinstance(_parsed, dict):
                    parsed = _parsed
                elif strict:
                    # The strict policy raises LLMKitProviderError for malformed
                    # tool arguments; a non-object tree is exactly that.
                    # The tolerant twin keeps its documented {} degrade.
                    raise LLMKitProviderError(
                        provider_key,
                        200,
                        "tool_call arguments must be a JSON object; "
                        f"raw: {raw!r}",
                    )
                else:
                    _log.debug(
                        "openai sse: non-object tool arguments for "
                        "%r; emitting empty arguments",
                        entry.get("name"),
                    )
                    parsed = {}
            except (ValueError, KeyError) as e:
                if strict:
                    raise LLMKitProviderError(
                        provider_key,
                        200,
                        f"Failed to parse tool_call arguments: "
                        f"{e}; raw: {raw!r}",
                    ) from e
                _log.debug(
                    "openai sse: parse failed for in-flight tool call "
                    "%r; emitting empty arguments",
                    entry.get("name"),
                )
                parsed = {}
        try:
            tool_calls.append(ToolCall(
                id=entry.get("id", ""),
                name=entry.get("name", ""),
                arguments=parsed,
            ))
        except LLMKitError as e:
            # Construction refusal on a single in-flight entry (the
            # typed ToolCall gate: a non-str id/name shape, a
            # non-dict arguments shape) rides the degrade arm. Strict:
            # the malformed entry propagates (the loud policy).
            # Tolerant: drop the entry rather than failing the whole
            # flush -- but log it at debug so the silent drop is
            # visible in diagnostics instead of vanishing.
            if strict:
                raise LLMKitProviderError(
                    provider_key,
                    200,
                    f"tool_call arguments failed to flush: {e}; raw: {raw!r}",
                ) from e
            _log.debug(
                "openai sse: dropping in-flight tool call %r during "
                "flush: %s", entry, e,
            )
    return tool_calls


def _extract_usage(
    data: dict[str, Any], *, provider_key: str = "openai"
) -> dict[str, Any] | None:
    """Extract usage info from an OpenAI streaming chunk.

    OpenAI puts usage in a top-level field on the last chunk
    (when stream_options.include_usage=true). The shape gate reads
    one home with the converter (providers/openai/convert).
    """
    if "usage" in data and data["usage"]:
        # A truthy non-dict usage slot rides the same null-slot face
        # as the non-streaming extractor (providers/openai/convert):
        # the twin must not crash inside the shape gate on a string
        # slot -- the dict reads below ride an empty shape (all-None).
        u = data["usage"] if isinstance(data["usage"], dict) else {}
        _require_usage_shape(u, provider_key)
        # Canonical shape via the shared helper -- one home for the
        # 5-key set (CANONICAL_USAGE_KEYS) instead of independent
        # copies per extractor.
        usage = empty_usage()
        usage["input_tokens"] = u.get(_WIRE_USAGE_PROMPT_TOKENS)
        usage["output_tokens"] = u.get(_WIRE_USAGE_COMPLETION_TOKENS)
        if _WIRE_USAGE_COMPLETION_TOKENS_DETAILS in u:
            # Non-dict details read as absent (the null-slot law).
            details = u[_WIRE_USAGE_COMPLETION_TOKENS_DETAILS]
            if isinstance(details, dict):
                usage["reasoning_tokens"] = details.get(_WIRE_USAGE_REASONING_TOKENS)
        if _WIRE_USAGE_PROMPT_TOKENS_DETAILS in u:
            details = u[_WIRE_USAGE_PROMPT_TOKENS_DETAILS]
            if isinstance(details, dict):
                # Streaming parity with the non-streaming extractor:
                # OpenAI's automatic prompt cache reports cached_tokens
                # here (honest None when absent).
                usage["cached_input_tokens"] = details.get(_WIRE_USAGE_CACHED_TOKENS)
        return usage
    return None


def _openai_stream_terminal(
    *,
    state: dict[str, Any],
    partialjson_module: Any,
    provider_key: str,
) -> Iterator[StreamChunk]:
    """The ``[DONE]`` terminal face (the framing arrives it as kind=DONE).

    Flushes buffered tool calls parse-strict, marks clean exit, and
    yields the terminal chunk carrying the accumulated state
    (finish_reason, stop details, usage) and the raw sentinel face.
    partialjson is defensive: if the buffer is incomplete (e.g. the
    chunk with finish_reason=tool_calls was cut off), it returns the
    best-effort valid tree. partialjson may be None if the caller
    didn't pass tools= but the server still buffered tool_calls --
    refuse to silently swallow them (raise clearly so the caller
    knows to retry with tools=).
    """
    lifecycle = state["lifecycle"]
    in_flight = state["in_flight"]

    if in_flight and partialjson_module is None:
        raise LLMKitNotSupportedError(
            provider=provider_key,
            capability="streaming tool_calls without tools",
            hint=(
                "server streamed tool_calls but the "
                "caller passed tools=None; either "
                "pass tools= or install partialjson "
                'for auto-detection (pip install "llmkit[streaming]")'
            ),
        )
    tool_calls = _flush_in_flight_strict(
        in_flight, partialjson_module, provider_key,
    )
    lifecycle.mark_clean_exit()
    # Under a length finish the arguments buffer may be cut
    # mid-JSON -- mark the flushed calls.
    if lifecycle.stop_reason == "length":
        for tc in tool_calls:
            tc.truncated = True
    yield StreamChunk(
        text="",
        raw={"data": _SSE_DONE_SENTINEL},
        finish_reason=lifecycle.stop_reason,
        stop_details=lifecycle.stop_details,
        usage=lifecycle.final_usage,
        tool_calls=tool_calls,
        final=True,
    )


def _process_openai_stream_line(
    data: dict[str, Any],
    *,
    state: dict[str, Any],
    partialjson_module: Any,
    provider_key: str,
    profile: ProtocolProfile = OPENAI_PROFILE,
    include_reasoning: bool | None = None,
    reasoning_declared: bool = False,
) -> Iterator[StreamChunk]:
    """One step of the OpenAI SSE data dispatch (framed).

    ``data`` is the JSON-decoded object payload of one DATA event:
    the shared framing (:mod:`llmkit.stream_pump`) owns the raw-line
    strip, the JSON decode, and the ``[DONE]`` sentinel (arrived as
    ``SSEKind.DONE``, consumed through :func:`_openai_stream_terminal`
    via :func:`_openai_stream_step`). Processes the decoded chunk
    against the per-call stream state, mutating ``state`` in place
    (``in_flight`` tool-call deltas; ``lifecycle`` clean_exit /
    errored / stop_reason / final_usage + the truncated-chunk
    finally contract) and yielding zero or more StreamChunk objects.
    """
    lifecycle = state["lifecycle"]
    in_flight = state["in_flight"]

    # OpenAI puts usage in a top-level field on the last chunk
    # (when stream_options.include_usage=true).
    usage = _extract_usage(data, provider_key=provider_key)
    if usage is not None:
        lifecycle.mark_final_usage(usage)
    choices = data.get("choices") or []
    if not isinstance(choices, list):
        # A truthy non-list choices row would crash the [0] read
        # below: malformed envelope, refuse typed.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"stream choices row is {type(choices).__name__}, not a "
            "list (malformed envelope)",
        )
    if not choices:
        return
    choice = choices[0]
    if not isinstance(choice, dict):
        # A truthy non-dict choice entry would crash the reads below:
        # malformed envelope, refuse typed one law with the
        # tool-call delta face.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"stream choice is {type(choice).__name__}, not an "
            "object (malformed envelope)",
        )
    text, tcs, fr = _extract_delta(choice, profile.provider_key)
    # Reasoning text (profile-declared wire fields, precedence order). Surfaced
    # only when the profile has such fields, the model's row declares
    # reasoning_text (fail-closed default False), and include_reasoning is not
    # False (the strip law; None never strips).
    delta = choice.get("delta") or {}
    reasoning_delta = next(
        (delta[f] for f in profile.reasoning_fields if delta.get(f)), None
    )
    surface_reasoning = bool(profile.reasoning_fields) and reasoning_declared and include_reasoning is not False
    # Text deltas (and surfaced reasoning): yield immediately.
    if text or (surface_reasoning and reasoning_delta):
        yield StreamChunk(
            text=text,
            reasoning=reasoning_delta if surface_reasoning else None,
            raw=data,
        )
    # Tool-call deltas: accumulate by index.
    if tcs:
        if not isinstance(tcs, list):
            raise LLMKitMalformedResponseError(
                provider_key,
                200,
                "stream delta tool_calls must be a list, got "
                f"{type(tcs).__name__}",
            )
        # partialjson may be None if tools= was not
        # passed. Buffering the delta strings is harmless and
        # lets the [DONE] handler detect the unexpected
        # tool_call stream and raise a clear error.
        for tc_delta in tcs:
            _accumulate_tool_call_delta(in_flight, tc_delta, profile.provider_key)
    # Track the finish_reason from the last non-empty choice.
    if fr:
        lifecycle.mark_stop_reason(normalize_finish_reason(profile.provider_key, fr))


def _openai_stream_step(
    sse: "SSEEvent",
    *,
    state: dict[str, Any],
    partialjson_module: Any,
    provider_key: str,
    profile: ProtocolProfile = OPENAI_PROFILE,
    include_reasoning: bool | None = None,
    reasoning_declared: bool = False,
) -> Iterator[StreamChunk]:
    """Per-event SSE policy for the OpenAI stream loops (framed).

    The stream loops share one per-event dispatch: the framing
    (:mod:`llmkit.stream_pump`) owns the raw-line strip and the JSON
    decode, and dispatches OpenAI's literal ``data: [DONE]`` frame
    as ``SSEKind.DONE``; a DATA event's decoded object feeds
    :func:`_process_openai_stream_line`, the DONE terminator feeds
    :func:`_openai_stream_terminal` (the tool-call flush + the
    final chunk). The caller owns the transport loop, the
    ``state["lifecycle"].clean_exit`` check after each step, and
    the truncated-chunk ``finally`` (:func:`_openai_stream_final`).
    """
    if sse.kind is SSEKind.DONE:
        yield from _openai_stream_terminal(
            state=state,
            partialjson_module=partialjson_module,
            provider_key=provider_key,
        )
        return
    data = sse.data
    if not isinstance(data, dict):
        # A non-dict DATA payload cannot ride the framing (the pump's
        # _parse_sse_event refuses it before dispatch); the belt keeps
        # the wire's own typed refusal for any direct consumer.
        raise LLMKitMalformedResponseError(
            provider_key, 200,
            f"stream frame is {type(data).__name__}, not an object "
            "(malformed envelope)",
        )
    yield from _process_openai_stream_line(
        data,
        state=state,
        partialjson_module=partialjson_module,
        provider_key=provider_key,
        profile=profile,
        include_reasoning=include_reasoning,
        reasoning_declared=reasoning_declared,
    )


def _new_openai_stream_state(provider_key: str) -> dict[str, Any]:
    """Fresh state dict for an OpenAI SSE stream.

    Lives next to :func:`_process_openai_stream_line` so the
    sync/async wrappers can initialize their per-call state
    identically. ``in_flight`` accumulates tool-call deltas
    keyed by index; ``lifecycle`` is the shared
    :class:`StreamLifecycle` that tracks clean_exit / errored /
    stop_reason / final_usage + the truncated-chunk finally
    contract.
    """
    return {
        "in_flight": {},
        "lifecycle": StreamLifecycle(provider_key),
    }


