"""The Responses wire's semantic-event pump (spec 116, P2).

The wire streams semantic events, not chat deltas: each SSE frame
carries one typed event (``response.output_text.delta``,
``response.function_call_arguments.delta``, ``response.completed``,
...). This module owns the per-event semantics and the stream state;
the shared skeleton (``stream_template``/``astream_template``) owns
HTTP context, the 4xx body read, timeout mapping, and the
truncated-chunk contract; the chat wire's SSE policy is never driven
under this provider key.

StreamChunk contract (the shared law): ``text`` rides incremental
deltas; ``tool_calls`` ride complete invocations only (the terminal
event's response object, plus a flush of any call the wire streamed
without a terminal confirmation); the terminal chunk carries
``finish_reason`` and ``usage``; an abnormal end rides the lifecycle's
truncated marker with its committed calls flushed.
"""

from __future__ import annotations

import json
from typing import Any, Iterator, cast

from llmkit.errors import (
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
)
from llmkit.provider import _apply_include_reasoning
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_pump import SSEEvent, SSEKind
from llmkit.types import StreamChunk, ToolCall
from llmkit.providers.openai_responses.parse_responses import (
    ResponsesResult,
    _responses_response_to_chat,
)

_TERMINAL_EVENTS = ("response.completed", "response.incomplete",
                    "response.failed")


def _new_responses_stream_state(provider_key: str) -> dict[str, Any]:
    """Fresh state for one Responses SSE stream.

    ``in_flight`` tracks function-call items from their ``added``
    event through their argument deltas (keyed by item id);
    ``text_parts``/``reasoning_parts`` accumulate the streamed deltas
    so a terminal event can yield exactly its unseen remainder (the
    wire's events arrive in output order, which is what makes the
    remainder-prefix contract sound); the lifecycle tracks
    clean_exit / errored / stop_reason / final_usage.
    """
    return {
        "in_flight": {},
        "text_parts": [],
        "reasoning_parts": [],
        "completed": False,
        "lifecycle": StreamLifecycle(provider_key),
    }


def _require_str(data: dict[str, Any], key: str, face: str,
                 provider_key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"Responses wire: {face} carries a non-string {key!r} "
            f"({type(val).__name__}; malformed envelope)")
    return val


def _call_from_item(item: dict[str, Any], provider_key: str) -> ToolCall:
    # The inline seed is PROVISIONAL: consumed only when no delta
    # ever arrived (a gateway that inlines but never streams); any
    # delta supersedes it, and the done face REPLACES both. A
    # gateway that both inlines and streams therefore never
    # double-emits the arguments.
    parts = item["parts"]
    inline = item.get("inline_args")
    raw = "".join(parts) or (inline if isinstance(inline, str) else "") or "{}"
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"Responses wire: function_call arguments are not "
            f"valid JSON ({e}; malformed envelope)") from e
    if not isinstance(arguments, dict):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "Responses wire: function_call arguments decode to "
            "a non-object (malformed envelope)")
    try:
        return ToolCall(id=item["call_id"], name=item["name"],
                        arguments=arguments)
    except LLMKitError as e:
        # A residual gate refusal (a non-str id/name shape past the
        # envelope gates) is the malformed-envelope law's
        # construction face: the refusal names the item.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "Responses wire: function_call item rejected at "
            f"construction: {e}",
        ) from e


def _terminal_chunks(
    state: dict[str, Any],
    provider_key: str,
    data: dict[str, Any],
    resp: dict[str, Any],
    include_reasoning: bool | None,
) -> Iterator[StreamChunk]:
    """Resolve one terminal event through the chat parser.

    The parser is the one home for the terminal laws (status faces,
    usage vocabulary, tool-call decoding, incomplete details), so the
    stream's terminal face and the non-streaming result can never
    drift; the remainder faces keep the caller's accumulation honest
    (a terminal carries exactly what the deltas did not already say).
    """
    if state["completed"]:
        # A second terminal frame (completed after incomplete, a
        # duplicated event) must not mint a second final chunk: the
        # first terminal is the stream's only terminal face.
        return
    final = _responses_response_to_chat(provider_key, "stream", resp)
    state["completed"] = True
    state["lifecycle"].mark_stop_reason(final.finish_reason)
    state["lifecycle"].mark_final_usage(final.usage)
    state["lifecycle"].mark_clean_exit()

    if include_reasoning is False:
        # The one post-processing home rides the exact same law the
        # non-streaming twins do (a dataclasses.replace of the
        # reasoning face).
        final = cast(
            "ResponsesResult",
            _apply_include_reasoning(final, include_reasoning))

    calls = list(final.tool_calls)
    seen = {(tc.id, tc.name) for tc in calls}
    for item in state["in_flight"].values():
        # A call the wire streamed but the terminal object does not
        # confirm is flushed here so the caller can act on it; a call
        # with no streamed arguments decodes to empty arguments.
        if (item["call_id"], item["name"]) not in seen:
            calls.append(_call_from_item(item, provider_key))
    if calls:
        yield StreamChunk(tool_calls=calls, raw=data)

    text_streamed = "".join(state["text_parts"])
    if final.text.startswith(text_streamed):
        # Exactly what the deltas did not already say: the whole
        # face when nothing streamed, otherwise the unseen tail.
        text_left = final.text[len(text_streamed):]
    else:
        # A mismatch (mixed refusal/output ordering, terminal
        # drift) is suppressed, never re-sent: the caller already
        # owns the streamed prefix; double-counting would corrupt
        # its accumulation.
        text_left = ""
    reasoning_left = None
    if final.reasoning:
        streamed = "".join(state["reasoning_parts"])
        if final.reasoning.startswith(streamed):
            reasoning_left = final.reasoning[len(streamed):]
    yield StreamChunk(
        text=text_left,
        reasoning=reasoning_left,
        finish_reason=final.finish_reason,
        usage=final.usage,
        reasoning_info=final.reasoning_info,
        stop_details=getattr(final, "incomplete_details", None),
        final=True,
        raw=data,
    )


def _responses_stream_step(
    sse: SSEEvent,
    *,
    state: dict[str, Any],
    provider_key: str,
    include_reasoning: bool | None = None,
) -> Iterator[StreamChunk]:
    """Per-event semantics for the Responses stream.

    ``sse`` is a framed :class:`~llmkit.stream_pump.SSEEvent`; every
    event payload carries its ``type``. Unknown event types ride
    through untouched (the grammar grows; the pump does not gate it)
    -- the same face the non-streaming parser gives unknown output
    items.
    """
    if sse.kind is SSEKind.DONE:
        # The chat wire's [DONE] sentinel: this wire's terminal is a
        # typed response event; a bare sentinel carries nothing.
        return
    data = sse.data
    if not isinstance(data, dict):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "Responses wire: stream frame carries no event object "
            "(malformed envelope)")
    etype = data.get("type", sse.event_type)
    if not isinstance(etype, str) or not etype:
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "Responses wire: stream event carries no type (malformed "
            "envelope)")

    if etype == "response.output_text.delta":
        text = _require_str(data, "delta", "output_text.delta",
                            provider_key)
        if text:
            state["text_parts"].append(text)
            yield StreamChunk(text=text, raw=data)
    elif etype == "response.refusal.delta":
        text = _require_str(data, "delta", "refusal.delta", provider_key)
        if text:
            state["text_parts"].append(text)
            yield StreamChunk(text=text, raw=data)
    elif etype == "response.reasoning_summary_text.delta":
        text = _require_str(data, "delta", "reasoning summary delta",
                            provider_key)
        if text:
            state["reasoning_parts"].append(text)
            if include_reasoning is not False:
                yield StreamChunk(text="", reasoning=text, raw=data)
    elif etype == "response.reasoning_text.delta":
        # The raw-reasoning-text face (as some models stream it):
        # same delta shape and strip law as the summary face, one
        # accumulation home.
        text = _require_str(data, "delta", "reasoning text delta",
                            provider_key)
        if text:
            state["reasoning_parts"].append(text)
            if include_reasoning is not False:
                yield StreamChunk(text="", reasoning=text, raw=data)
    elif etype == "error":
        # A known failure event (code/message/param) is not grammar
        # growth: it raises typed, exactly like a failed status, so
        # a mid-stream provider error never reads as a network
        # cut-off downstream.
        message = data.get("message") or data.get("code") or "no detail"
        raise LLMKitProviderError(
            provider_key, None,
            f"Responses wire: stream error ({message})")
    elif etype == "response.function_call_arguments.delta":
        raw = _require_str(data, "delta", "function_call_arguments.delta",
                           provider_key)
        item_id = data.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: function_call_arguments.delta "
                "carries no item_id (malformed envelope)")
        item = state["in_flight"].get(item_id)
        if item is None:
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: function_call_arguments.delta names "
                "an unknown item (malformed envelope)")
        item["parts"].append(raw)
    elif etype == "response.function_call_arguments.done":
        args_raw = data.get("arguments")
        if not isinstance(args_raw, str):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: function_call_arguments.done carries "
                "a non-string arguments face (malformed envelope)")
        item_id = data.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: function_call_arguments.done "
                "carries no item_id (malformed envelope)")
        item = state["in_flight"].get(item_id)
        if item is None:
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: function_call_arguments.done names "
                "an unknown item (malformed envelope)")
        # The done face REPLACES the streamed deltas AND the inline
        # seed (the wire's authoritative full string -- including an
        # empty replacement, which must not resurrect a seed): a
        # regression to append would double the arguments.
        item["parts"] = [args_raw]
        item["inline_args"] = None
    elif etype == "response.output_item.added":
        item = data.get("item")
        if not isinstance(item, dict):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "Responses wire: output_item.added carries no item "
                "object (malformed envelope)")
        if item.get("type") == "function_call":
            name = item.get("name")
            call_id = item.get("call_id")
            if not isinstance(name, str) or not isinstance(call_id, str) \
                    or not name or not call_id:
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    "Responses wire: function_call added event lacks "
                    "call_id/name (malformed envelope)")
            key = item.get("id") or call_id
            state["in_flight"][key] = {
                "call_id": call_id,
                "name": name,
                "parts": [],
                "inline_args": None,
            }
            # The added event can carry an inline arguments face (a
            # gateway can; the real wire sends ""): retained as the
            # PROVISIONAL seed -- consumed by _call_from_item only
            # when no delta ever arrives, never appended beside the
            # deltas (the done face still REPLACES both).
            inlined = item.get("arguments")
            if isinstance(inlined, str) and inlined:
                state["in_flight"][key]["inline_args"] = inlined
    elif etype in _TERMINAL_EVENTS:
        # The dispatch reads the module's one home for the terminal
        # set -- never a separately written literal (the constant
        # stays load-bearing).
        resp = data.get("response")
        if not isinstance(resp, dict):
            if etype == "response.failed":
                # The failed event's detail rides the event itself;
                # hand the parser a failed response shape so the
                # status/usage laws stay one home.
                resp = {"id": data.get("id") or "",
                        "status": "failed", "error": data,
                        "output": []}
            else:
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"Responses wire: {etype} carries no response "
                    f"object (malformed envelope)")
        if etype == "response.failed":
            # One home: the parser carries the terminal laws and
            # raises typed for the failed status.
            _responses_response_to_chat(provider_key, "stream", resp)
            return
        yield from _terminal_chunks(
            state, provider_key, data, resp, include_reasoning)
    # every other event type rides through


def _flush_call(item: dict[str, Any], provider_key: str) -> ToolCall:
    """Cut-off-tolerant flush: a truncation cuts arguments mid-JSON,
    so an unparsable decode rides empty arguments (the truncated
    marker's contract); the terminal path keeps the strict decoder."""
    try:
        return _call_from_item(item, provider_key)
    except LLMKitError:
        # A malformed envelope or a gate refusal drops to the
        # degraded truncated form; the gate's nameless face reads
        # item["name"], which KeyErrors on a missing key (the loud
        # edge for an unbuildable entry).
        return ToolCall(id=item["call_id"], name=item["name"],
                        arguments={})


def _responses_stream_final(state: dict[str, Any]) -> "StreamChunk | None":
    """The truncated-chunk contract for the wire's finally block.

    The template calls ``note_finally_exception`` before this and
    yields what it returns after its finally; the marker's committed
    calls are flushed here (cut-off-tolerant), exactly like the
    shared OpenAI contract.
    """
    lifecycle = state["lifecycle"]
    lifecycle.note_finally_exception()
    if not lifecycle.clean_exit and not lifecycle.errored:
        flushed = [_flush_call(item, lifecycle.provider_key)
                   for item in state["in_flight"].values()]
        return cast(
            "StreamChunk | None",
            lifecycle.truncated_final_chunk(flushed or None))
    return None
