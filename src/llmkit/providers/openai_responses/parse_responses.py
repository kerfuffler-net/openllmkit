"""OpenAI Responses wire: output-items parsing (spec 116).

Owns the typed-items parser that converts a ``/v1/responses`` body into
a :class:`ResponsesResult`, plus the result dataclass itself. The
envelope guards mirror the chat parser's malformed-face law (a 200 with
the wrong shape refuses typed); status faces decode honestly
(``incomplete`` keeps the output it produced and rides finish_reason
``length``; ``failed`` raises the provider's error detail typed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from llmkit.errors import (
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
)
from llmkit.types import ChatResponse, ToolCall, empty_usage


def _usage_count_typed(
    provider_key: str, name: str, value: Any,
) -> int | None:
    """One typed-count gate for every usage slot: an absence rides
    None (the canonical cache slot); a non-integer (bool included)
    or a negative count refuses typed with the sign named for a
    type-correct value."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"usage slot: {name} is {type(value).__name__}, "
            "not an integer token count",
        )
    if value < 0:
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"usage slot: {name} is a negative token count ({value})",
        )
    return value


@dataclass
class ResponsesResult(ChatResponse):
    """The Responses wire face on the canonical response.

    Everything ChatResponse carries behaves identically; the
    wire-specific faces ride here: ``response_id`` (the id the state
    faces replay via ``previous_response_id``), ``store`` (the wire's
    stored-row face as echoed), ``incomplete_details`` (present on a
    length-finish), and ``output_items`` (the raw typed items, the
    replay face for round trips)."""

    response_id: str = ""
    store: bool | None = None
    incomplete_details: dict[str, Any] | None = None
    output_items: list[dict[str, Any]] | None = None


def _require_dict(item: Any, where: str, provider_key: str,
                  ) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    raise LLMKitMalformedResponseError(
        provider_key, None,
        f"Responses wire: {where} carries a non-object item "
        f"({type(item).__name__})")


def _responses_response_to_chat(
    provider_key: str, model: str, data: dict[str, Any]
) -> ResponsesResult:
    """Convert a ``/v1/responses`` body to a :class:`ResponsesResult`.

    Output items decode by type: ``message`` extracts output_text (and
    refusal) parts, ``reasoning`` extracts summary_text into the
    reasoning face, ``function_call`` becomes a ToolCall with its
    arguments parsed (the chat contract's dict face). Unknown item
    types stay in ``raw``/``output_items`` without crashing -- the
    wire evolves forward; a known type with the wrong shape refuses
    typed. Terminal faces: ``incomplete`` rides finish_reason
    ``length`` with the produced output kept; ``failed`` raises the
    provider's error detail typed."""
    if not isinstance(data, dict):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"Responses wire: 200 body is not an object "
            f"({type(data).__name__}; malformed envelope)")
    items = data.get("output")
    if items is None:
        items = []
    if not isinstance(items, list):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"Responses wire: output is a non-list container "
            f"({type(items).__name__}; malformed envelope)")

    status = data.get("status", "completed")
    if status not in ("completed", "incomplete", "failed"):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"Responses wire: status {status!r} is not a known terminal "
            f"face ({type(status).__name__}; malformed envelope)")
    error = data.get("error")
    if status == "failed":
        detail = ""
        if isinstance(error, dict):
            detail = str(error.get("message") or error.get("code") or "")
        raise LLMKitProviderError(
            provider_key, None,
            f"the wire returned status=failed: {detail or '(no detail)'}")

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    kept_items: list[dict[str, Any]] = []
    for item in items:
        d = _require_dict(item, "output", provider_key)
        kept_items.append(d)
        itype = d.get("type")
        if itype == "message":
            content = d.get("content")
            if content is None:
                content = []
            if not isinstance(content, list):
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"Responses wire: message item content is a non-list "
                    f"({type(content).__name__}; malformed envelope)")
            for part in content:
                p = _require_dict(part, "message content", provider_key)
                ptype = p.get("type")
                if ptype == "output_text":
                    text_parts.append(str(p.get("text") or ""))
                elif ptype == "refusal":
                    text_parts.append(str(p.get("refusal") or ""))
                # Unknown part types carry in output_items un-crashed.
        elif itype == "reasoning":
            summary = d.get("summary") or []
            if isinstance(summary, list):
                for part in summary:
                    p = _require_dict(part, "reasoning summary", provider_key)
                    if p.get("type") == "summary_text":
                        reasoning_parts.append(str(p.get("text") or ""))
        elif itype == "function_call":
            call_id = d.get("call_id")
            name = d.get("name")
            if not call_id or not name:
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    "Responses wire: function_call item lacks "
                    "call_id/name (malformed envelope)")
            raw_args = d.get("arguments")
            if isinstance(raw_args, dict):
                arguments = raw_args
            else:
                try:
                    arguments = json.loads(raw_args) if raw_args else {}
                except (TypeError, ValueError) as e:
                    raise LLMKitMalformedResponseError(
                        provider_key, None,
                        f"Responses wire: function_call arguments are not "
                        f"valid JSON ({e}; malformed envelope)")
                if not isinstance(arguments, dict):
                    raise LLMKitMalformedResponseError(
                        provider_key, None,
                        "Responses wire: function_call arguments decode "
                        "to a non-object (malformed envelope)")
            try:
                tool_calls.append(
                    ToolCall(id=call_id, name=name, arguments=arguments))
            except LLMKitError as e:
                # A residual gate refusal (a non-str id/name shape,
                # a non-dict arguments shape past the envelope gates)
                # is the malformed-envelope law's construction face.
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    "Responses wire: function_call item rejected at "
                    f"construction: {e}",
                ) from e
        # Unknown item types ride output_items; the parser never
        # crashes on forward evolution.
    text = "".join(text_parts)
    if status == "incomplete":
        finish_reason = "length"
        details = data.get("incomplete_details")
        details = details if isinstance(details, dict) else None
    elif tool_calls:
        finish_reason = "tool_calls"
        details = None
    else:
        finish_reason = "stop"
        details = None

    usage_raw = data.get("usage")
    usage: dict[str, Any] | None = None
    if isinstance(usage_raw, dict):
        # One canonical usage shape: every canonical key present
        # (cache slots ride None, never absent), no ad-hoc keys past
        # the canonical set, and the count slots integer-gated at the
        # parse face (the family taxonomy: provider data-shape errors
        # are the malformed face, never a caller-input error).
        for _slot in ("input_tokens", "output_tokens", "reasoning_tokens",
                      "cached_input_tokens"):
            # One gate, one honest message: type faults name the
            # type, sign faults name the sign (B2's own face).
            _usage_count_typed(
                provider_key, _slot, usage_raw.get(_slot))
        usage = empty_usage()
        usage["input_tokens"] = usage_raw.get("input_tokens")
        usage["output_tokens"] = usage_raw.get("output_tokens")
        out_details = usage_raw.get("output_tokens_details")
        if out_details is not None and not isinstance(out_details, dict):
            # One discipline beside the container face (output's non-list
            # refuses typed): a malformed detail object is a wire fault,
            # never a silent skip on the slots this gate hardens.
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "usage slot: output_tokens_details is "
                f"{type(out_details).__name__}, not an object",
            )
        if isinstance(out_details, dict):
            usage["reasoning_tokens"] = _usage_count_typed(
                provider_key, "output_tokens_details.reasoning_tokens",
                out_details.get("reasoning_tokens"))
        in_details = usage_raw.get("input_tokens_details")
        if in_details is not None and not isinstance(in_details, dict):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "usage slot: input_tokens_details is "
                f"{type(in_details).__name__}, not an object",
            )
        if isinstance(in_details, dict):
            usage["cached_input_tokens"] = _usage_count_typed(
                provider_key, "input_tokens_details.cached_tokens",
                in_details.get("cached_tokens"))

    store = data.get("store")
    return ResponsesResult(
        text=text,
        raw=data,
        model=model,
        provider=provider_key,
        usage=usage,
        finish_reason=finish_reason,
        reasoning="".join(reasoning_parts) or None,
        tool_calls=tool_calls,
        response_id=str(data.get("id") or ""),
        store=store if isinstance(store, bool) else None,
        incomplete_details=details,
        output_items=kept_items,
    )
