"""Gemini response side: chat and embed response parsing, usage mapping and the per-event SSE handler. Pure functions, no transport.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from typing import Any

from llmkit.finish_reason import normalize_finish_reason, reasons_mapping
from llmkit.errors import LLMKitError, LLMKitProviderError
from llmkit.types import ChatResponse, MediaBlock, StreamChunk, ToolCall, empty_usage
from llmkit.providers.gemini.convert import _part_provider_data


def _blocked_finish_reasons() -> tuple[str, ...]:
    """The blocked finish-reason set, derived PER USE from the shared
    table (finish_reason.reasons_mapping): every gemini value that
    normalizes to content_filter. Per-use derivation keeps
    register_native -- the documented recovery door for a shipped-new
    reason -- live on both parse paths; an import-time snapshot would
    freeze the table's pre-registration face and let a newly
    registered block parse as empty-but-successful."""
    return reasons_mapping("gemini", "content_filter")


_UM_PROMPT_TOKENS = "promptTokenCount"


_UM_CANDIDATE_TOKENS = "candidatesTokenCount"


_UM_THOUGHT_TOKENS = "thoughtsTokenCount"


_UM_CACHED_TOKENS = "cachedContentTokenCount"


def _typed_token_count(
    provider_key: str, value: Any, field: str,
) -> int | None:
    """One ``usageMetadata`` count, typed: an absent field rides the
    honest None; an int rides whole; anything else (a bool -- JSON
    true/false would pass a plain int check -- a string, a float) is
    a malformed payload, refused typed. Billed counts never ride junk
    and never masquerade as numbers; a negative count is malformed
    billing data."""
    if value is None:
        return None
    if not (isinstance(value, int) and not isinstance(value, bool)):
        raise LLMKitProviderError(
            provider_key, None,
            f"usageMetadata {field!r} is {type(value).__name__}, "
            "not an int (malformed payload)",
        )
    if value < 0:
        # A negative count is well-typed but malformed billing data:
        # its own face, not the type refusal.
        raise LLMKitProviderError(
            provider_key, None,
            f"usageMetadata {field!r} is negative ({value}); token "
            "counts are non-negative (malformed payload)",
        )
    return value


def _gemini_output_total(
    um: dict[str, Any], provider_key: str,
) -> int | None:
    """Billed output total: Gemini's candidatesTokenCount EXCLUDES
    thought tokens, which are billed as output, so the canonical
    output_tokens is candidates + thoughts and reasoning_tokens
    carries the thinking subset. Counts ride typed (junk is a
    malformed payload, never a guessed number)."""
    cand = um.get(_UM_CANDIDATE_TOKENS)
    thoughts = um.get(_UM_THOUGHT_TOKENS)
    if cand is None and thoughts is None:
        return None
    total = 0
    for field, value in (
        (_UM_CANDIDATE_TOKENS, cand),
        (_UM_THOUGHT_TOKENS, thoughts),
    ):
        count = _typed_token_count(provider_key, value, field)
        if count is not None:
            total += count
    return total


def _prompt_block_reason(
    data: dict[str, Any], provider_key: str,
) -> Any:
    """Extract the prompt-level safety-block reason, or None.

    The single extraction for the ``promptFeedback`` -> ``blockReason``
    check, shared by the success-body parser (``_parse_response``), the
    SSE handler, and the error-body path (``GeminiProvider._http_error``
    imports this): a blocked prompt raises
    ``LLMKitProviderError("prompt blocked: ...")`` with the same
    message everywhere.

    Shape-first: a truthy non-dict ``promptFeedback`` (string, list)
    would crash the ``.get`` read -- malformed envelope, typed.
    """
    pf = data.get("promptFeedback") or {}
    if not isinstance(pf, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"promptFeedback is {type(pf).__name__}, not an object "
            "(malformed envelope)",
        )
    return pf.get("blockReason")


def _part_to_tool_call(
    part: dict[str, Any], provider_key: str,
) -> ToolCall:
    """The one ``functionCall`` part -> ``ToolCall`` conversion.

    Shared by the non-streaming parser (``_parse_response``) and the
    SSE handler (``_handle_gemini_sse_event``): id/name/args defaults
    plus the thoughtSignature provider_data riding beside the call.
    """
    fc = part["functionCall"]
    if not isinstance(fc, dict):
        # Shape-first at every nesting level: a malformed part (string,
        # list, null) arrives as the typed refusal, not an
        # AttributeError from a dict read.
        raise LLMKitProviderError(
            provider_key, None,
            f"functionCall part is {type(fc).__name__}, not an object: "
            f"{str(fc)[:200]!r}",
        )
    _call_name = fc.get("name")
    if not _call_name:
        # Gemini's parser law: a typed refusal for malformed wire
        # payloads. Gemini omits ``id`` on legitimate functionCall
        # parts (the designed "" default), so only a missing name is
        # malformed.
        # A hostile part must not ride a multi-megabyte message into
        # the exception (the sse cap law): head only.
        raise LLMKitProviderError(
            provider_key, None,
            f"functionCall part carries no/null name: {str(fc)[:200]!r}",
        )
    try:
        return ToolCall(
            # No falsy laundering: an ABSENT id stays the designed
            # "" default, but a present non-string id (null, 0, [])
            # rides the gate's refusal face; the same law for args
            # (absent -> {}, a present non-dict refuses typed).
            id=fc.get("id", ""),
            name=_call_name,
            arguments=fc.get("args", {}),
            provider_data=_part_provider_data(part),
        )
    except LLMKitError as e:
        # A residual gate refusal (a non-string id shape past the
        # name gate) is the malformed-envelope law's construction
        # face, with the raw part named.
        raise LLMKitProviderError(
            provider_key, None,
            f"functionCall part rejected at construction: {e}; "
            f"raw: {str(fc)[:200]!r}",
        ) from e


def _usage_from_metadata(
    data: dict[str, Any], provider_key: str,
) -> "dict[str, Any] | None":
    """The one 5-key usage builder from ``usageMetadata``.

    Both parse paths (non-streaming ``_parse_response`` and the SSE
    handler) read the same wire fields: prompt/candidates+thoughts
    totals, explicit context-cache hits; honest ``None`` when absent
    and for the fields Gemini never reports. Returns None when the
    response carries no ``usageMetadata`` key at all.
    """
    if "usageMetadata" not in data:
        return None
    # ``or {}`` guards a present-but-null usageMetadata; without it a
    # null value raises AttributeError on ``um.get``. A truthy
    # non-dict (string, list) refuses typed below; a falsy non-dict
    # rides the ``or {}`` as an honest all-None absence.
    um = data["usageMetadata"] or {}
    if not isinstance(um, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"usageMetadata is {type(um).__name__}, not an object "
            "(malformed payload)",
        )
    prompt = um.get(_UM_PROMPT_TOKENS)
    cached = um.get(_UM_CACHED_TOKENS)
    thoughts = um.get(_UM_THOUGHT_TOKENS)
    usage = empty_usage()
    usage["input_tokens"] = _typed_token_count(
        provider_key, prompt, _UM_PROMPT_TOKENS)
    usage["output_tokens"] = _gemini_output_total(um, provider_key)
    # Gemini reports explicit context-cache hits in usage metadata
    # (cachedContentTokenCount -- the same close-the-loop on caching
    # strategy as the other providers). Honest None when the API
    # omits it.
    usage["cached_input_tokens"] = _typed_token_count(
        provider_key, cached, _UM_CACHED_TOKENS)
    usage["cache_creation_input_tokens"] = None
    usage["reasoning_tokens"] = _typed_token_count(
        provider_key, thoughts, _UM_THOUGHT_TOKENS)
    return usage


def _wire_text(part: dict[str, Any], key: str, provider_key: str) -> str:
    """A part's text value, typed: a non-string rides the malformed
    envelope error (the parser's own law), never a bare TypeError
    from ''.join or consumer accumulation."""
    val = part[key]
    if not isinstance(val, str):
        raise LLMKitProviderError(
            provider_key, None,
            f"part text {key!r} is {type(val).__name__}, not a string "
            "(malformed envelope)",
        )
    return val


def _media_from_parts(
    parts: list[Any], provider_key: str,
) -> "list[MediaBlock]":
    """Lift generated-media parts (Gemini ``inlineData``) out of a
    response's part list.

    The text/tool walk rides the elif chain's media-typed
    indifference; this pass composes beside it and carries the wire
    law for the media faces: a mimeType that is not a non-empty
    string, a data field that is not a base64 string, or an
    undecodable payload refuses typed (malformed payload), never a
    bare binascii/TypeError from the decode.
    """
    media: list[MediaBlock] = []
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            continue  # the caller's walk refuses non-dict parts first
        inline = part.get("inlineData")
        if not isinstance(inline, dict):
            continue
        mt = inline.get("mimeType")
        b64 = inline.get("data")
        if not isinstance(mt, str) or not mt:
            raise LLMKitProviderError(
                provider_key, None,
                f"inlineData part {i} mimeType is {mt!r}, not a "
                "non-empty string (malformed payload)",
            )
        if not isinstance(b64, str):
            raise LLMKitProviderError(
                provider_key, None,
                f"inlineData part {i} data is {type(b64).__name__}, "
                "not a base64 string (malformed payload)",
            )
        try:
            payload = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise LLMKitProviderError(
                provider_key, None,
                f"inlineData part {i} is not valid base64: {e}",
            ) from e
        media.append(MediaBlock(media_type=mt, data=payload))
    return media


def _parse_response(
    provider_key: str,
    model: str,
    data: dict[str, Any],
) -> ChatResponse:
    """Parse Gemini GenerateContentResponse into ChatResponse."""
    # Defense-in-depth below the transport's object gate (parse_json
    # already refuses a non-object body typed): a mocked/double
    # transport or a hand-built body that is an array or scalar
    # refuses here before the dict readers, never a bare AttributeError.
    if not isinstance(data, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"200 response body is a {type(data).__name__}, "
            "not an object (malformed envelope)",
        )
    # Check for prompt-level safety block.
    block_reason = _prompt_block_reason(data, provider_key)
    if block_reason:
        raise LLMKitProviderError(
            provider_key,
            None,
            f"prompt blocked: {block_reason}",
        )

    candidates = data.get("candidates") or []
    # A 200 with no candidates and no prompt-level block reason
    # is a malformed envelope -- proxy truncation or protocol
    # drift, not a legitimate empty completion.
    # (A block reason already raised above; reaching here empty means
    # the envelope itself is broken.)
    if not candidates:
        raise LLMKitProviderError(
            provider_key, None,
            "200 response carries no candidates and no blockReason "
            "(malformed envelope; truncation or proxy error?)",
        )
    if not isinstance(candidates, list):
        # A truthy non-list candidates field (a dict or a scalar)
        # crashes the candidates[0] read as a bare TypeError:
        # malformed envelope, refuse typed.
        raise LLMKitProviderError(
            provider_key, None,
            f"200 response candidates is a {type(candidates).__name__}, "
            "not a list (malformed envelope)",
        )
    text_parts: list[str] = []
    thought_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    finish_reason: str | None = None

    if candidates:
        candidate = candidates[0]
        if not isinstance(candidate, dict):
            # A non-dict candidate element crashes the .get reads
            # below as a bare AttributeError: malformed wire payload,
            # refuse typed (the element face beside the container
            # gate).
            raise LLMKitProviderError(
                provider_key, None,
                f"candidates[0] is a {type(candidate).__name__}, "
                "not an object (malformed envelope)",
            )
        # Check for safety/recitation/blocklist/prohibited finish reasons.
        # A verdict beside prose carries the model's own words in the
        # refusal (a safety verdict is an answer, not an anomaly):
        # best-effort (the parts container is guarded, thought parts
        # are skipped, whitespace is normalized, accumulation stops at
        # the cap) -- the bare verdict face stays byte-stable when no
        # prose rides.
        raw_finish = candidate.get("finishReason")
        if raw_finish in _blocked_finish_reasons():
            content_blk = candidate.get("content")
            pieces: list[str] = []
            total = 0
            if isinstance(content_blk, dict):
                blocked_parts = content_blk.get("parts")
                if isinstance(blocked_parts, list):
                    for part in blocked_parts:
                        if (isinstance(part, dict)
                                and not part.get("thought")
                                and isinstance(part.get("text"), str)
                                and part["text"]):
                            piece = " ".join(part["text"].split())
                            pieces.append(piece)
                            total += len(piece)
                            if total >= 300:
                                break
            words = " ".join(pieces).strip()
            if len(words) > 300:
                words = words[:300] + "..."
            raise LLMKitProviderError(
                provider_key,
                None,
                (
                    f"response blocked: finishReason={raw_finish}: {words}"
                    if words
                    else f"response blocked: finishReason={raw_finish}"
                ),
            )
        content = candidate.get("content") or {}
        if not isinstance(content, dict):
            # A truthy non-dict content container would crash
            # .get("parts") below as a bare AttributeError: malformed
            # payload, refuse typed (the container face beside the
            # element gate).
            raise LLMKitProviderError(
                provider_key, None,
                f"response content is a {type(content).__name__}, "
                "not an object (malformed payload)",
            )
        parts = content.get("parts") or []
        if not isinstance(parts, list):
            # A truthy non-list parts container (an int, a dict) would
            # crash the walk as a bare TypeError: malformed payload,
            # refuse typed (the container face beside the element
            # gate).
            raise LLMKitProviderError(
                provider_key, None,
                f"response content parts is a {type(parts).__name__}, "
                "not a list (malformed payload)",
            )
        for part in parts:
            if not isinstance(part, dict):
                # A non-dict part (a string or null in the parts list)
                # crashes the part.get read as a bare AttributeError:
                # malformed wire payload, refuse typed.
                raise LLMKitProviderError(
                    provider_key, None,
                    f"response parts element is a {type(part).__name__}, "
                    "not an object (malformed envelope)",
                )
            if part.get("thought") is True and "text" in part:
                thought_parts.append(_wire_text(part, "text", provider_key))
            elif "text" in part:
                text_parts.append(_wire_text(part, "text", provider_key))
            elif "functionCall" in part:
                tool_calls.append(_part_to_tool_call(part, provider_key))
        # Generated media rides beside the text walk (media-typed
        # parts never enter the text/tool arms; this pass lifts them).
        media = _media_from_parts(parts, provider_key)
        finish_reason = normalize_finish_reason(
            "gemini", candidate.get("finishReason"), bool(tool_calls))

    usage = _usage_from_metadata(data, provider_key)

    return ChatResponse(
        text="".join(text_parts),
        raw=data,
        model=data.get("modelVersion", model),
        provider=provider_key,
        usage=usage,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        reasoning="".join(thought_parts) or None,
        media=media,
    )


def _parse_embed_response(
    provider_key: str,
    model: str,
    data: dict[str, Any],
) -> list[list[float]]:
    """Parse Gemini batchEmbedContents response."""
    # Malformed-envelope gate, defense-in-depth below the transport's
    # own object gate: a body that is not an object (array/scalar)
    # refuses typed before the dict readers, never a bare AttributeError.
    if not isinstance(data, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"embed response body is a {type(data).__name__}, "
            "not an object (malformed envelope)",
        )
    embeddings = data.get("embeddings")
    if embeddings is None:
        # An [] default here would hand back an empty result for a
        # wire row that never named a list (the malformed-envelope
        # law): an absent list is a shape the provider never
        # sanctioned.
        raise LLMKitProviderError(
            provider_key,
            None,
            "embed response carries no 'embeddings' list",
        )
    if not isinstance(embeddings, list):
        raise LLMKitProviderError(
            provider_key,
            None,
            f"'embeddings' is {type(embeddings).__name__}, not a list",
        )
    result: list[list[float]] = []
    for i, emb in enumerate(embeddings):
        # A null entry in the embeddings array (``[null]``) rides
        # the malformed-envelope law: a wire shape the provider
        # never sanctioned refuses typed before any attribute read,
        # never a bare AttributeError.
        if not isinstance(emb, dict):
            # Both shape guards here ride the malformed-envelope law:
            # a broken values row is a wire shape the provider never
            # sanctioned, not a provider outage.
            raise LLMKitProviderError(
                provider_key,
                None,
                f"embedding item {i} is not an object (got {type(emb).__name__})",
            )
        vals = emb.get("values")
        if not isinstance(vals, list):
            raise LLMKitProviderError(
                provider_key,
                None,
                f"embedding item {i} has no valid 'values' list "
                f"(got {type(vals).__name__})",
            )
        try:
            result.append([float(x) for x in vals])
        except (TypeError, ValueError) as e:
            raise LLMKitProviderError(
                provider_key,
                None,
                f"embedding vector contained a non-numeric value: {e}",
            ) from e
    return result


# ---------------------------------------------------------------------------
# SSE event handling
# ---------------------------------------------------------------------------

@dataclass
class SSEEventResult:
    """Result of processing one Gemini SSE event."""
    chunk: StreamChunk | None = None
    is_message_stop: bool = False


def _handle_gemini_sse_event(
    data: dict[str, Any],
    provider_key: str = "gemini",
    include_reasoning: bool | None = None,
) -> SSEEventResult:
    """Process one Gemini streaming chunk.

    A prompt-level safety block (``promptFeedback.blockReason``)
    raises the same typed error the non-streaming parser raises --
    the stream must surface it, never an empty stream wearing a
    truncated marker.
    """
    if not isinstance(data, dict):
        # A truthy non-dict streaming chunk would crash the reads
        # below: malformed envelope, refuse typed (the module's own
        # class for malformed wire payloads).
        raise LLMKitProviderError(
            provider_key, None,
            f"streaming chunk is {type(data).__name__}, not an "
            "object (malformed envelope)",
        )
    block_reason = _prompt_block_reason(data, provider_key)
    if block_reason:
        raise LLMKitProviderError(
            provider_key,
            None,
            f"prompt blocked: {block_reason}",
        )
    candidates = data.get("candidates") or []
    if not candidates:
        return SSEEventResult()
    if not isinstance(candidates, list):
        # A truthy non-list candidates field crashes the candidates[0]
        # read as a bare TypeError: malformed chunk, refuse typed (the
        # streaming face of the non-streaming parser's law).
        raise LLMKitProviderError(
            provider_key, None,
            f"streaming chunk candidates is a "
            f"{type(candidates).__name__}, not a list (malformed envelope)",
        )

    candidate = candidates[0]
    if not isinstance(candidate, dict):
        # A non-dict candidate element crashes the .get reads below
        # as a bare AttributeError: malformed chunk, refuse typed
        # (the element face beside the list gate).
        raise LLMKitProviderError(
            provider_key, None,
            f"streaming chunk candidates[0] is a "
            f"{type(candidate).__name__}, not an object (malformed envelope)",
        )
    content = candidate.get("content") or {}
    if not isinstance(content, dict):
        # A truthy non-dict content container would crash
        # .get("parts") below as a bare AttributeError: malformed
        # chunk, refuse typed (the container face beside the
        # element gate).
        raise LLMKitProviderError(
            provider_key, None,
            f"streaming chunk candidates[0].content is a "
            f"{type(content).__name__}, not an object (malformed envelope)",
        )
    parts = content.get("parts") or []

    text = ""
    thought = ""
    tool_calls: list[ToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            # A non-dict part crashes the part.get read as a bare
            # AttributeError: malformed wire payload, refuse typed.
            raise LLMKitProviderError(
                provider_key, None,
                f"streaming chunk parts element is a "
                f"{type(part).__name__}, not an object (malformed envelope)",
            )
        if part.get("thought") is True and "text" in part:
            # A thought part NEVER enters the answer text; it rides
            # chunk.reasoning whenever include_reasoning is not
            # False -- None preserves; explicit False strips.
            if include_reasoning is not False:
                thought += _wire_text(part, "text", provider_key)
        elif "text" in part:
            text += _wire_text(part, "text", provider_key)
        elif "functionCall" in part:
            tool_calls.append(_part_to_tool_call(part, provider_key))

    finish_reason = candidate.get("finishReason")
    # The streaming path must raise on the same block finish reasons
    # the non-streaming _parse_response rejects (the per-parse
    # derivation); yielding a terminal chunk for one would read as a
    # clean exit for a blocked response.
    if finish_reason in _blocked_finish_reasons():
        raise LLMKitProviderError(
            provider_key,
            None,
            f"response blocked: finishReason={finish_reason}",
        )
    # Use ``um.get(key)`` semantics (None when absent, never a
    # default ``0``) -- the shared builder keeps both paths agreeing
    # so ``compute_cost``'s ``if not usage`` guard behaves
    # consistently.
    usage = _usage_from_metadata(data, provider_key)

    is_stop = finish_reason is not None
    chunk = None
    if text or thought or tool_calls or is_stop:
        chunk = StreamChunk(
            text=text,
            reasoning=thought or None,
            raw=data,
            finish_reason=(normalize_finish_reason(
                "gemini", finish_reason, bool(tool_calls)) if is_stop else None),
            usage=usage if is_stop else None,
            tool_calls=tool_calls,
        )

    return SSEEventResult(
        chunk=chunk,
        is_message_stop=is_stop,
    )
