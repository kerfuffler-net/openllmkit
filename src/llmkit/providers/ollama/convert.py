"""Ollama payload/response conversion helpers.

Pure-Python functions extracted from ``OllamaProvider`` (v0.8
Phase 2.3): format_schema mapping, content-block conversion, the
tool-name index/lookup (Ollama needs the tool name recovered from
history because tool results carry only ids), message-list
conversion, and response parsing. No network I/O.
"""

from __future__ import annotations
from llmkit.finish_reason import normalize_finish_reason

import base64
from typing import Any

from llmkit.errors import LLMKitProviderError, LLMKitRequestError
from llmkit.messages import (
    ImageBlock,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.types import ChatResponse, ResponseSchema, canonicalize_format_schema
from llmkit.providers.ollama.tool_calls import _extract_tool_calls


def _format_schema_to_ollama(
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> dict[str, Any] | str | None:
    """Translate a canonical ``format_schema`` into Ollama's ``format``
    value.

    Ollama's ``format`` field has two real wire semantics (the
    structured-outputs docs): a JSON Schema dict -- grammar-enforced
    structured output, the engine compiles the schema to a grammar
    and rejects non-conforming output -- or the string ``"json"`` --
    loose free-form JSON mode. There is no separate strict flag.

    The canonical strict flag maps onto those two semantics
    (spec 105, D3):

    - ``None`` -> ``None`` (caller gates on this).
    - ``ResponseSchema(strict=True)`` -> the unwrapped ``.schema``
      dict (grammar-enforced; the schema IS the strict mechanism).
    - ``ResponseSchema(strict=False)`` -> ``"json"`` (free-form JSON
      mode; the ``strict=False`` contract is "falls back to a
      free-form JSON mode where supported").
    - plain dict -> the raw schema body (a dict is always non-strict
      per the wire contract, so it maps to ``"json"`` like
      ``strict=False``).

    Note: a dict body is NOT sent to Ollama in the non-strict case --
    the schema is the request for enforcement, and Ollama's two modes
    are "enforce this schema" vs "loose JSON". Callers who want the
    schema on the wire use ``strict=True`` or pass the schema dict
    via ``options={"format": <schema>}`` (explicit override).
    """
    strict, _name, schema_body = canonicalize_format_schema(format_schema)
    if schema_body is None:
        return None
    if strict:
        return schema_body
    return "json"


def _messages_to_ollama(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert canonical ``Message`` list to Ollama's wire shape.

    Ollama's tool protocol is OpenAI-compatible (function-calling
    with ``{"type": "function", "function": {...}}``). Tool-result
    messages and assistant tool-call messages follow the same
    shape as OpenAI; tool-bearing messages are shaped HERE (no
    delegation to the OpenAI converter), while plain text/image
    messages are re-shaped into Ollama's flatter
    ``content``/``images`` form.
    """
    # The message-block imports stay at module level (no import
    # cycle: llmkit.messages imports nothing from this module).

    # The walk-state map: a ToolResultBlock reads the nearest
    # preceding call of its id -- assistant messages register below,
    # in message order, before any later result consults.
    _tool_name_index: dict[str, str] = {}

    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == Role.TOOL:
            # One Ollama tool message per ToolResultBlock. Same
            # shape as OpenAI's. The content-shape re-validation
            # (list-of-ToolResultBlock) rides at the API boundary
            # (validate_messages() enforces it for every provider),
            # and no test exercises the converter directly with
            # malformed tool messages.
            for b in m.content:
                # Boundary validation (validate_messages ->
                # _validate_content) already enforces this shape for
                # every provider, so this is not a second production
                # check -- it is the type-NARROWING guard. mypy does
                # not see the boundary invariant, and without the
                # isinstance the block's .tool_call_id/.content
                # accesses fail against the full ContentBlock union
                # (9 union-attr errors).
                if not isinstance(b, ToolResultBlock):
                    # Per-call input validation.
                    raise LLMKitRequestError(
                        f"Role.TOOL message contains a "
                        f"{type(b).__name__}; expected ToolResultBlock."
                    )
                # Ollama's canonical tool-result message shape uses
                # ``tool_name`` (NOT ``tool_call_id``). The tool
                # call id from the response is not always available;
                # the name is the natural key the model uses to
                # match, looked up from the preceding assistant
                # message's ToolUseBlock. Send both fields -- the
                # model is forgiving about which it uses. An
                # unmatched tool_call_id cannot name its tool: the
                # boundary validator guarantees every result id has
                # a preceding open call, so this face only fires for
                # a direct converter-level caller with a broken
                # graph -- the same typed refusal Gemini raises.
                name = _tool_name_index.get(b.tool_call_id)
                if name is None:
                    raise LLMKitRequestError(
                        f"Ollama: ToolResultBlock has tool_call_id="
                        f"{b.tool_call_id!r} that does not match any "
                        f"preceding ToolUseBlock; add the matching "
                        f"ToolUseBlock (assistant message) before "
                        f"the result."
                    )
                out.append({
                    "role": "tool",
                    "tool_name": name,
                    "tool_call_id": b.tool_call_id,
                    "content": b.content,
                })
            continue
        if isinstance(m.content, str):
            entry: dict[str, Any] = {"role": m.role.value, "content": m.content}
            out.append(entry)
            continue
        # List content: extract text/images vs. tool calls.
        text_parts: list[str] = []
        images: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for b in m.content:
            if isinstance(b, TextBlock):
                text_parts.append(b.text)
            elif isinstance(b, ImageBlock):
                images.append(base64.b64encode(b.data).decode("ascii"))
            elif isinstance(b, ToolUseBlock):
                # Ollama's wire format for tool calls: arguments is a
                # dict (NOT a JSON string like OpenAI). The id is
                # provider-generated as 'functions.<name>:<index>'.
                # Our canonical ToolUseBlock.id may be an OpenAI-style
                # 'call_xxx' or whatever the caller supplied; we pass
                # it through as-is. Some Ollama models expect the
                # OpenAI-style 'type': 'function' wrapper; the
                # tool-calling docs at
                # https://github.com/ollama/ollama/blob/main/docs/capabilities/tool-calling.mdx
                # include it, so we keep it.
                _tool_name_index[b.id] = b.name
                tool_calls.append({
                    "id": b.id,
                    "type": "function",
                    "function": {
                        "name": b.name,
                        "arguments": b.input,  # dict, not JSON string
                    },
                })
            else:
                # validate_messages owns the block universe; this arm
                # keeps a validator regression from shipping a silent
                # empty-text entry with the block dropped.
                raise LLMKitRequestError(
                    f"unexpected content block {type(b).__name__} in "
                    f"{m.role.value} message (validate_messages gap)"
                )
        entry = {
            "role": m.role.value,
            "content": "\n".join(text_parts) if text_parts else "",
        }
        if images:
            entry["images"] = images
        if tool_calls:
            entry["tool_calls"] = tool_calls
        out.append(entry)
    return out


def _ollama_usage(data: dict[str, Any]) -> "dict[str, Any] | None":
    """The ONE canonical usage-dict builder, shared by the streaming
    final snapshot and the non-streaming response. Cloud models
    report prompt_eval_cached_count top-level;
    local models omit it -> honest None. Returns None when the response
    carries neither token count."""
    if "prompt_eval_count" not in data and "eval_count" not in data:
        return None
    return {
        "input_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),
        "cached_input_tokens": data.get("prompt_eval_cached_count"),
        "cache_creation_input_tokens": None,
        "reasoning_tokens": None,
    }


def _ollama_response_to_chat(
    provider_key: str, model: str, data: dict[str, Any]
) -> ChatResponse:
    """Convert Ollama's chat JSON to a ``ChatResponse``."""

    # A 200 with no ``message`` key is a malformed envelope
    # (proxy truncation / protocol drift), not a legitimate
    # empty completion -- fail typed, as a provider fault.
    message = data.get("message")
    if message is None:
        raise LLMKitProviderError(
            provider_key, None,
            "200 response carries no message key (malformed envelope; "
            "truncation or proxy error?)",
        )
    if not isinstance(message, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"carries wrong type for message: {type(message).__name__} "
            "(malformed envelope; truncation or proxy error?)",
        )

    text = message.get("content")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        # A truthy non-string 'content' rides ChatResponse.text untyped
        # and breaks every text consumer: the malformed envelope
        # refuses typed, one law with the stream-line face.
        raise LLMKitProviderError(
            provider_key, None,
            f"message content is {type(text).__name__}, not a "
            "string (malformed envelope)",
        )
    # Spec 110 (normalized reasoning): the thinking text rides
    # ChatResponse.reasoning -- separate from content, honest
    # None when the model didn't think. The field is
    # string-or-absent: a non-string shape refuses typed, one law
    # with the content check above; an empty string rides None.
    raw_thinking = message.get("thinking")
    if raw_thinking is not None and not isinstance(raw_thinking, str):
        raise LLMKitProviderError(
            provider_key, None,
            f"message thinking is {type(raw_thinking).__name__}, not a "
            "string (malformed envelope)",
        )
    thinking = raw_thinking or None
    # The one tool-call extraction (the wire-side law; the leaf
    # tool_calls.py module, imported at module level by both faces);
    # the malformed-shape degradation to an empty list lives in the
    # helper.
    tool_calls = _extract_tool_calls(message)
    usage = _ollama_usage(data)
    return ChatResponse(
        text=text,
        raw=data,
        model=model,
        provider=provider_key,
        usage=usage,
        finish_reason=normalize_finish_reason(
            "ollama", data.get("done_reason"), bool(tool_calls)),
        reasoning=thinking,
        tool_calls=tool_calls,
    )
