"""The response-parse face of the OpenAI adapter.

One home beside the request face (``convert.py``, which re-exports
these names byte-stably): the usage wire vocabulary with the shared
usage-slot gate (one home for the non-streaming response converter
and the streaming extractor), the chat-completions response to
``ChatResponse`` translation, and the embeddings response parser
for the template callback.
"""

from __future__ import annotations

import json
from typing import Any

from llmkit.errors import (
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
)
from llmkit.finish_reason import known_provider, normalize_finish_reason
from llmkit.types import ChatResponse, ToolCall, empty_usage


# OpenAI usage wire field names (shared with sse.py's stream extractor).
_WIRE_USAGE_PROMPT_TOKENS = "prompt_tokens"
_WIRE_USAGE_COMPLETION_TOKENS = "completion_tokens"
_WIRE_USAGE_COMPLETION_TOKENS_DETAILS = "completion_tokens_details"
_WIRE_USAGE_PROMPT_TOKENS_DETAILS = "prompt_tokens_details"
_WIRE_USAGE_CACHED_TOKENS = "cached_tokens"
_WIRE_USAGE_REASONING_TOKENS = "reasoning_tokens"


# The usage-slot gate: one home for the non-streaming response
# converter and the streaming extractor (providers/openai/sse).
def _require_usage_shape(u: dict[str, Any], provider_key: str) -> None:
    """Refuse a usage dict whose token counts are not integers (bool
    excluded): a proxy reporting a string/float count surfaces as
    LLMKitMalformedResponseError (a provider data-shape error) at the
    boundary instead of riding into TokenUsage, where the same values
    would refuse as a caller-input error -- the taxonomy split names
    provider data the malformed face. Absent and ``None`` keys ride
    (honest-None faces).
    """
    for key in (_WIRE_USAGE_PROMPT_TOKENS, _WIRE_USAGE_COMPLETION_TOKENS):
        value = u.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                f"usage slot: {key} is {type(value).__name__}, "
                "not an integer token count",
            )
    for details_key in (
        _WIRE_USAGE_COMPLETION_TOKENS_DETAILS,
        _WIRE_USAGE_PROMPT_TOKENS_DETAILS,
    ):
        details = u.get(details_key)
        if not isinstance(details, dict):
            continue
        for key, value in details.items():
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"usage slot: {details_key}.{key} is "
                    f"{type(value).__name__}, not an integer token count",
                )


def _openai_response_to_chat(
    provider_key: str, model: str, data: dict[str, Any]
) -> ChatResponse:
    """Convert OpenAI's chat-completions JSON to a ``ChatResponse``.

    Extracts ``tool_calls`` from the assistant message.
    OpenAI's wire shape: ``message.tool_calls`` is a list of
    ``{"id", "type": "function", "function": {"name", "arguments"}}``
    where ``arguments`` is a JSON string. We parse it to a dict.
    """
    choices = data.get("choices") or []
    # A 200 with NO choices is a malformed envelope -- proxy
    # truncation or protocol drift, not a legitimate empty
    # completion. Return successful-empty masks the failure
    # (callers act on missing data as if the model returned
    # nothing); MalformedResponseError is the typed,
    # retryable-transient shape (retry.py already classifies
    # it as such).
    if not choices:
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "200 response carries no choices (malformed envelope; "
            "truncation or proxy error?)",
        )
    text = ""
    finish_reason = None
    tool_calls: list[ToolCall] = []
    logprobs = None
    # A non-list choices container (a dict, a string, an int) would
    # crash the choices[0] read below as a bare KeyError/IndexError:
    # malformed envelope, refuse typed (the streaming twin carries
    # the same isinstance(list) face).
    if not isinstance(choices, list):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"200 response carries a non-list choices "
            f"({type(choices).__name__}; malformed envelope)",
        )
    first = choices[0]
    if not isinstance(first, dict):
        # A non-dict choice entry is a malformed envelope: a str or
        # int would crash the .get() reads below.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "200 response carries a non-object choices entry "
            f"({type(first).__name__}; malformed envelope)",
        )
    message = first.get("message") or {}
    if not isinstance(message, dict):
        # A truthy non-object message (a string, a list) would crash
        # the .get reads below: malformed envelope, refuse typed, one
        # law with the choices/tool_calls faces.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"200 response carries a non-object message "
            f"({type(message).__name__}; malformed envelope)",
        )
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        # A truthy non-string content (a number, an object) is a
        # malformed envelope: the response surface expects text.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"200 response content is {type(content).__name__}, "
            "not a string (malformed envelope)",
        )
    text = content or ""
    finish_reason = normalize_finish_reason(
        provider_key if known_provider(provider_key) else "openai",
        first.get("finish_reason"))
    # Extract logprobs if present on the first choice.
    if "logprobs" in first and first["logprobs"]:
        logprobs = first["logprobs"]
    tcs = message.get("tool_calls") or []
    # A non-list tool_calls field is a malformed envelope: a dict
    # would iterate its keys, a scalar would crash iteration --
    # refuse typed, one law with the no-choices raise above.
    if tcs and not isinstance(tcs, list):
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"200 response carries wrong type for tool_calls: "
            f"{type(tcs).__name__} (malformed envelope)",
        )
    for tc in tcs:
        # A bare non-object entry (a dict-shaped tool_calls list can
        # still carry scalars) would crash the .get below: the last
        # unguarded envelope face, one law with the tool_calls and
        # function guards.
        if not isinstance(tc, dict):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                f"tool_call entry is {type(tc).__name__}, not an object "
                "(malformed envelope)",
            )
        func = tc.get("function") or {}
        # A truthy non-dict function would crash the reads below --
        # malformed envelope, refuse typed beside the arguments law.
        if not isinstance(func, dict):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "tool_call carries a non-object function field "
                f"({type(func).__name__}; malformed envelope)",
            )
        args_str = func.get("arguments", "{}")
        # None and "" stay the legitimate empty-arguments faces; any
        # other present value must be a JSON string. Malformed or
        # non-object arguments refuse LOUD -- one law with the
        # streaming twin; provider garbage is never dressed up as a
        # valid call.
        if args_str is None or args_str == "":
            args = {}
        elif isinstance(args_str, str):
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError as e:
                raise LLMKitProviderError(
                    provider_key,
                    None,
                    f"Failed to parse tool_call arguments: {e}; "
                    f"raw: {args_str!r}",
                ) from e
        else:
            raise LLMKitProviderError(
                provider_key,
                None,
                "tool_call arguments must be a JSON string, got "
                f"{type(args_str).__name__}; raw: {args_str!r}",
            )
        if not isinstance(args, dict):
            raise LLMKitProviderError(
                provider_key,
                None,
                "tool_call arguments must be a JSON object, got "
                f"{type(args).__name__}; raw: {args_str!r}",
            )
        # The malformed-envelope law's id/name face (the anthropic
        # wire's same law, mirrored): a missing/null id or name
        # cannot answer or dispatch, and the ToolCall gate reads the
        # same contract -- this refusal is the provider face of that
        # law, with the raw item named.
        _call_id = tc.get("id")
        _call_name = func.get("name")
        if _call_id is None or _call_name is None:
            raise LLMKitMalformedResponseError(
                provider_key, None,
                "tool_call lacks id or name (malformed envelope); "
                f"raw: {tc!r}",
            )
        try:
            tool_calls.append(ToolCall(
                id=_call_id,
                name=_call_name,
                arguments=args,
            ))
        except LLMKitError as e:
            # A residual gate refusal (a non-string or empty id/name
            # shape past the null gate) is the malformed-envelope
            # law's construction face.
            raise LLMKitMalformedResponseError(
                provider_key, None,
                f"tool_call rejected at construction: {e}",
            ) from e
    usage = None
    if "usage" in data:
        raw_usage = data["usage"]
        # A wire bug (a string or int in the usage slot) must not
        # crash the reads below: a non-dict shape rides the null
        # slot's all-None face.
        u = raw_usage if isinstance(raw_usage, dict) else {}
        _require_usage_shape(u, provider_key)
        # Canonical shape via the shared helper -- one home for the
        # 6-key set instead of independent copies per extractor.
        usage = empty_usage()
        usage["input_tokens"] = u.get(_WIRE_USAGE_PROMPT_TOKENS)
        usage["output_tokens"] = u.get(_WIRE_USAGE_COMPLETION_TOKENS)
        # Extended usage: prompt_tokens_details and completion_tokens_details.
        # The latter may contain reasoning_tokens for o-series models.
        if _WIRE_USAGE_COMPLETION_TOKENS_DETAILS in u:
            # A truthy non-dict details slot reads as absent (the
            # null-slot law the usage container itself rides): a
            # string here would otherwise crash the .get read below.
            details = u[_WIRE_USAGE_COMPLETION_TOKENS_DETAILS]
            if isinstance(details, dict):
                usage["reasoning_tokens"] = details.get(_WIRE_USAGE_REASONING_TOKENS)
        if _WIRE_USAGE_PROMPT_TOKENS_DETAILS in u:
            details = u[_WIRE_USAGE_PROMPT_TOKENS_DETAILS]
            if isinstance(details, dict):
                # OpenAI's automatic prompt caching reports cached_tokens
                # here (in production for years; the old "leave as None
                # for now" comment predated it landing -- stale, deleted).
                # Field exists for cross-provider parity; honest None when
                # the API omits it (prompts under the cache threshold).
                usage["cached_input_tokens"] = details.get(_WIRE_USAGE_CACHED_TOKENS)
    # Include logprobs in the raw response for callers that need them.
    raw = data
    if logprobs is not None and isinstance(raw, dict):
        raw = {**raw, "_logprobs": logprobs}
    return ChatResponse(
        text=text,
        raw=raw,
        model=model,
        provider=provider_key,
        usage=usage,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
    )


def _parse_embed_response_wrapper(
    provider_key: str, model: str, data: dict[str, Any]
) -> list[list[float]]:
    """Parse an OpenAI embeddings response for the template callback.

    Sorts by index, validates types, and converts to list[float].
    The count invariant rides the orchestrator's return-site check
    (orchestration.aop_embed): every provider's embed result must
    match the requested texts one-for-one.
    """
    items = data.get("data") or []
    # The index is the alignment contract: a duplicate,
    # missing, or shifted index silently misaligns vectors.
    indices = []
    for pos, item in enumerate(items):
        idx = item.get("index") if isinstance(item, dict) else None
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise LLMKitProviderError(
                provider_key,
                None,
                f"embedding response item {pos} has no valid 'index' "
                f"(got {idx!r}); the index is the alignment contract",
            )
        indices.append(idx)
    if sorted(indices) != list(range(len(items))):
        raise LLMKitProviderError(
            provider_key,
            None,
            f"embedding response indices are not exactly "
            f"0..{len(items) - 1} (got {sorted(indices)}); a "
            f"duplicate/missing/shifted index would silently "
            f"misalign vectors",
        )
    items_sorted = sorted(items, key=lambda x: x["index"])
    vectors = [item.get("embedding") for item in items_sorted]
    for i, v in enumerate(vectors):
        if not isinstance(v, list):
            raise LLMKitProviderError(
                provider_key,
                None,
                f"embedding item {i} has no valid 'embedding' list "
                f"(got {type(v).__name__})",
            )
    try:
        return [[float(x) for x in v] for v in vectors]
    except (TypeError, ValueError) as e:
        raise LLMKitProviderError(
            provider_key,
            None,
            f"embedding vector contained a non-numeric value: {e}",
        ) from e


