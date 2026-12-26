"""The response-parse face of the Anthropic adapter.

One home beside the request face (``convert.py``, which re-exports
these names byte-stably): the bounded error-body scan, the
sampling-rejection detector, the usage extraction family (the
``_canonical_usage`` shape home), and ``_anthropic_response_to_chat``
-- the wire response to ``ChatResponse`` translation.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from llmkit.errors import (
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
)
from llmkit.finish_reason import normalize_finish_reason
from llmkit.types import ChatResponse, ToolCall, empty_usage

if TYPE_CHECKING:
    import httpx


# Sampling parameter names the 4.7+/5.x line rejects; the provider's
# pre-flight and the 400-rejection matcher below both read this set.
_SAMPLING_PARAM_NAMES: tuple[str, ...] = ("temperature", "top_p", "top_k")

# The 400-rejection scan reads only this prefix of the body: a
# huge 400 is never materialized for a substring match, and
# wording past the bound degrades to the generic error face.
_ERROR_SCAN_BYTES: int = 65536

# Loose phrases a sampling-deprecation 400 carries next to the param
# name; deliberately loose so an API rewording still matches.
_SAMPLING_REJECTION_PHRASES: tuple[str, ...] = (
    "deprecated",
    "deprecation",
    "no longer supported",
    "not supported",
    "unrecognized request parameter",
    "unrecognized request argument",
    "unknown parameter",
    "invalid parameter",
)


def _is_sampling_rejection(resp: httpx.Response) -> bool:
    """Return True if a 400 response is rejecting a sampling parameter.

    Used by ``AnthropicProvider.complete`` to self-learn the cache:
    if the API tells us ``temperature`` (or ``top_p``, ``top_k``) is
    deprecated for a model, we cache that so future calls fail fast.

    Matching is deliberately loose: the parameter name plus a loose
    deprecation/rejection phrase, rather than three exact full phrases.
    If Anthropic rewords the 400 body ("has been deprecated", "is no
    longer supported", localized text, a JSON ``code`` field, etc.),
    the exact-phrase match would silently stop firing and the self-
    learning cache would stop updating -- the user would then hit the
    same 400 on every call with a generic LLMKitProviderError. The loose
    match degrades visibly instead: it still catches the param name
    next to any rejection wording, and ``_record_sampling_rejection``
    logs the model so the wording change is visible in diagnostics.

    The scan reads only the first _ERROR_SCAN_BYTES of the body:
    megabyte-sized 400s are not materialized for a substring scan;
    wording past the buffer degrades to the generic error face.
    """
    try:
        raw_head = resp.content[:_ERROR_SCAN_BYTES]
    except AttributeError:
        # A body without the .content face scans as empty: no match,
        # and the 400 branch falls to the generic error face.
        raw_head = b""
    text = raw_head.decode("utf-8", "replace").lower()
    # Parameter name (with or without backticks) plus a loose deprecation
    # or rejection phrase within the same body. We require the param name
    # to appear so we don't false-positive on an unrelated 400 that
    # merely mentions "deprecated".
    for param in _SAMPLING_PARAM_NAMES:
        for marker in (f"`{param}`", param):
            if marker in text:
                if any(phrase in text for phrase in _SAMPLING_REJECTION_PHRASES):
                    return True
    return False


def _thinking_tokens(u: dict[str, Any]) -> int | None:
    """The thinking subset of output_tokens: Anthropic reports it as
    usage.output_tokens_details.thinking_tokens; None when absent."""
    details = u.get("output_tokens_details") or {}
    val = details.get("thinking_tokens") if isinstance(details, dict) else None
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _fold_input_tokens(u: dict[str, Any]) -> int | None:
    """Anthropic's usage-normalization fold: the canonical seam treats
    ``input_tokens`` as the TOTAL package (OpenAI/Ollama semantics --
    ``prompt_tokens`` includes cached), but Anthropic's cached calls
    report it as the FRESH delta only, with the prefix riding
    ``cache_read_input_tokens`` / ``cache_creation_input_tokens``
    separately. Without the fold, every downstream consumer (meters,
    gauges, window fit-verifies) reads a cached call's package as the
    delta alone -- the denominator loses the prefix. Fold HERE, one
    home -- consumers keep their meaning by construction;
    ``cached_input_tokens`` stays labeled as the subset. No cache
    fields -> honest passthrough."""
    # A non-dict usage row (a bare string) crashes the key reads:
    # malformed usage payload, refuse typed -- both call sites (the
    # non-streaming extractor and the SSE twin) read this one helper.
    if not isinstance(u, dict):
        raise LLMKitMalformedResponseError(
            "anthropic", None,
            f"usage is {type(u).__name__}, not an object "
            "(malformed payload)")
    # The cache parts validate BEFORE the early return: with
    # input_tokens absent (a real wire shape on some cache-heavy
    # calls) the validation still runs, so junk token counts
    # refuse instead of riding through, and a cache-only row
    # still reads as an absent row rather than a partial
    # package. Both extractors ride this one helper.
    _parts = (
        ("input_tokens", u.get("input_tokens")),
        ("cache_read_input_tokens", u.get("cache_read_input_tokens")),
        ("cache_creation_input_tokens", u.get("cache_creation_input_tokens")),
    )
    total = 0
    _saw_input = False
    for _name, _v in _parts:
        if _v is None:
            continue
        if isinstance(_v, bool) or not isinstance(_v, int):
            # The wire's token-count garbage would ride the int() cast
            # as 2/1 or crash on a string: malformed usage payload,
            # refuse typed (the module-private anthropic face).
            raise LLMKitMalformedResponseError(
                "anthropic", None,
                f"usage {_name} is {_v!r}; expected an integer token count")
        if _name == "input_tokens":
            _saw_input = True
        total += _v
    if not _saw_input:
        return None
    return total


def _guard_output_tokens(value: Any, provider_key: str | None) -> int | None:
    """The count guard for the provider's output_tokens reads: None
    rides; a bool refuses typed (bool subclasses int -- True would
    read as 1); a plain-integer string parses; anything else refuses
    typed as a malformed envelope. The input side is guarded by
    :func:`_fold_input_tokens`; this is the output-side twin, one
    home for the family's three extraction sites. The key may be
    None on the single-arg direct face (the stream-extractor test
    pins); the malformed raises read the anthropic key.

    The parse-vs-refuse asymmetry between the twins is deliberate:
    test_guard_output_tokens_faces owns the string-parses face for
    this guard, while the fold refuses strings on the input side;
    the fold sees raw cache fields this guard never touches.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise LLMKitMalformedResponseError(
            provider_key or "anthropic", None,
            f"usage output_tokens is a bool, not an integer "
            f"(malformed envelope); raw: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as e:
            raise LLMKitMalformedResponseError(
                provider_key or "anthropic", None,
                f"usage output_tokens is not an integer "
                f"(malformed envelope); raw: {value!r}") from e
    raise LLMKitMalformedResponseError(
        provider_key or "anthropic", None,
        f"usage output_tokens is a {type(value).__name__}, not an "
        f"integer (malformed envelope); raw: {value!r}")


def _canonical_usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None,
    cache_creation_input_tokens: int | None,
    reasoning_tokens: int | None,
) -> dict[str, Any]:
    """The canonical usage dict -- ONE home for the family's 5-key shape.

    The Anthropic counterpart of the OpenAI family's ``empty_usage()``
    fill-in pattern: the fold/extraction calls
    (``_fold_input_tokens`` / ``_thinking_tokens`` / the raw ``.get``
    reads) stay at each extraction site; the dict SHAPE (key set,
    key names, which value lands in which key) lives here. Homed
    here beside the extraction faces (the parse face is the module
    sse.py already imports); homing it in sse.py would drag the
    parse family into the event machinery.
    """
    usage = empty_usage()
    usage["input_tokens"] = input_tokens
    usage["output_tokens"] = output_tokens
    usage["cached_input_tokens"] = cached_input_tokens
    usage["cache_creation_input_tokens"] = cache_creation_input_tokens
    usage["reasoning_tokens"] = reasoning_tokens
    return usage


def _anthropic_response_to_chat(
    provider_key: str, model: str, data: dict[str, Any]
) -> ChatResponse:
    """Convert Anthropic's ``/v1/messages`` JSON to ``ChatResponse``.

    Extracts ``tool_use`` content blocks into
    ``ChatResponse.tool_calls``. Tool calls carry their parsed
    ``input`` dict directly (Anthropic's wire shape).
    """
    # A malformed envelope (a string/list/None content value) would
    # crash the loop below as a bare AttributeError: a valid-JSON 200
    # with the wrong shape is a provider fault -- LLMKitProviderError,
    # the non-transient refusal.
    if not isinstance(data, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"200 response body is {type(data).__name__}, not an object "
            "(malformed envelope)")
    content_blocks = data.get("content") or []
    if not isinstance(content_blocks, list):
        raise LLMKitProviderError(
            provider_key, None,
            f"200 response content is a {type(content_blocks).__name__}, "
            "not a list (malformed envelope)")
    # Concatenate text blocks; collect tool_use blocks separately.
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for b in content_blocks:
        if not isinstance(b, dict):
            # A scalar entry would crash b.get(): malformed envelope,
            # refuse typed.
            raise LLMKitProviderError(
                provider_key, None,
                f"200 response content block is {type(b).__name__}, "
                "not an object (malformed envelope)")
        btype = b.get("type")
        if btype == "text":
            _part = b.get("text")
            # None rides "" (the null-text law); any other
            # non-string is a malformed payload refusing typed --
            # the join below would crash on it or lie.
            if _part is not None and not isinstance(_part, str):
                raise LLMKitProviderError(
                    provider_key, None,
                    f"text block value is {type(_part).__name__}, "
                    "not a string (malformed envelope)")
            text_parts.append(_part or "")
        elif btype == "thinking":
            _part = b.get("thinking")
            if _part is not None and not isinstance(_part, str):
                raise LLMKitProviderError(
                    provider_key, None,
                    f"thinking block value is {type(_part).__name__}, "
                    "not a string (malformed envelope)")
            thinking_parts.append(_part or "")
        elif btype == "tool_use":
            _tid = b.get("id", "")
            _tname = b.get("name", "")
            # An explicit wire null beats the .get default: a null
            # id/name is a malformed block (an unmatchable id
            # desyncs tool-result pairing), refuse typed; the
            # empty-string arm stays the absent-field face.
            if _tid is None or _tname is None:
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"tool_use block id={_tid!r} name={_tname!r} "
                    "(malformed envelope)")
            _input = b.get("input", {}) or {}
            if not isinstance(_input, dict):
                # ToolCall.arguments is a dict by contract: a truthy
                # wire input that is not an object is a malformed
                # block (the same malformed-envelope law the id/name
                # gate above reads). Absent input stays the {}
                # default; an explicit null rides the {} arm here,
                # the documented degrade face.
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"tool_use block input is {type(_input).__name__}, "
                    "not an object (malformed envelope)")
            try:
                tool_calls.append(ToolCall(
                    id=_tid,
                    name=_tname,
                    arguments=_input,
                ))
            except LLMKitError as e:
                # A residual gate refusal (a non-str id/name shape
                # past the null and arguments gates) is the
                # malformed-envelope law's construction face.
                raise LLMKitMalformedResponseError(
                    provider_key, None,
                    f"tool_use block rejected at construction: {e}",
                ) from e
    text = "".join(text_parts)
    usage = None
    if "usage" in data:
        u = data["usage"] or {}
        if not isinstance(u, dict):
            # A scalar usage row would crash the .get reads: malformed
            # envelope, refuse typed.
            raise LLMKitProviderError(
                provider_key, None,
                f"200 response usage is a {type(u).__name__}, "
                "not an object (malformed envelope)")
        # The dict shape lives in _canonical_usage (one home for the
        # family); the fold/extraction calls stay at this site.
        usage = _canonical_usage(
            # the fold: the package total, never the fresh delta
            input_tokens=_fold_input_tokens(u),
            output_tokens=_guard_output_tokens(
                u.get("output_tokens"), provider_key),
            cached_input_tokens=u.get("cache_read_input_tokens"),
            cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
            reasoning_tokens=_thinking_tokens(u),
        )
    return ChatResponse(
        text=text,
        raw=data,
        model=model,
        provider=provider_key,
        usage=usage,
        finish_reason=normalize_finish_reason(
            "anthropic", data.get("stop_reason"), bool(tool_calls)),
        stop_details=(data.get("stop_details")
                      if isinstance(data.get("stop_details"), dict) else None),
        tool_calls=tool_calls,
        reasoning="".join(thinking_parts) or None,
    )
