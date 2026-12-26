"""Ollama payload builders and response/stream parsers.

Pure-Python functions extracted from ``OllamaProvider`` (v0.8
Phase 2.3): chat/complete/embed payload builders, embed response
parsing (basic + template-callback wrapper), and the NDJSON
stream-line parser. No network I/O.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

import json
from typing import Any

from llmkit.option_types import validate_option_types
from llmkit.errors import LLMKitNotSupportedError, LLMKitProviderError, LLMKitRequestError
from llmkit.messages import Message
from llmkit.types import ResponseSchema, Tool, ToolCall, ToolChoice
from llmkit.providers.ollama.convert import (
    _ollama_usage,
    _format_schema_to_ollama,
    _messages_to_ollama,
)
from llmkit.providers.ollama.tool_calls import (
    _extract_tool_calls,
)


# ---------------------------------------------------------------------------
# Shared helpers (extracted from OllamaProvider to eliminate sync/async
# code duplication).  These are pure-Python functions that do not touch
# the network; they take primitives in and return primitives out.
# ---------------------------------------------------------------------------


def _build_chat_payload(
    model: str,
    messages: list[Message],
    *,
    stream: bool,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | "ResponseSchema" | None = None,
    tools: list[Tool] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
) -> dict[str, Any]:
    """Build the Ollama ``/api/chat`` request payload.

    Shared by complete, complete_stream, acomplete, and
    acomplete_stream.  Encapsulates:
    - base payload (model, messages, stream)
    - options passthrough
    - format_schema -> _format_schema_to_ollama
    - format: "json" simple JSON mode via options
    - keep_alive top-level field via options
    - tools -> list[Any] of {"type": "function", "function": {...}}
    - tool_choice translation (str passthrough, dict copy,
      ToolChoice mode dispatch), with an options-dict fallback when
      no first-class tool_choice rides in
    - the reasoning resolution's ``think`` top-level field (first
      class wins; with no first-class reasoning the options-borne
      twin rides the top-level field in its place)
    - ``output_cap``/``max_tokens`` -> ``num_predict`` mapping with
      the options-chain precedence
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": _messages_to_ollama(messages),
        "stream": stream,
    }
    # Option types are the adapter's business:
    # Ollama would silently tolerate a string where a number is
    # declared -- the original hiding place -- but silent tolerance
    # is the same seam bug wearing a friendlier mask. Fail loud.
    validate_option_types("ollama", options)
    # Extract keep_alive — it's a top-level field in the Ollama API,
    # not inside the options dict.
    opts = dict(options or {}) if options else {}
    keep_alive = opts.pop("keep_alive", None)
    # Spec 110 (normalized reasoning): `think` is a TOP-LEVEL
    # Ollama field -- inside options the server silently ignores it
    # (verified against the real server on a :cloud model).
    _think = None
    if reasoning is not None:
        # Spec 110 v2: strings only; the resolver refuses bools
        # (TypeError) and the explicit dict forms (LLMKitNotSupportedError).
        from llmkit.reasoning import resolve_reasoning
        _resolved = resolve_reasoning("ollama", model, reasoning, model_info)
        if _resolved is not None:
            # A profile with no think key does not drive the field:
            # the bounded read, never a bare KeyError.
            _think = _resolved.native.get("think")
    # Extract format — options.format == "json" is the simple JSON mode,
    # distinct from format_schema (structured schema).
    simple_format = opts.pop("format", None)
    # `think` and `tool_choice` map to TOP-LEVEL wire fields only
    # (spec 110 / the tool envelope): an options-borne twin would
    # duplicate or mis-nest them. First-class wins (the seed/stop
    # precedent); with no first-class set, the options twin rides
    # in its place -- the documented pass-through face. Either
    # way the twin never survives into `options`.
    if tool_choice is None:
        tool_choice = opts.pop("tool_choice", None)
    else:
        opts.pop("tool_choice", None)
    # `think` mirrors the tool_choice face: with no first-class
    # reasoning, the options-borne twin rides the top-level field
    # (bool-faced: a non-bool twin is a malformed option -- refuse
    # typed, never an unvalidated value on the wire); with
    # first-class reasoning set it is consumed (first-class wins).
    # Either way the twin never survives into `options`.
    if reasoning is None:
        _think = opts.pop("think", None)
        if _think is not None and not isinstance(_think, bool):
            raise LLMKitRequestError(
                f"options['think'] must be a bool; got "
                f"{type(_think).__name__}")
    else:
        opts.pop("think", None)
    # First-class parameters override options (spec 104).
    if seed is not None:
        opts.pop("seed", None)
    if stop is not None:
        opts.pop("stop", None)
    if seed is not None:
        opts["seed"] = seed
    if stop is not None:
        opts["stop"] = stop
    # Ollama's wire name for the output cap is num_predict; the canonical max_tokens maps to it.
    # Precedence: caller num_predict > caller max_tokens > the first-class
    # output_cap param > bundle > calculated > fallthrough.
    _cap = opts.pop("max_tokens", None)
    if "num_predict" not in opts:
        if _cap is None and output_cap is not None:
            _cap = output_cap
        if _cap is None:
            from llmkit.output_cap import default_output_cap, output_cap_for
            if model_info is not None:
                _cap = output_cap_for("ollama", model_info).tokens
            else:
                _cap = default_output_cap("ollama", model).tokens
        opts["num_predict"] = _cap
    if opts:
        payload["options"] = opts
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    if _think is not None:
        payload["think"] = _think
    # Simple JSON mode: options.format == "json"
    if simple_format is not None:
        payload["format"] = simple_format
    ollama_format = _format_schema_to_ollama(format_schema)
    if ollama_format is not None:
        payload["format"] = ollama_format
    if tools:
        # Ollama's tool shape mirrors OpenAI's:
        # {"type": "function", "function": {name, description,
        # parameters}}. The canonical ``Tool`` dataclass has
        # name/description/parameters; we wrap it in the
        # function envelope.
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
    if tool_choice is not None:
        # OpenAI-compatible shape. Pass-through dicts are
        # also supported (escape hatch).
        if isinstance(tool_choice, str):
            # Case-fold the canonical mode names (ToolChoice's mode
            # constants ARE the lowercase spellings); an unrecognized
            # spelling rides verbatim as the escape hatch.
            folded = tool_choice.lower()
            payload["tool_choice"] = (
                folded if folded in ("auto", "none", "required") else tool_choice
            )
        elif isinstance(tool_choice, dict):
            payload["tool_choice"] = dict(tool_choice)
        else:
            # A non-ToolChoice truthy shape reads its wire faces
            # and crashes bare; refuse typed at the boundary.
            if not isinstance(tool_choice, ToolChoice):
                raise LLMKitRequestError(
                    f"tool_choice must be ToolChoice, str, or dict; "
                    f"got {type(tool_choice).__name__}"
                )
            # Ollama's /api/chat has NO parallel-call switch: the
            # flag cannot be expressed on this wire. Refuse loud
            # (parity with the Gemini arm: honored or refused,
            # never silently dropped).
            if tool_choice.disable_parallel_tool_use:
                raise LLMKitNotSupportedError(
                    provider="ollama",
                    capability="disable_parallel_tool_use",
                    hint=("Ollama's chat API has no parallel-call switch; "
                          "call tools sequentially (mode='tool') instead, "
                          "or drop the flag"),
                )
            if tool_choice.mode == "auto":
                payload["tool_choice"] = "auto"
            elif tool_choice.mode == "none":
                payload["tool_choice"] = "none"
            elif tool_choice.mode == "required":
                payload["tool_choice"] = "required"
            else:  # tool
                payload["tool_choice"] = {
                    "type": "function",
                    "function": {"name": tool_choice.name},
                }
    return payload


def _build_complete_payload(
    model: str,
    messages: list[Message],
    *,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | "ResponseSchema" | None = None,
    tools: list[Tool] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
) -> dict[str, Any]:
    """Wrapper for _build_chat_payload with stream=False (spec 102
    template callback; carries spec 110's reasoning to the chat
    builder)."""
    return _build_chat_payload(
        model, messages, stream=False, options=options,
        format_schema=format_schema, tools=tools, tool_choice=tool_choice,
        seed=seed, stop=stop, reasoning=reasoning, output_cap=output_cap, model_info=model_info,
    )


def _build_embed_payload(model: str, texts: list[str]) -> dict[str, Any]:
    """Build the Ollama /api/embed request payload (spec 102 template callback)."""
    return {"model": model, "input": texts}


def _parse_embed_basic(
    provider_key: str, model: str, data: dict[str, Any]
) -> list[list[float]]:
    """Parse an Ollama ``/api/embed`` response into a list of vectors.

    Handles the ``embeddings`` (batch) and ``embedding`` (single)
    field names and converts each vector to ``list[float]``.
    Wired into the ``_do_embed``/``_do_aembed`` template via the
    (provider_key, model, data) callback signature; the count
    invariant rides the embed orchestrator's return face.
    """
    if "embeddings" in data:
        vectors = data["embeddings"]
    elif "embedding" in data:
        vectors = [data["embedding"]]
    else:
        raise LLMKitProviderError(
            provider_key,
            None,
            "Ollama response missing 'embeddings' / 'embedding' field",
        )
    if not isinstance(vectors, list) or not all(
        isinstance(v, (list, tuple)) for v in vectors
    ):
        raise LLMKitProviderError(
            provider_key,
            None,
            "Ollama response 'embeddings' is not a list of vectors",
        )
    try:
        return [list(map(float, v)) for v in vectors]
    except (TypeError, ValueError) as e:
        # Fail loud with a named LLMKitError instead of letting a raw
        # ValueError/TypeError escape the API boundary (the provider
        # returned a non-numeric vector).
        raise LLMKitProviderError(
            provider_key,
            None,
            f"Ollama embedding vector is not numeric: {e}",
        ) from e


def _parse_stream_line(
    provider_key: str,
    line: str,
) -> tuple[str, str | None, dict[str, Any] | None, dict[str, Any], bool, list[ToolCall]]:
    """Parse one streaming JSON line from Ollama's ``/api/chat`` stream.

    Returns ``(delta_text, finish_reason, usage, raw_data, is_done,
    tool_calls)``.

    - ``delta_text``: the ``message.content`` delta (may be ``""``).
    - ``finish_reason``: ``done_reason`` if ``done`` is true, else ``None``.
    - ``usage``: usage dict if present on this line, else ``None``.
    - ``raw_data``: the parsed JSON dict.
    - ``is_done``: whether ``done`` is true (final snapshot).
    - ``tool_calls``: the ``ToolCall`` list from ``message.tool_calls``
      on this line (empty when the line carries none). Pure return --
      the caller appends to its own accumulator, so a refactor that
      forgets the accumulation is a visible dropped return value, not
      a silent in-place side effect.
    """
    try:
        data = json.loads(line)
    except json.JSONDecodeError as e:
        raise LLMKitProviderError(
            provider_key,
            None,
            f"Malformed JSON in stream: {e}; line: {line[:200]!r}",
        ) from e
    if not isinstance(data, dict):
        # A decoded non-object stream line (a bare list/scalar) is a
        # malformed envelope, not a missing message: refuse with the
        # parse law's own typed error instead of crashing on .get.
        # A hostile line must not ride a multi-megabyte message into
        # the exception (the sse cap law): head only.
        raise LLMKitProviderError(
            provider_key, None,
            f"stream line is {type(data).__name__}, not an object "
            f"(malformed envelope); line: {line[:200]!r}",
        )
    message = data.get("message")
    if message is None:
        message = {}
    if not isinstance(message, dict):
        raise LLMKitProviderError(
            provider_key,
            None,
            f"stream line carries wrong type for message: "
            f"{type(message).__name__} (malformed envelope)",
        )
    # The Ollama /api/chat stream sends ``content`` as the
    # Delta semantics: ``content`` arrives as the delta since the
    # previous chunk, NOT a cumulative snapshot. Cloud models with
    # thinking (kimi, gemma4 cloud) emit many small deltas that are
    # NOT prefix-extensions of one another, so the delta emitted is
    # the raw ``content`` value itself -- never a prefix-extension
    # computed from the previous text: an out-of-range slice would
    # return the whole string. ``thinking`` rides
    # StreamChunk.reasoning whenever include_reasoning is not False
    # (the stream step's law); the chunk's text face carries
    # content alone.
    #
    # Streaming-with-tools: Ollama sends complete
    # tool_calls in a single chunk (not
    # incrementally like OpenAI). We accumulate
    # them and emit on the final chunk.
    tool_calls = _extract_tool_calls(message)
    delta = message.get("content")
    if delta is None:
        delta = ""
    elif not isinstance(delta, str):
        # A truthy non-string 'content' (a dict/list from a broken
        # server) would ride StreamChunk.text untyped and break the
        # accumulator: the malformed envelope refuses typed, one law
        # with the message-shape gate above.
        raise LLMKitProviderError(
            provider_key, None,
            "stream line message content is "
            f"{type(delta).__name__}, not a string (malformed envelope)",
        )
    # A non-boolean `done` (e.g. a proxy sending "done": "false")
    # would terminate or extend the stream by truthiness-guessing;
    # termination is a wire-contract fact, not a string face.
    _done_raw = data.get("done")
    if _done_raw is not None and not isinstance(_done_raw, bool):
        raise LLMKitProviderError(
            provider_key,
            None,
            "Ollama stream chunk carries a non-boolean 'done' flag "
            f"({type(_done_raw).__name__}); refusing to guess at "
            "stream termination.",
        )
    is_done = bool(_done_raw)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    if is_done:
        finish_reason = data.get("done_reason")
        usage = _ollama_usage(data)
    return delta, finish_reason, usage, data, is_done, tool_calls
