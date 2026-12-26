"""OpenAI payload/response conversion helpers.

Pure-Python functions extracted from ``OpenAIProvider`` to
eliminate sync/async code duplication. Schema walker, tool-choice
translation, message/block conversion, payload builders, and the
reasoning-model max_completion_tokens routing. No network I/O.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

import base64
import json
from typing import Any

from llmkit.finish_reason import known_provider, normalize_finish_reason
from llmkit.option_types import validate_option_types
from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitMalformedResponseError,
)
from llmkit.reasoning import resolve_reasoning
from llmkit.diagnostics import log_warning
from llmkit.messages import (
    ImageBlock,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.output_cap import default_output_cap
from llmkit.types import ChatResponse, ResponseSchema, Tool, ToolCall, ToolChoice, canonicalize_format_schema, empty_usage
from llmkit.schema_utils import inject_additional_properties_false
from llmkit.providers.openai.profile import OPENAI_PROFILE, ProtocolProfile


# ---------------------------------------------------------------------------
# Wire vocabularies -- one home per family for the OpenAI converter
# ---------------------------------------------------------------------------

# The output-token cap's two native wire keys. Both are accepted from
# the caller; one is selected per model, and passing both is refused.
_MAX_TOKENS_KEY = "max_tokens"
_MAX_COMPLETION_TOKENS_KEY = "max_completion_tokens"

# ---------------------------------------------------------------------------
# THE SEAL: the response-parse faces moved to ``convert_parse.py``; every
# historically importable name re-exports here byte-stable (sse.py,
# provider.py, vllm, and the test pins import through this face).
# ---------------------------------------------------------------------------
from llmkit.providers.openai.convert_parse import (
    _WIRE_USAGE_PROMPT_TOKENS,
    _WIRE_USAGE_COMPLETION_TOKENS,
    _WIRE_USAGE_COMPLETION_TOKENS_DETAILS,
    _WIRE_USAGE_PROMPT_TOKENS_DETAILS,
    _WIRE_USAGE_CACHED_TOKENS,
    _WIRE_USAGE_REASONING_TOKENS,
    _require_usage_shape,
    _openai_response_to_chat,
    _parse_embed_response_wrapper,
)

__all__ = [
    "_WIRE_USAGE_PROMPT_TOKENS",
    "_WIRE_USAGE_COMPLETION_TOKENS",
    "_WIRE_USAGE_COMPLETION_TOKENS_DETAILS",
    "_WIRE_USAGE_PROMPT_TOKENS_DETAILS",
    "_WIRE_USAGE_CACHED_TOKENS",
    "_WIRE_USAGE_REASONING_TOKENS",
    "_require_usage_shape",
    "_openai_response_to_chat",
    "_parse_embed_response_wrapper",
    "ChatResponse",
    "ToolCall",
    "empty_usage",
    "known_provider",
    "normalize_finish_reason",
    "LLMKitMalformedResponseError",
    "LLMKitProviderError",
]


def _tool_choice_to_openai(choice: Any) -> str | dict[str, Any]:
    """Translate ToolChoice (or str/dict) to OpenAI's wire shape.

    OpenAI's tool_choice is a string ("auto" / "none" /
    "required") or a dict (``{"type": "function",
    "function": {"name": "..."}}``). The parallel-call switch does
    not ride this translation -- it lands on the wire as the
    request-level ``parallel_tool_calls`` flag, handled beside the
    choice by the payload builder, so a forced mode survives a
    disable_parallel_tool_use request.
    """
    if isinstance(choice, ToolChoice):
        if choice.mode == "auto":
            return "auto"
        if choice.mode == "none":
            return "none"
        if choice.mode == "required":
            return "required"
        # mode == "tool"
        return {"type": "function", "function": {"name": choice.name}}
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        return dict(choice)
    # Per-call input validation.
    raise LLMKitRequestError(
        f"tool_choice must be ToolChoice, str, or dict; got {type(choice).__name__}"
    )


def _format_schema_to_response_format(
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> dict[str, Any] | None:
    """Translate the dict-with-magic-keys or
    ResponseSchema into the OpenAI ``response_format`` value, or
    None if no schema was given.

    The wire shape is::

        {"type": "json_object"}                                  # simple
        {"type": "json_schema", "json_schema": {                 # strict
            "name": "...",
            "schema": {...with additionalProperties: false...},
            "strict": True,
        }}

    Two supported forms: ``ResponseSchema`` (full control -- strict
    flag, provider-facing name) and a plain ``dict`` (the raw JSON
    Schema body itself; always non-strict, name empty). The
    dict-with-magic-keys form (``strict``/``name`` extracted from
    the dict) is not supported -- the dict is always the raw schema
    body.
    """
    strict, name, schema_body = canonicalize_format_schema(format_schema)
    if schema_body is None:
        return None
    if strict:
        # Name is always present here: ResponseSchema rejects empty
        # names at construction and a dict is always non-strict --
        # the nameless-strict branch was unreachable.
        schema = inject_additional_properties_false(schema_body)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": schema,
                "strict": True,
            },
        }
    # Non-strict: json_object mode. Warn if a schema body was
    # provided but won't be enforced.
    if schema_body:
        log_warning(
            "OpenAI json_object mode does not enforce the schema body; "
            "use ResponseSchema(name=..., schema=..., strict=True) for "
            "strict JSON-schema enforcement."
        )
    return {"type": "json_object"}


# Subset of OpenAI's sampling parameters we forward. Anything else
# in options is dropped with a typed error -- the user should know
# they're passing a param OpenAI doesn't accept.
_OPENAI_SAMPLING_PARAMS: frozenset[str] = frozenset({"temperature", "top_p"})

# Reasoning-model classification (models requiring
# max_completion_tokens instead of max_tokens; they reject the
# legacy name with a 400): resolved from the model catalog's
# reasoning_model row field through model_resolve -- never a
# code-baked model list or a name-keyed data block (the shared
# per-provider lookup singleton resolves it, no import-time file I/O).
def _default_max_tokens(model: str, profile: ProtocolProfile = OPENAI_PROFILE) -> int:
    """The default output-token cap for *model* (bundle > calculated > fallthrough).

    Always an int: every provider sends a cap, resolved in one place
    by ``llmkit.model_info.default_output_cap``.
    """
    return default_output_cap(profile.provider_key, model).tokens


def _is_reasoning_model(
    model: str, model_info: "ModelInfo | None" = None, profile: ProtocolProfile = OPENAI_PROFILE,
) -> bool:
    """True when the model needs max_completion_tokens instead of max_tokens.

    Reads the ``reasoning_model`` row field (exact row, else the
    boundary-safe longest family row) from the bundled openai data.
    """
    if model_info is None:
        from llmkit.model_resolve import resolve
        bare = model.lower()
        if profile.route_prefix and bare.startswith(profile.route_prefix):
            bare = bare[len(profile.route_prefix):]
        # The provider-prefixed form also arrives here (an id copied
        # from the client face): strip '<provider_key>/' the way the
        # vllm twin does, so resolution and the reasoning gate see
        # the bare bundle key.
        provider_prefix = f"{profile.provider_key}/"
        if bare.startswith(provider_prefix):
            bare = bare[len(provider_prefix):]
        served = model
        if profile.route_prefix and served.lower().startswith(profile.route_prefix):
            served = served[len(profile.route_prefix):]
        if served.startswith(provider_prefix):
            served = served[len(provider_prefix):]
        # The consult matches the compose ladder: the id as served
        # first, the lowercased form as the fallback -- model keys
        # carry the served spelling verbatim.
        model_info = resolve(profile.provider_key, served)
        if model_info is None and served != bare:
            model_info = resolve(profile.provider_key, bare)
    return bool(model_info is not None and model_info.reasoning_model)


# Additional pass-through options (not sampling params, but valid
# OpenAI API request fields that we forward verbatim).
_OPENAI_PASSTHROUGH_OPTIONS: frozenset[str] = frozenset({
    "logprobs", "top_logprobs", "seed", "stop",
})


def _block_to_openai(block: Any) -> dict[str, Any]:
    """Convert a single content block to an OpenAI content part.

    OpenAI's chat content block shape::

        TextBlock:   {"type": "text", "text": "..."}
        ImageBlock:  {"type": "image_url",
                      "image_url": {"url": "data:image/png;base64,..."}}
    """
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageBlock):
        b64 = base64.b64encode(block.data).decode("ascii")
        url = f"data:{block.media_type};base64,{b64}"
        return {
            "type": "image_url",
            "image_url": {"url": url},
        }
    # Per-call caller input rides LLMKitRequestError (the taxonomy: only
    # caller CONFIGURATION rides LLMKitConfigurationError -- the sibling
    # _messages_to_openai arm states the same law).
    raise LLMKitRequestError(
        f"Unsupported content block: {type(block).__name__}"
    )


def _messages_to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert canonical ``Message`` list to OpenAI's wire shape.

    OpenAI uses the same role taxonomy we do (system, user,
    assistant, tool) so this is a direct translation. Image content
    blocks map to ``image_url`` parts.

    Tool-result messages (Role.TOOL) carry a list of
    ``ToolResultBlock`` whose ``tool_call_id`` and ``content`` map
    to OpenAI's ``tool_call_id`` and ``content`` fields on a tool
    message. OpenAI expects ONE tool message per tool result, so we
    split a single canonical TOOL message into N OpenAI messages.

    Assistant messages carrying ``ToolUseBlock`` in their content
    list map to OpenAI's ``message.tool_calls`` field. We extract
    the ToolUseBlocks and serialise their ``input`` to a JSON string
    (OpenAI's wire shape). The remaining text blocks (if any) go
    into ``message.content``.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == Role.TOOL:
            if not isinstance(m.content, list):
                # Per-call input validation.
                raise LLMKitRequestError(
                    "Role.TOOL messages must have a list of "
                    "ToolResultBlock as content"
                )
            for b in m.content:
                if not isinstance(b, ToolResultBlock):
                    # Per-call input validation.
                    raise LLMKitRequestError(
                        f"Role.TOOL message contains a "
                        f"{type(b).__name__}; expected ToolResultBlock."
                    )
                out.append({
                    "role": "tool",
                    "tool_call_id": b.tool_call_id,
                    "content": b.content,
                })
            continue
        if isinstance(m.content, str):
            out.append({"role": m.role.value, "content": m.content})
            continue
        # List content: extract ToolUseBlocks, build tool_calls.
        # Remaining blocks (Text, Image) form the content field.
        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        for b in m.content:
            if isinstance(b, TextBlock):
                text_parts.append(b.text)
            elif isinstance(b, ImageBlock):
                image_parts.append(_block_to_openai(b))
            elif isinstance(b, ToolUseBlock):
                tool_calls.append({
                    "id": b.id,
                    "type": "function",
                    "function": {
                        "name": b.name,
                        "arguments": json.dumps(b.input),
                    },
                })
            else:
                # Fail loud on an unexpected content block instead of
                # silently dropping it. Per-call caller input rides
                # LLMKitRequestError; only caller configuration rides
                # LLMKitConfigurationError.
                raise LLMKitRequestError(
                    f"OpenAI: unsupported content block "
                    f"{type(b).__name__} in {m.role.value} message."
                )
        content: str | list[Any] | None
        if not text_parts and not image_parts:
            # Pure tool-call message. OpenAI wants content: null.
            content = None
        elif image_parts:
            content = (
                [{"type": "text", "text": "\n".join(text_parts)}]
                if text_parts
                else []
            ) + image_parts
        else:
            content = "\n".join(text_parts)
        msg: dict[str, Any] = {"role": m.role.value, "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        out.append(msg)
    return out


# ---------------------------------------------------------------------------
# Shared helpers (extracted from OpenAIProvider to eliminate sync/async
# code duplication).  These are pure-Python functions that do not touch
# the network; they take primitives in and return primitives out.
# ---------------------------------------------------------------------------


def _validate_options(
    options: dict[str, Any] | None,
    *,
    allow_stream_options: bool = False,
    model: str = "",
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
    profile: ProtocolProfile = OPENAI_PROFILE,
) -> dict[str, Any]:
    """Validate and normalise the user-supplied options dict.

    Shared by complete, complete_stream, acomplete, and
    acomplete_stream.  Encapsulates:
    - Forwarding sampling params (temperature, top_p) and max_tokens.
    - Passing through stream_options when ``allow_stream_options`` is True.
    - Raising LLMKitRequestError for unsupported keys (with a
      helpful top_k hint).
    - Using max_completion_tokens instead of max_tokens for reasoning models.
    """
    # Reasoning models (o1, o3, gpt-5, gpt-5.5, etc.) require
    # max_completion_tokens instead of max_tokens. Both native keys are
    # accepted from the caller; max_tokens is routed to the correct key
    # for the model, and a caller-supplied max_completion_tokens is
    # honoured verbatim.
    is_reasoning = _is_reasoning_model(model, model_info, profile)
    max_tokens_key = _MAX_COMPLETION_TOKENS_KEY if is_reasoning else _MAX_TOKENS_KEY

    # The per-call invariant the parser enforces at load (a
    # non-positive default cap is a broken bundle) holds here too:
    # a non-positive output_cap is an invalid request body --
    # refuse it, never ship it to a provider 400. Booleans ride
    # int as 0/1 and must refuse explicitly; a float cap corrupts
    # the max-completion arithmetic silently.
    if output_cap is not None:
        if isinstance(output_cap, bool) or not isinstance(output_cap, int):
            raise LLMKitRequestError(
                f"output_cap must be an int; got {output_cap!r}")
        if output_cap <= 0:
            raise LLMKitRequestError(
                f"output_cap must be positive; got {output_cap}")

    opts: dict[str, Any] = {}
    # The default cap is always sent; a caller's max_tokens / max_completion_tokens replaces it.
    opts[max_tokens_key] = output_cap if output_cap is not None else _default_max_tokens(model, profile)
    if not options:
        return opts
    # Option types are the adapter's business: fail loud on a
    # non-numeric value for a known numeric knob, before the
    # allowlist loop.
    validate_option_types(profile.provider_key, options)
    # Both keys map to the one wire key, so passing both would
    # silently let the later one win. It is a caller mistake: refuse
    # it, name both keys.
    if _MAX_TOKENS_KEY in options and _MAX_COMPLETION_TOKENS_KEY in options:
        # Per-call input validation.
        raise LLMKitRequestError(
            f"{profile.label}: options carry both 'max_tokens' and 'max_completion_tokens' (one output cap "
            "under two names); pass only one"
        )
    # Non-positive options-carried caps fail the same per-call
    # invariant (the type validation above has already proven
    # them numeric).
    for _cap_key in (_MAX_TOKENS_KEY, _MAX_COMPLETION_TOKENS_KEY):
        if _cap_key in options and options[_cap_key] <= 0:
            raise LLMKitRequestError(
                f"{profile.label}: {_cap_key}={options[_cap_key]!r} is "
                f"invalid (the output cap must be positive)")
    allowed = (
        _OPENAI_SAMPLING_PARAMS
        | {_MAX_TOKENS_KEY, _MAX_COMPLETION_TOKENS_KEY}
        | _OPENAI_PASSTHROUGH_OPTIONS
        | set(profile.extra_sampling_params)
    )
    if allow_stream_options:
        allowed = allowed | {"stream_options"}
    for k, v in options.items():
        if k == "stream_options" and allow_stream_options:
            opts[k] = v
        elif k in _OPENAI_SAMPLING_PARAMS:
            opts[k] = v
        elif k in profile.extra_sampling_params:
            # Profile-declared wire param, forwarded verbatim like the
            # shared sampling set ([spec 112]: the vllm wire takes top_k).
            opts[k] = v
        elif k == _MAX_TOKENS_KEY:
            opts[max_tokens_key] = v
        elif k == _MAX_COMPLETION_TOKENS_KEY:
            # Route via max_tokens_key like max_tokens.
            # On reasoning models the key IS max_completion_tokens (no
            # behavior change); on non-reasoning models a caller's
            # max_completion_tokens is mapped to max_tokens instead of
            # being forwarded verbatim (the verbatim forward sent an
            # ignored limit and, if the caller also passed max_tokens,
            # duplicate keys).
            opts[max_tokens_key] = v
        elif k in _OPENAI_PASSTHROUGH_OPTIONS:
            # The reasoning-model stop gate applies to whatever
            # door the param arrives through: first-class stop
            # refuses typed on a reasoning row (verbatim otherwise),
            # so a twin riding under options must not get around it.
            if k == "stop":
                # Validate BEFORE the era gate: the caller's malformed
                # value refuses typed on every spelling; a well-formed
                # param on a reasoning era is the typed refusal (the
                # era answers the legacy param with a 400).
                _validate_stop_value(v, label=profile.label)
                if is_reasoning:
                    raise LLMKitRequestError(
                        f"{profile.label}: the reasoning era carries no "
                        "'stop' (the era answers the legacy param with "
                        "a 400); pass stop only for non-reasoning models"
                    )
            opts[k] = v
        else:
            # Unknown-option errors are per-call input validation:
            # LLMKitRequestError.
            # LLMKitNotSupportedError stays reserved for "this provider
            # doesn't implement this capability". A profile-carried hint
            # may ride along (the openai top_k foot-gun text).
            supported = sorted(allowed)
            extra_hint = profile.top_k_hint if k == "top_k" else ""
            raise LLMKitRequestError(
                f"unsupported option {k!r} for {profile.label} "
                f"(supported: {supported}).{extra_hint}",
            )
    return opts


def _validate_stop_value(stop: Any, *, label: str = "OpenAI") -> None:
    """The stop door: a non-empty string or a list of non-empty strings.

    An empty element rides the wire and answers OpenAI's 400 -- a
    caller-input mistake typed here, on every spelling the value can
    arrive through (the passthrough options door and the first-class
    builder face).
    """
    if isinstance(stop, str):
        if not stop.strip():
            raise LLMKitRequestError(
                f"{label}: stop must be a non-empty string or a list "
                "of non-empty strings (an empty value 400s on the wire)")
        return
    if isinstance(stop, list):
        for el in stop:
            if not isinstance(el, str) or not el.strip():
                raise LLMKitRequestError(
                    f"{label}: stop must be a non-empty string or a "
                    f"list of non-empty strings (got {el!r})")
        return
    raise LLMKitRequestError(
        f"{label}: stop must be a non-empty string or a list of "
        f"non-empty strings, got {type(stop).__name__}")


def _build_payload(
    model: str,
    messages: list[Message],
    *,
    stream: bool,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | "ResponseSchema" | None = None,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
    profile: ProtocolProfile = OPENAI_PROFILE,
) -> dict[str, Any]:
    """Build the OpenAI ``/v1/chat/completions`` request payload.

    Shared by complete, complete_stream, acomplete, and
    acomplete_stream.  Encapsulates:
    - Base payload (model, messages, stream flag).
    - Options validation (sampling params, max_tokens, stream_options).
    - format_schema -> _format_schema_to_response_format.
    - tools -> OpenAI tool shape with inject_additional_properties_false.
    - tool_choice -> _tool_choice_to_openai translation.
    """
    # Strip first-class params from options before validation.
    # _validate_options rejects unknown keys; seed and stop are handled
    # as first-class parameters. Only strip when the first-class param
    # is actually provided (not None) — when it's None, options passthrough
    # should survive.
    if options:
        strip_keys = set()
        if seed is not None:
            strip_keys.add("seed")
        if stop is not None:
            strip_keys.add("stop")
        if strip_keys:
            options = {k: v for k, v in options.items()
                       if k not in strip_keys}
    opts = _validate_options(
        options,
        allow_stream_options=stream,
        model=model,
        output_cap=output_cap,
        model_info=model_info,
        profile=profile,
    )

    if format_schema is not None:
        opts["response_format"] = _format_schema_to_response_format(format_schema)

    payload: dict[str, Any] = {
        "model": model,
        "messages": _messages_to_openai(messages),
    }
    payload.update(opts)
    if stream:
        payload["stream"] = True
        # Default to include_usage in streaming so callers can read
        # the final token count without a second non-streaming call.
        payload.setdefault("stream_options", {"include_usage": True})

    if tools:
        # Validate every tool item BEFORE attribute access: a dict or a
        # non-Tool object in the list refuses typed instead of escaping a
        # bare AttributeError from the payload build below.
        for t in tools:
            if isinstance(t, Tool):
                continue
            if isinstance(t, dict):
                if not isinstance(t.get("name"), str) or not t["name"]:
                    raise LLMKitRequestError(
                        f"OpenAI: tools item dict needs a non-empty 'name'; "
                        f"got {t.get('name')!r}"
                    )
                if not isinstance(t.get("parameters"), dict):
                    raise LLMKitRequestError(
                        f"OpenAI: tools[{t.get('name')!r}] needs a "
                        "'parameters' dict"
                    )
                continue
            raise LLMKitRequestError(
                f"OpenAI: tools items must be Tool or dict; got "
                f"{type(t).__name__}"
            )
        # OpenAI's tool shape: list[Any] of
        # {"type": "function", "function": {"name", "description",
        # "parameters"}}. The canonical ``Tool`` dataclass has
        # name/description/parameters; we wrap it in the
        # OpenAI function envelope. Dict items validated above ride
        # the same attributes via .get, a missing field lands as
        # None on the wire (the caller's shape, not the library's).
        payload["tools"] = [
            {
                "type": "function",
                "function": (
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    if isinstance(t, Tool)
                    else {
                        "name": t.get("name", ""),
                        "description": t.get("description"),
                        "parameters": t.get("parameters", {}),
                    }
                ),
            }
            for t in tools
        ]
    if tool_choice is not None:
        payload["tool_choice"] = _tool_choice_to_openai(tool_choice)
        # The parallel-call switch lands on the wire beside the
        # choice (request-level ``parallel_tool_calls``) -- the
        # forced mode survives a disable request.
        if isinstance(tool_choice, ToolChoice) and \
                tool_choice.disable_parallel_tool_use:
            payload["parallel_tool_calls"] = False
    # Seed: top-level request body field on OpenAI. Booleans ride
    # int as 0/1 and wire as a bool value; refuse typed.
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise LLMKitRequestError(
                f"seed must be an int; got {seed!r}")
        payload["seed"] = seed
    # Stop sequences: top-level `stop` field on OpenAI.
    # REASONING-ERA ROWS REFUSE THE LEGACY PARAM: gpt-5/6 answer it
    # with a 400 ("Unsupported parameter: 'stop'") -- the row's own
    # reasoning_model flag is the gate; the param never rides a
    # reasoning-era request (a compat gate at the builder, never a
    # provider 400). Non-reasoning rows keep it verbatim.
    if stop is not None:
        # The typed door rides both spellings (the passthrough options
        # branch validates through _validate_stop_value): the same
        # empty-element face, refused at the builder.
        _validate_stop_value(stop, label=profile.label)
        if not _is_reasoning_model(model, model_info, profile):
            payload["stop"] = stop
        else:
            # The reasoning era answers the legacy param with a 400 --
            # refuse before the wire, the strict face both openai
            # wires give the unsupported knob (a well-formed param
            # never vanishes without a trace).
            raise LLMKitRequestError(
                f"{profile.label}: the reasoning era carries no 'stop' "
                "(the era answers the legacy param with a 400); pass "
                "stop only for non-reasoning models"
            )
    # The normalized level resolves to the native reasoning_effort
    # from the model's row. A non-reasoning model refuses
    # loud -- never a silently-dropped knob.
    if reasoning is not None:
        if not _is_reasoning_model(model, model_info, profile):
            raise LLMKitNotSupportedError(
                provider=profile.provider_key,
                capability="reasoning",
                hint=f"model {model!r} is not a reasoning model ({profile.reasoning_spec})",
            )
        resolved = resolve_reasoning(profile.provider_key, model, reasoning, model_info)
        if resolved is not None:
            payload.update(resolved.native)
    return payload


def _build_complete_payload(
    model: str,
    messages: list[Message],
    *,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | "ResponseSchema" | None = None,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
    profile: ProtocolProfile = OPENAI_PROFILE,
) -> dict[str, Any]:
    """Wrapper for _build_payload with stream=False (template callback)."""
    return _build_payload(
        model, messages, stream=False, options=options,
        format_schema=format_schema, tools=tools, tool_choice=tool_choice,
        seed=seed, stop=stop, reasoning=reasoning, output_cap=output_cap, model_info=model_info, profile=profile,
    )


def _build_embed_payload(model: str, texts: list[str]) -> dict[str, Any]:
    """Build the OpenAI /v1/embeddings request payload (template callback)."""
    return {"model": model, "input": texts}


