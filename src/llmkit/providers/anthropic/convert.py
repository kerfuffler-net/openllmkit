"""Anthropic payload/response conversion helpers.

Pure-Python functions extracted from ``AnthropicProvider`` to
eliminate sync/async duplication. They take primitives in and return
primitives out; no network I/O.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.finish_reason import normalize_finish_reason

_log = logging.getLogger("llmkit.providers.anthropic")
from llmkit.reasoning import resolve_reasoning
from llmkit.messages import (
    ImageBlock,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.model_resolve import resolve
from llmkit.output_cap import default_output_cap
from llmkit.types import (
    ChatResponse,
    ResponseSchema,
    ToolCall,
    ToolChoice,
    canonicalize_format_schema,
)
from llmkit.option_types import validate_option_types
from llmkit.schema_utils import (
    inject_additional_properties_false,
    validate_anthropic_format_schema,
)


# ---------------------------------------------------------------------------
# Wire vocabularies -- one home per family for the Anthropic converter
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# THE SEAL: the response-parse faces moved to ``convert_parse.py``; every
# historically importable name re-exports here (the import face of this
# module stays byte-stable for sse.py, provider.py, and the test pins).
# ---------------------------------------------------------------------------
from llmkit.providers.anthropic.convert_parse import (
    _SAMPLING_PARAM_NAMES,
    _ERROR_SCAN_BYTES,
    _SAMPLING_REJECTION_PHRASES,
    _is_sampling_rejection,
    _thinking_tokens,
    _fold_input_tokens,
    _guard_output_tokens,
    _canonical_usage,
    _anthropic_response_to_chat,
)

__all__ = [
    "_SAMPLING_PARAM_NAMES",
    "_ERROR_SCAN_BYTES",
    "_SAMPLING_REJECTION_PHRASES",
    "_is_sampling_rejection",
    "_thinking_tokens",
    "_fold_input_tokens",
    "_guard_output_tokens",
    "_canonical_usage",
    "_anthropic_response_to_chat",
    "ChatResponse",
    "LLMKitMalformedResponseError",
    "LLMKitProviderError",
    "ToolCall",
    "normalize_finish_reason",
]

# The request's own first-class fields: an options key naming one
# would silently replace the argument.
_RESERVED_REQUEST_FIELDS: tuple[str, ...] = (
    "model", "messages", "stream", "system", "tools", "tool_choice",
    "output_config",  # builder-owned (reasoning effort + strict format)
)

# Thinking wire types whose blocks come back EMPTY unless display is
# "summarized".
_THINKING_DISPLAYED_TYPES: tuple[str, ...] = ("adaptive", "enabled")
_THINKING_DISPLAY_SUMMARIZED = "summarized"


# ---------------------------------------------------------------------------
# Shared helpers (extracted from AnthropicProvider to eliminate sync/async
# code duplication).  These are pure-Python functions that do not touch
# the network; they take primitives in and return primitives out.
# ---------------------------------------------------------------------------


def _format_schema_nudge(
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> str | None:
    """Translate a non-strict ``format_schema`` into an Anthropic
    system-prompt nudge.

    Anthropic's structured outputs are GA (``output_config.format``)
    for the 4.5+ line; strict enforcement goes
    through :func:`_format_schema_to_output_config`, not through a
    prompt nudge. This nudge is the ``strict=False`` fallback only:
    a best-effort system-prompt instruction asking the model to emit
    JSON matching the schema. Per the library contract, a
    ``format_schema`` a provider cannot honor must fail loudly rather
    than be silently ignored -- which is why the strict path takes
    the native wire field (when the model supports it) instead of
    pretending a nudge is enforcement.

    - ``None`` -> ``None`` (caller gates on this).
    - ``ResponseSchema(strict=True)`` -> ``LLMKitNotSupportedError`` is
      raised unconditionally here: a strict schema reaching the nudge
      would pretend a prompt instruction is enforcement, which the
      fail-loud contract forbids. (The caller routes strict schemas
      that pass the model gate to ``_format_schema_to_output_config``
      instead.)
    - non-strict -> a system-prompt instruction; the caller should
      still validate the output (best-effort shaping, not
      enforcement).
    """
    strict, name, schema_body = canonicalize_format_schema(format_schema)
    if schema_body is None:
        return None
    if strict:
        # Invariant: a strict schema must take the native
        # ``output_config.format`` path (_build_chat_payload routes
        # strict there). If a strict schema reaches the nudge, the
        # nudge would be pretending a prompt instruction is
        # enforcement, which the fail-loud contract forbids.
        raise LLMKitNotSupportedError(
            provider="anthropic",
            capability="strict JSON-schema output via prompt nudge",
            hint=(
                "a strict schema cannot be satisfied by a "
                "system-prompt nudge; this is a routing invariant "
                "violation (strict must use output_config.format)"
            ),
        )

    # Non-strict mode: best-effort system-prompt nudge. Warn so
    # callers know enforcement is not guaranteed (matching OpenAI's
    # log_warning for the same case).
    _log.warning(
        "format_schema(strict=False) on Anthropic is a best-effort "
        "system-prompt nudge, not enforced -- validate the output."
    )

    schema_json = json.dumps(schema_body or {}, separators=(",", ":"))
    label = f" named {name!r}" if name else ""
    return (
        f"You must respond with a single JSON object{label} that "
        f"conforms to this JSON Schema:\n{schema_json}\n"
        "Output only the JSON object, with no surrounding prose or "
        "code fences."
    )


# Models whose structured-output support is known to be absent (the
# model gate's negative list). Data-driven: resolved from
# ``data/anthropic_models.json`` via the capability ladder
# (``capabilities_for``), read through the shared per-provider
# singleton (get_lookup) rather than a module-local lookup instance.

def _default_max_tokens(model: str) -> int:
    """The default output-token cap for *model* (bundle > calculated > fallthrough).

    Anthropic requires max_tokens on every request; every other provider
    sends a cap too. Resolved in one place by
    ``llmkit.model_info.default_output_cap``.
    """
    return default_output_cap("anthropic", model).tokens


def _check_structured_output_support(model: str, info: "ModelInfo | None" = None) -> None:
    """Model gate for Anthropic structured outputs.

    Raises when the bundled model knowledge says the model does not
    support structured outputs (e.g. ``claude-opus-4-1``, explicitly
    ``structured_output: false`` in
    ``src/llmkit/data/anthropic_models.json``).
    Unknown models resolve via the file's ``defaults``
    (``structured_output: true``): new 4.5+ line models pass
    without a data refresh, and if we are ever wrong the API 400s
    loudly -- still fail-loud, just server-side.
    """
    if info is None:
        from llmkit.model_resolve import resolve
        info = resolve("anthropic", model)
    if info is None or info.capabilities.get("structured_output"):
        # no row at any rung: the API 400s loudly if we are wrong (fail-loud, server-side)
        return
    raise LLMKitNotSupportedError(
        provider="anthropic",
        capability="structured output via ResponseSchema(strict=True)",
        hint=(
            f"model {model!r} does not support Anthropic structured outputs; "
            "use a 4.5+ model (opus-4.5+, sonnet-4.5+, haiku-4.5, fable-5) "
            "for ResponseSchema(strict=True), or "
            "ResponseSchema(strict=False) for a best-effort prompt nudge"
        ),
    )


def _format_schema_to_output_config(
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> dict[str, Any] | None:
    """Build the strict structured-outputs wire field for
    ``/v1/messages``.

    Anthropic's GA structured outputs use ``output_config.format``
    (no beta header required; the old ``output_format`` field +
    ``structured-outputs-2025-11-13`` header is the deprecated
    transition form, not used here). The returned dict merges into
    the request payload as ``payload["output_config"]``.

    Pipeline, in order (fail-loud before any HTTP traffic):

    1. ``canonicalize_format_schema`` -- type/size checks + the
       strict flag (shared by all providers).
    2. ``validate_anthropic_format_schema`` -- the shared
       fail-loud pre-flight: rejects unsupported
       features (numeric/string constraints, additionalProperties
       != false, ...) naming the offending key.
    3. ``inject_additional_properties_false`` -- the schema
       walker: auto-injects the *required* ``additionalProperties:
       false`` (an auto-fix, not a failure).

    The strict flag is enforced by the caller: ``_build_chat_payload``
    routes strict schemas here and non-strict ones to the nudge. A
    strict schema that reaches this function is therefore always the
    native wire field -- never a prompt nudge.
    """
    strict, _name, schema_body = canonicalize_format_schema(format_schema)
    if schema_body is None:
        return None
    if not strict:
        # Defensive: non-strict schemas take the nudge path. Routing
        # one here would silently drop the caller's schema from the
        # wire, which the fail-loud contract forbids.
        raise LLMKitConfigurationError(
            "non-strict format_schema routed to the strict "
            "output_config path; this is a routing invariant "
            "violation"
        )
    validate_anthropic_format_schema(schema_body)
    schema = inject_additional_properties_false(schema_body)
    return {
        "output_config": {
            "format": {"type": "json_schema", "schema": schema}
        }
    }


def _tool_choice_to_anthropic(choice: Any) -> dict[str, Any]:
    """Translate ToolChoice (or str/dict) to Anthropic's wire shape.

    Anthropic's tool_choice is always a dict with a ``type`` field:
    ``{"type": "auto"} | {"type": "none"} | {"type": "any"} |
    ``{"type": "tool", "name": "..."}``.

    When ``ToolChoice.disable_parallel_tool_use`` is True, the
    ``disable_parallel_tool_use`` flag is added to the wire dict
    (Anthropic's API accepts it on all tool_choice types).
    """
    disable_parallel = False
    if isinstance(choice, ToolChoice):
        disable_parallel = choice.disable_parallel_tool_use
        if choice.mode == "auto":
            result: dict[str, Any] = {"type": "auto"}
        elif choice.mode == "none":
            result = {"type": "none"}
        elif choice.mode == "required":
            result = {"type": "any"}
        else:  # mode == "tool"
            result = {"type": "tool", "name": choice.name}
        if disable_parallel:
            result["disable_parallel_tool_use"] = True
        return result
    if isinstance(choice, str):
        s = choice.lower()
        if s == "auto":
            return {"type": "auto"}
        if s == "none":
            return {"type": "none"}
        if s == "required":
            return {"type": "any"}
        # Treat as a tool name (string form).
        return {"type": "tool", "name": choice}
    if isinstance(choice, dict):
        return dict(choice)
    # Per-call input validation (parity with the openai/gemini
    # converters).
    raise LLMKitRequestError(
        f"tool_choice must be ToolChoice, str, or dict; got {type(choice).__name__}"
    )


def _block_to_anthropic(block: Any) -> dict[str, Any]:
    """Convert a single content block to an Anthropic content block."""

    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageBlock):
        b64 = base64.b64encode(block.data).decode("ascii")
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": block.media_type,
                "data": b64,
            },
        }
    if isinstance(block, ToolUseBlock):
        # Assistant's tool invocation. Anthropic's wire shape
        # carries the parsed input directly (not a JSON string).
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": block.input,
        }
    # Per-call input validation.
    raise LLMKitRequestError(
        f"Unsupported content block: {type(block).__name__}"
    )


def _messages_to_anthropic(
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split canonical messages into (system, [turn, ...]).

    Anthropic takes the system prompt as a top-level field, not as a
    message in the ``messages`` list. We hoist the first system
    message out; subsequent system messages concatenate into that
    same top-level field joined by newlines (rare; most callers
    send one).

    Tool-result messages (Role.TOOL) are translated to Anthropic's
    user-message-with-tool_result blocks. Anthropic's protocol
    embeds tool results inside a user turn, not as a separate
    message role.
    """

    system_text: str | None = None
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == Role.SYSTEM:
            # Concatenate system messages; most callers send one.
            # Anthropic's API accepts ONLY text system prompts: a
            # non-text block here is a caller error that must fail
            # loud, not be silently dropped -- dropping it would be
            # silent data loss violating the fail-loud contract.
            if isinstance(m.content, str):
                text = m.content
            else:
                # Validate + collect in one pass so mypy carries the
                # TextBlock narrowing into the join (a second iteration
                # over m.content in a comprehension would re-widen to the
                # union and trip union-attr).
                parts: list[str] = []
                for b in m.content:
                    if not isinstance(b, TextBlock):
                        raise LLMKitRequestError(
                            "Role.SYSTEM message content must be a "
                            "str or a list of TextBlock (Anthropic "
                            "accepts text system prompts only); got "
                            f"{type(b).__name__}"
                        )
                    parts.append(b.text)
                text = "\n".join(parts)
            system_text = (
                text if system_text is None else f"{system_text}\n{text}"
            )
            continue
        if m.role == Role.TOOL:
            # Tool results live in a user message whose content is
            # a list of ``tool_result`` blocks.
            if not isinstance(m.content, list):
                raise LLMKitRequestError(
                    "Role.TOOL messages must have a list of "
                    "ToolResultBlock as content"
                )
            tool_result_blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": b.tool_call_id,
                    "content": b.content,
                    **({"is_error": True} if b.is_error else {}),
                }
                for b in m.content
                if isinstance(b, ToolResultBlock)
            ]
            out.append({"role": "user", "content": tool_result_blocks})
            continue
        if isinstance(m.content, str):
            content = [{"type": "text", "text": m.content}]
        else:
            content = [_block_to_anthropic(b) for b in m.content]
            # THE EMPTY-TEXT LAW: an assistant
            # turn carrying tool_use blocks must never ride a
            # zero-length text block -- Anthropic 400s 'text content
            # blocks must be non-empty' AND BRICKS EVERY SUBSEQUENT
            # CALL on the session (route-only: the text-only turn's
            # own empty content passes the API; OpenAI/Ollama accept
            # empty text everywhere). Whitespace passes, real prose
            # passes; only the zero-length beside tool_use bricks.
            # The strip is BESIDE-TOOL-USE scoped, never a blanket
            # rewrite. (The consumer side went honest first -- no
            # fabricated guard text since the structured-turn flip --
            # so this shape can only arrive from a provider echo or
            # a host bug; the fail-safe costs nothing.)
            if m.role == Role.ASSISTANT and \
                    any(b.get("type") == "tool_use" for b in content):
                _stripped = [b for b in content
                             if not (b.get("type") == "text"
                                     and b.get("text") == "")]
                if len(_stripped) != len(content):
                    # The log is the trace: the strip can only reflect
                    # a provider echo or a host bug (the consumer side
                    # refuses empty content).
                    _log.warning(
                        "anthropic translate: stripped %d empty text "
                        "block(s) beside tool_use in one assistant "
                        "turn (a provider echo or host bug; content "
                        "stays honest)", len(content) - len(_stripped),
                    )
                    content = _stripped
        out.append({"role": m.role.value, "content": content})
    return system_text, out


def _thinking_budget_fields(
    thinking: Any, model: str, effort_cfg: dict[str, Any] | None,
    source: str, options_face: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    """Validate a thinking wire shape and return (budget_floor, effort_cfg).

    One home for the shape and budget gates both thinking spellings
    ride: a non-dict shape refuses ``LLMKitRequestError`` labeled with
    its source; an ``enabled`` block without ``budget_tokens`` or with
    a non-positive non-integer one refuses typed per face -- the
    caller's hand-set options spell a bad per-call option value
    (``LLMKitRequestError``, the library's Request-vs-Configuration
    taxonomy), a resolver row spells a setup-grade row defect
    (``LLMKitConfigurationError``). ``options_face`` names the calling
    surface; ``source`` still names the wire home. Any other dict type
    rides ungated (adaptive/effort blocks carry no budget). The budget
    drives a wire-visible ``max_tokens`` lift, which is why both
    spellings take the same gates. ``effort_cfg`` stays the reasoning
    path's output_config (None on the options spelling).
    """
    if thinking is None:
        return 0, effort_cfg
    if not isinstance(thinking, dict):
        raise LLMKitRequestError(
            f"the thinking wire shape on {source} must be a dict; got "
            f"{type(thinking).__name__}")
    if thinking.get("type") != "enabled":
        return 0, effort_cfg
    _bad_budget = LLMKitRequestError if options_face else LLMKitConfigurationError
    try:
        _budget = thinking["budget_tokens"]
    except KeyError as e:
        raise _bad_budget(
            f"anthropic thinking block on {source} is type \"enabled\" "
            f"but omits budget_tokens; {model!r} rides it with a "
            "lifted max_tokens (budget_tokens is required)"
        ) from e
    if isinstance(_budget, bool) or not isinstance(_budget, int) or _budget <= 0:
        raise _bad_budget(
            f"anthropic thinking budget_tokens on {source} must be a "
            f"positive whole number; got {_budget!r}")
    return _budget, effort_cfg


def _build_chat_payload(
    model: str,
    messages: list[Message],
    *,
    stream: bool = False,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | ResponseSchema | None = None,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
) -> dict[str, Any]:
    """Build the Anthropic ``/v1/messages`` request payload.

    Shared by complete, complete_stream, acomplete, and
    acomplete_stream.  Encapsulates:
    - Message conversion via _messages_to_anthropic (system hoist + turns).
    - format_schema routing:
      - strict + model supports structured output ->
        ``output_config.format`` (native enforcement; no nudge).
      - strict + model lacks the capability ->
        ``LLMKitConfigurationError`` (model gate, fail closed).
      - non-strict -> system-prompt nudge (best-effort).
    - options handling (max_tokens default, sampling params).
    - tools -> Anthropic tool shape (name, description, input_schema).
    - tool_choice -> _tool_choice_to_anthropic translation.
    - stream flag (set only when stream=True).
    """
    system, turns = _messages_to_anthropic(messages)
    if not turns:
        # Per-call input validation.
        raise LLMKitRequestError(
            "Anthropic requires at least one non-system message"
        )

    # format_schema: strict -> native output_config.format
    # (model-gated); non-strict -> system-prompt nudge.
    output_config: dict[str, Any] | None = None
    _strict, _fname, _fbody = canonicalize_format_schema(format_schema)
    if _fbody is not None:
        if _strict:
            _check_structured_output_support(model, model_info)
            output_config = _format_schema_to_output_config(format_schema)
        else:
            nudge = _format_schema_nudge(format_schema)
            if nudge is not None:
                system = nudge if system is None else f"{system}\n\n{nudge}"

    # Option types are the adapter's business: fail loud on a
    # non-numeric value for a known numeric knob, before the merge --
    # never a raw 400 from the server.
    validate_option_types("anthropic", options)
    opts = dict(options or {})
    # The request's own fields come from the first-class arguments; an options
    # key that names one would silently replace it. tools / tool_choice are
    # first-class arguments too; riding in options they would bypass Tool
    # validation and the tool_choice translation.
    for _reserved in _RESERVED_REQUEST_FIELDS:
        if _reserved in opts:
            raise LLMKitRequestError(
                f"options[{_reserved!r}] is reserved: pass it through the "
                f"first-class argument, not options"
            )
    # First-class parameters override options.
    if seed is not None:
        opts.pop("seed", None)
    else:
        # No first-class seed, but a seed smuggled in via options is still a
        # seed -- Anthropic rejects it identically, so promote it here and
        # let the uniform check below fire (the options-path must not slip
        # past the LLMKitNotSupportedError check).
        seed = opts.pop("seed", None)
    if stop is not None:
        # A caller-supplied options twin of a named argument is a
        # conflict (two sources for one wire field): refuse loud,
        # the same law the reasoning/thinking pair below enforces.
        if opts.get("stop") is not None or opts.get("stop_sequences") is not None:
            raise LLMKitRequestError(
                "pass stop= OR options['stop']/options['stop_sequences'], "
                "not both (two sources for one wire field)"
            )
        opts.pop("stop", None)
        opts.pop("stop_sequences", None)
    else:
        # Anthropic's wire key is stop_sequences; a canonical 'stop' in
        # options maps to it. Both options twins at once is the same
        # two-sources conflict the named-argument branch refuses above.
        _stop_opt = opts.pop("stop", None)
        if _stop_opt is not None and opts.get("stop_sequences") is not None:
            raise LLMKitRequestError(
                "pass options['stop'] OR options['stop_sequences'], "
                "not both (two sources for one wire field)"
            )
        if _stop_opt is not None:
            opts["stop_sequences"] = _stop_opt
    # Extract `thinking` — it's a top-level API field, not an option.
    # A non-dict wire shape rides through the pop here and is refused
    # below on the resolver path; on the options path the resolver never
    # runs, so the shape is validated before it reaches the payload.
    thinking = opts.pop("thinking", None)
    effort_cfg: dict[str, Any] | None = None
    budget_floor = 0
    if reasoning is not None:
        if thinking is not None:
            raise LLMKitRequestError(
                "pass reasoning= OR options['thinking'], not both "
                "(spec 110 v2)"
            )
        resolved = resolve_reasoning("anthropic", model, reasoning, model_info)
        if resolved is None:
            raise LLMKitRequestError(
                f"reasoning={reasoning!r} resolves empty for {model!r}; "
                "the payload cannot encode an unresolved level (fail "
                "loud, never a naked assert)"
            )
        if resolved.warning:
            _log.warning(resolved.warning)
        thinking = resolved.native.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") in _THINKING_DISPLAYED_TYPES:
            # Adaptive thinking returns EMPTY thinking blocks unless
            # display is "summarized" (the API's display contract).
            thinking = {**thinking, "display": _THINKING_DISPLAY_SUMMARIZED}
        effort_cfg = resolved.native.get("output_config")
        budget_floor, effort_cfg = _thinking_budget_fields(
            thinking, model, effort_cfg, "resolver row")
    else:
        # An options-spelled thinking takes the same shape gates the
        # resolver-resolved spelling does, but its face is the
        # caller's hand: a bad budget there is a per-call option
        # value (LLMKitRequestError, not a configuration failure).
        budget_floor, effort_cfg = _thinking_budget_fields(
            thinking, model, effort_cfg, "options['thinking']",
            options_face=True)
    if budget_floor:
        # The API requires max_tokens > budget_tokens and refuses a max_tokens above the model's
        # output limit (HTTP 400, live-proven). A caller-set max_tokens at or below the budget is
        # refused loud; an unset one is lifted to budget + the default cap, clamped to the limit.
        # The caller's row carries the limit when it does; the bundle
        # resolves only when it doesn't (model_info is already in
        # hand from the template).
        _row = (
            model_info
            if model_info is not None
            and model_info.max_output_tokens is not None
            else resolve("anthropic", model)
        )
        out_limit = _row.max_output_tokens if _row is not None else None
        if out_limit is not None and budget_floor >= out_limit:
            raise LLMKitConfigurationError(
                f"thinking budget {budget_floor} leaves no room under the {model} output limit "
                f"{out_limit}"
            )
        caller_max = opts.get("max_tokens")
        if caller_max is not None and caller_max <= budget_floor:
            raise LLMKitRequestError(
                f"max_tokens {caller_max} must exceed the thinking budget "
                f"{budget_floor}"
            )
        if caller_max is None:
            total = budget_floor + (
                output_cap if output_cap is not None else _default_max_tokens(model))
            opts["max_tokens"] = min(total, out_limit) if out_limit is not None else total
    # Data-driven default (see _default_max_tokens). Anthropic
    # requires the field on every request; unknown models fall back to
    # the bundled default cap resolved by default_output_cap. A
    # caller-set options['max_tokens'] survives it (the cross-provider
    # replace law -- the responses builder pins the caller's value over
    # the engine cap); output_cap lands only when no caller value rides.
    opts.setdefault("max_tokens", output_cap if output_cap is not None else _default_max_tokens(model))

    payload: dict[str, Any] = {
        "model": model,
        "messages": turns,
        **opts,
    }
    if thinking is not None:
        payload["thinking"] = thinking
    if stream:
        payload["stream"] = True
    if system is not None:
        payload["system"] = system
    if output_config is not None:
        # The converter returns {"output_config": {...}} -- merge the
        # inner field (keeps the helper reusable outside payloads).
        payload["output_config"] = output_config["output_config"]
    if effort_cfg:
        # effort rides beside (never over) a structured-output format
        payload.setdefault("output_config", {}).update(effort_cfg)
    if tools:
        # Anthropic's tool shape: list[Any] of
        # {"name", "description", "input_schema"}. The canonical
        # ``Tool`` dataclass already has those three fields, so
        # we pass them through with a key rename
        # (parameters -> input_schema). The
        # ``eager_input_streaming`` flag is passed through
        # verbatim when set (``provider_options`` is the only
        # path to it).
        payload["tools"] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
                **(
                    {"eager_input_streaming": True}
                    if t.provider_options and t.provider_options.get("eager_input_streaming")
                    else {}
                ),
            }
            for t in tools
        ]
    if tool_choice is not None:
        payload["tool_choice"] = _tool_choice_to_anthropic(tool_choice)
    # Stop sequences: Anthropic uses top-level `stop_sequences`.
    if stop is not None:
        payload["stop_sequences"] = stop
    # Seed: Anthropic does not support deterministic sampling.
    if seed is not None:
        raise LLMKitNotSupportedError(
            provider="anthropic",
            capability="seed (deterministic sampling)",
            hint="Anthropic does not support deterministic sampling; use openai/ or ollama/ models for reproducible output.",
        )
    return payload


