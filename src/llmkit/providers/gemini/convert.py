"""Gemini request side: message, tool-choice, tool and generation-config translation plus the chat and embed payload builders. Pure functions, no transport.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

import base64
import logging
from typing import Any

from llmkit.option_types import validate_option_types
from llmkit.errors import LLMKitNotSupportedError, LLMKitRequestError
from llmkit.messages import AudioBlock, ImageBlock, Message, Role, TextBlock, ToolResultBlock, ToolUseBlock
from llmkit.output_cap import default_output_cap, output_cap_for
from llmkit.reasoning import resolve_reasoning
from llmkit.types import ResponseSchema, Tool, ToolChoice
from llmkit.types import canonicalize_format_schema


_log = logging.getLogger("llmkit.providers.gemini")

#: Gemini 3's per-part thinking signature -- the wire key the API uses
#: beside functionCall parts (request and response); it must be echoed
#: back on the next turn.
_THOUGHT_SIGNATURE_KEY = "thoughtSignature"


# ---------------------------------------------------------------------------
# Message translation
# ---------------------------------------------------------------------------

_ROLE_MAP: dict[Role, str] = {
    Role.USER: "user",
    Role.ASSISTANT: "model",
    # SYSTEM is handled separately via systemInstruction.
    # Role.TOOL maps to "user", not the literal
    # "tool" string. Gemini's
    # contents API only accepts "user" and "model" roles; a
    # tool-result message carries functionResponse parts, which
    # belong in a "user" turn. Sending role="tool" made Gemini
    # reject the request.
    Role.TOOL: "user",
}


def _part_provider_data(part: dict[str, Any]) -> dict[str, Any] | None:
    """The vendor data riding beside a functionCall part (Gemini 3's thoughtSignature), or None."""
    sig = part.get(_THOUGHT_SIGNATURE_KEY)
    return {_THOUGHT_SIGNATURE_KEY: sig} if sig else None


def _block_to_part(block: Any, tool_name_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert a single content block to a Gemini ``parts[]`` entry."""
    if isinstance(block, TextBlock):
        return {"text": block.text}
    if isinstance(block, ImageBlock):
        b64 = base64.b64encode(block.data).decode("ascii")
        return {
            "inlineData": {
                "mimeType": block.media_type,
                "data": b64,
            }
        }
    if isinstance(block, AudioBlock):
        b64 = base64.b64encode(block.data).decode("ascii")
        return {
            "inlineData": {
                "mimeType": block.media_type,
                "data": b64,
            }
        }
    if isinstance(block, ToolUseBlock):
        fc_part: dict[str, Any] = {
            "functionCall": {
                "id": block.id,
                "name": block.name,
                "args": block.input,
            }
        }
        # Gemini 3 refuses the next turn without the signature echoed beside the call.
        sig = (block.provider_data or {}).get(_THOUGHT_SIGNATURE_KEY)
        if sig:
            fc_part[_THOUGHT_SIGNATURE_KEY] = sig
        return fc_part
    if isinstance(block, ToolResultBlock):
        # Gemini requires a non-empty name in functionResponse.
        # Look up the tool name from the tool_use_id.
        #
        # An unmatched tool_call_id is a caller bug (a
        # ToolResultBlock with no preceding ToolUseBlock). Raise a
        # typed LLMKitError naming the missing id instead of a bare
        # ValueError -- consumers catching LLMKitError see it.
        _map = tool_name_map or {}
        tool_name = _map.get(block.tool_call_id)
        if tool_name is None:
            # Caller bug -- per-call input validation, so
            # LLMKitRequestError.
            raise LLMKitRequestError(
                f"Gemini: ToolResultBlock has tool_call_id="
                f"{block.tool_call_id!r} that does not match any "
                f"preceding ToolUseBlock; Gemini requires a valid "
                f"function name in functionResponse. Add the matching "
                f"ToolUseBlock (assistant message) before the result."
            )
        return {
            "functionResponse": {
                "id": block.tool_call_id,
                "name": tool_name,
                "response": {"result": block.content},
            }
        }
    raise LLMKitRequestError(f"Unsupported content block: {type(block).__name__}")


def _messages_to_gemini(
    messages: list[Message],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Split canonical messages into (systemInstruction, contents[]).

    Returns:
        (systemInstruction, contents) where systemInstruction is
        ``{"parts": [{"text": "..."}]}`` or None.
    """
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    # tool_use_id → tool_name for ToolResultBlock translation. The map
    # lives IN the walk: an assistant message registers its calls, and
    # a later ToolResultBlock reads the nearest preceding call of its
    # id (registration happens in message order, before consultation).
    # Filter by Role.ASSISTANT: per the API contract, ToolUseBlock only
    # appears in assistant messages; without the filter, a malformed
    # message with ToolUseBlock in another role would silently
    # populate the map.
    tool_name_map: dict[str, str] = {}
    for m in messages:
        if (
            m.role == Role.ASSISTANT
            and isinstance(m.content, list)
        ):
            turn_ids: set[str] = set()
            for b in m.content:
                if isinstance(b, ToolUseBlock):
                    # Duplicate tool_call_id validation: a caller bug
                    # that shares an ID within one turn would
                    # otherwise silently let the later one overwrite the
                    # earlier in the map, so a subsequent ToolResultBlock
                    # would resolve to the wrong tool name. Fail loud with
                    # a named ID instead. The boundary granularity is the
                    # turn (messages.py): cross-turn id reuse is legal.
                    if b.id in turn_ids:
                        # Same caller-bug class as the
                        # unmatched-id raise above.
                        raise LLMKitRequestError(
                            f"Duplicate tool_call_id {b.id!r} in messages; "
                            f"tool name resolution is ambiguous"
                        )
                    turn_ids.add(b.id)
                    tool_name_map[b.id] = b.name
        if m.role == Role.SYSTEM:
            if isinstance(m.content, str):
                system_parts.append(m.content)
            else:
                for b in m.content:
                    if isinstance(b, TextBlock):
                        system_parts.append(b.text)
                    else:
                        # Gemini's systemInstruction only accepts text parts.
                        # A non-text block here (image, tool_use, tool_result)
                        # cannot be represented -- fail loud instead of
                        # silently dropping it (fail-loud principle).
                        raise LLMKitRequestError(
                            f"Gemini system message contains a "
                            f"{type(b).__name__}; system messages accept "
                            f"text only. Move it to a user or assistant "
                            f"message."
                        )
            continue
        role = _ROLE_MAP.get(m.role, m.role.value)
        if isinstance(m.content, str):
            parts: list[dict[str, Any]] = [{"text": m.content}]
        else:
            parts = [_block_to_part(b, tool_name_map) for b in m.content]
        contents.append({"role": role, "parts": parts})

    system_instruction: dict[str, Any] | None = None
    if system_parts:
        system_instruction = {"parts": [{"text": "\n".join(system_parts)}]}
    return system_instruction, contents


# ---------------------------------------------------------------------------
# Tool translation
# ---------------------------------------------------------------------------

def _tool_choice_to_gemini(choice: Any) -> dict[str, Any]:
    """Translate ToolChoice (or str/dict) to Gemini's toolConfig."""
    if isinstance(choice, ToolChoice):
        # Gemini's functionCallingConfig has NO parallel-call
        # switch -- the flag cannot be expressed on this
        # wire. Silent ignore hides a caller's intent (parallel calls
        # WOULD fire); refuse loud instead (fail-loud principle, and
        # the parity law: the flag is honored or refused, never
        # dropped).
        if choice.disable_parallel_tool_use:
            raise LLMKitNotSupportedError(
                provider="gemini",
                capability="disable_parallel_tool_use",
                hint=("Gemini's toolConfig has no parallel-call switch; "
                      "restrict the forced function via mode='tool' "
                      "instead, or drop the flag"),
            )
        return _tool_choice_mode_config(choice.mode, choice.name)
    if isinstance(choice, str):
        s = choice.lower()
        if s in ("auto", "none", "required"):
            return _tool_choice_mode_config(s, None)
        # Treat as a tool name.
        if not choice.strip():
            # An empty/whitespace name is no name at all: it would reach
            # the wire as allowedFunctionNames:[""] -- refuse typed
            # beside the type gate's own law.
            raise LLMKitRequestError(
                "tool_choice: an empty tool name cannot ride as the "
                "forced-function choice"
            )
        return _tool_choice_mode_config("tool", choice)
    if isinstance(choice, dict):
        return dict(choice)
    raise LLMKitRequestError(
        f"tool_choice must be ToolChoice, str, or dict; got {type(choice).__name__}"
    )


def _tool_choice_mode_config(mode: str, name: str | None) -> dict[str, Any]:
    """The one mode -> wire-shape ladder for tool choice.

    AUTO / NONE / required map to Gemini's functionCallingConfig mode
    (required -> ANY); the tool mode forces the named function via
    ANY + allowedFunctionNames. Both ``_tool_choice_to_gemini``
    branches -- the ToolChoice instance and the str form -- normalize
    to ``(mode, name)`` and apply this single mapping; the ladder is
    written once.
    """
    if mode == "auto":
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if mode == "none":
        return {"functionCallingConfig": {"mode": "NONE"}}
    if mode == "required":
        return {"functionCallingConfig": {"mode": "ANY"}}
    # mode == "tool": force the named function.
    return {
        "functionCallingConfig": {
            "mode": "ANY",
            "allowedFunctionNames": [name],
        }
    }


# Gemini's tool-parameter schema is an OpenAPI SUBSET (the HTTP 400's
# own error-list keys). Two faces: boundary keys (additionalProperties
# and friends) are strip-on-the-way-through metadata whose loss cannot
# change the constraint; the semantic composition keys are refused
# typed -- stripping them would silently change what the schema means.
_GEMINI_TOOL_STRIP_KEYS = frozenset({
    "additionalProperties", "patternProperties",
    "$schema", "$ref", "definitions", "$defs",
    "unevaluatedProperties",
})
_GEMINI_TOOL_COMPOSITION_KEYS = frozenset({
    "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
    "dependentSchemas",
})

# Data-value keys are VALUES, not schemas: ``const``/``default``/
# ``examples`` carry literal data (examples may be a list of any
# shape) and ride verbatim -- walking them as schemas would refuse a
# legal schema for a composition-shaped default.
_GEMINI_DATA_VALUE_KEYS = frozenset({
    "const", "default", "examples",
})

# The schema walk is depth-bounded like the message payload walk
# (messages._non_string_keys): caller-supplied tool schemas arrive as
# raw dicts through _tools_to_gemini, and a cyclic or pathologically
# deep shape must refuse typed, never bare RecursionError.
_GEMINI_SCHEMA_WALK_MAX_DEPTH = 100


def _sanitize_gemini_schema(schema: Any, _depth: int = 0) -> Any:
    """THE OPENAPI-SUBSET SANITIZE: boundary-metadata keys
    (``additionalProperties`` -- OpenAI strict mode REQUIRES it, so
    every partner-bundle tool schema carries it -- beside
    ``patternProperties``/``$schema``/``$ref``/``definitions``/
    ``unevaluatedProperties``) strip recursively, dropped keys
    logged at DEBUG; the semantic composition keys
    (``allOf``/``anyOf``/``oneOf``/``not`` and the
    ``if``/``then``/``else`` trio) raise ``LLMKitRequestError`` --
    Gemini cannot express them and a stripped composition key
    silently changes what the schema means. Supported keys ride
    whole (type/properties/required/enum/items/format/description
    survive: the rich-shape pin). The ``properties`` value is a NAME
    map, not a schema object: its item KEYS are property names (a
    parameter named ``additionalProperties`` or ``oneOf`` rides the
    wire) and ride verbatim; each item's VALUE walks as a schema and
    faces the full strip/compose law. Data-value keys
    (``const``/``default``/``examples``) are VALUES, not schemas --
    they ride verbatim whatever their shape. The bound is unchanged:
    the name-map walk spends one depth step per property level."""
    if _depth > _GEMINI_SCHEMA_WALK_MAX_DEPTH:
        raise LLMKitRequestError(
            "tool schema exceeds the schema walk depth "
            f"({_GEMINI_SCHEMA_WALK_MAX_DEPTH}); it may be cyclic or "
            "pathologically deep"
        )
    if isinstance(schema, dict):
        composed = sorted(_GEMINI_TOOL_COMPOSITION_KEYS & schema.keys())
        if composed:
            raise LLMKitRequestError(
                "Gemini tool schema carries composition keys Gemini's "
                f"OpenAPI-subset parameters cannot express: {composed} "
                "(restructure with plain properties/enum)"
            )
        stripped = [k for k in schema if k in _GEMINI_TOOL_STRIP_KEYS]
        if stripped:
            _log.debug(
                "gemini tool schema sanitized: dropped unsupported keys "
                "%s (the OpenAPI subset refuses them)",
                sorted(stripped),
            )
        return {
            k: (
                # Data values ride verbatim (their shapes are not
                # schemas); the ``properties`` NAME map walks item
                # VALUES as schemas, item keys verbatim (names, not
                # schema keywords).
                v
                if k in _GEMINI_DATA_VALUE_KEYS
                else {
                    name: _sanitize_gemini_schema(item, _depth + 1)
                    for name, item in v.items()
                }
                if k == "properties" and isinstance(v, dict)
                else _sanitize_gemini_schema(v, _depth + 1)
            )
            for k, v in schema.items()
            if k not in _GEMINI_TOOL_STRIP_KEYS
        }
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(v, _depth + 1) for v in schema]
    return schema


def _tools_to_gemini(tools: list[Any]) -> dict[str, Any]:
    """Translate llmkit Tool list to Gemini's tools shape."""
    # Validate every tool item BEFORE attribute access: a dict or a
    # non-Tool object in the list refuses typed instead of escaping a
    # bare AttributeError from the builder below (the openai wire's
    # tool door, mirrored).
    for t in tools:
        if isinstance(t, Tool):
            continue
        if isinstance(t, dict):
            if not isinstance(t.get("name"), str) or not t["name"]:
                raise LLMKitRequestError(
                    f"Gemini: tools item dict needs a non-empty 'name'; "
                    f"got {t.get('name')!r}"
                )
            if not isinstance(t.get("parameters"), dict):
                raise LLMKitRequestError(
                    f"Gemini: tools[{t.get('name')!r}] needs a "
                    f"'parameters' dict"
                )
            continue
        raise LLMKitRequestError(
            f"Gemini: tools items must be Tool or dict; got "
            f"{type(t).__name__}"
        )
    function_declarations = [
        {
            # Tool items ride their attributes; dict items ride the
            # gated keys (a missing description lands as None on the
            # wire -- the caller's shape, the openai wire's same law).
            "name": t.name if isinstance(t, Tool) else t["name"],
            "description": (
                t.description if isinstance(t, Tool) else t.get("description")
            ),
            # The sanitize rides here: metadata keys strip
            # (logged), composition keys refuse typed (the
            # subset cannot express them)
            "parameters": _sanitize_gemini_schema(
                t.parameters if isinstance(t, Tool) else t["parameters"]
            ),
        }
        for t in tools
    ]
    return {"functionDeclarations": function_declarations}


# ---------------------------------------------------------------------------
# Options → generationConfig
# ---------------------------------------------------------------------------

# Maps llmkit option keys to Gemini generationConfig keys. seed maps
# straight through (generationConfig.seed). store and the two
# safetySettings spellings are valid options too -- they ride the
# payload builder outside this map, so the refusal message names
# them beside the map's keys.
_OPT_MAP: dict[str, str] = {
    "temperature": "temperature",
    "max_tokens": "maxOutputTokens",
    "top_p": "topP",
    "top_k": "topK",
    "stop": "stopSequences",
    "seed": "seed",
}


def _build_generation_config(
    options: dict[str, Any] | None,
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> dict[str, Any]:
    """Build Gemini generationConfig from options and format_schema."""
    gc: dict[str, Any] = {}
    if options:
        # Option types are the adapter's business:
        # fail loud on a non-numeric value for a known numeric knob.
        validate_option_types("gemini", options)
        for key, val in options.items():
            if key in _OPT_MAP:
                gc[_OPT_MAP[key]] = val
            elif key == "thinkingConfig":
                # thinkingConfig goes inside generationConfig.
                gc["thinkingConfig"] = val
            else:
                # Fail loud on an unknown option (mirrors OpenAI's
                # _validate_options). A silently dropped knob hides a
                # typo (e.g. "max_token" for "max_tokens"); the user
                # should know it was never sent. safety_settings is
                # not listed: both spellings are extracted by the
                # caller (_build_chat_payload) before options reach
                # this function.
                # The extracted-beside-the-map keys stay named: a
                # caller sending them must read them as valid,
                # never as refused by omission.
                supported = sorted(_OPT_MAP) + [
                    "thinkingConfig", "store", "safetySettings",
                    "safety_settings",
                ]
                raise LLMKitRequestError(
                    f"Gemini: unsupported option {key!r}. Supported options: "
                    f"{supported}"
                )
    if format_schema is not None:
        _strict, name, schema_body = canonicalize_format_schema(format_schema)
        gc["responseMimeType"] = "application/json"
        if schema_body is not None:
            # The OpenAPI-subset ``responseSchema`` field rejects
            # ``additionalProperties`` (HTTP 400, unknown field);
            # ``responseJsonSchema`` takes the JSON Schema as-is
            # (strict and non-strict alike -- no llmkit-side
            # additionalProperties injection on this wire). The
            # ResponseSchema name rides the body's ``title``
            # (added when absent, the caller's own wins) -- the
            # one lossless home the wire has for it.
            if name and isinstance(schema_body, dict) and "title" not in schema_body:
                schema_body = {**schema_body, "title": name}
            gc["responseJsonSchema"] = schema_body
    return gc


# ---------------------------------------------------------------------------
# Module-level functions
# ---------------------------------------------------------------------------


def _build_chat_payload(
    model: str,
    messages: list[Message],
    *,
    stream: bool = False,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | ResponseSchema | None = None,
    tools: list[Any] | None = None,
    tool_choice: ToolChoice | str | dict[str, Any] | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
) -> dict[str, Any]:
    """Build a Gemini ``generateContent`` (or ``streamGenerateContent``) request payload.

    Composition (in order):

    1. ``contents`` -- translated from ``messages`` via
       ``_messages_to_gemini``. The system message is split
       out into ``systemInstruction`` (a separate top-level
       field, not a content part). Raises
       :class:`LLMKitRequestError` if the caller passed only
       system messages.
    2. ``systemInstruction`` -- set when a system message is
       present.
    3. ``generationConfig`` -- built from ``options`` via
       ``_build_generation_config`` (handles ``format_schema``,
       temperature, top_p, etc.). First-class parameters
       ``seed`` and ``stop`` override anything passed in
       ``options``.
    4. ``tools`` -- caller-provided list. Google Search
       grounding tools (dicts carrying a ``googleSearch`` or
       ``googleSearchRetrieval`` key) are passed through
       verbatim; function declarations are wrapped via
       ``_tools_to_gemini``. Gemini's built-in code-execution tool (a
       dict carrying ``codeExecution``) passes through the same
       way. All kinds can coexist in one request.
    5. ``toolConfig`` -- set when ``tool_choice`` is provided
       (translated via ``_tool_choice_to_gemini``).
    6. ``safetySettings`` -- extracted from ``options`` under
       either ``safetySettings`` (camelCase, Gemini-native) or
       ``safety_settings`` (snake_case, Pythonic). The
       camelCase key wins when both are present.
    7. ``store`` -- passthrough from ``options``.

    ``options['timeout']`` is refused (validate_option_types): timeouts are set on the
    provider, never per call.

    The ``stream`` parameter is unused in the payload body
    (the same JSON shape serves both ``generateContent`` and
    ``streamGenerateContent``); it is accepted for parity with
    the public ``complete``/``complete_stream`` API.

    """
    system_instruction, contents = _messages_to_gemini(messages)
    if not contents:
        # Caller bug -- per-call input validation.
        raise LLMKitRequestError(
            "Gemini requires at least one non-system message"
        )

    # Extract top-level pass-through fields from options.
    opts = dict(options or {})
    # Both spellings pop ALWAYS: a snake-case leftover left behind
    # when camelCase won would reach _build_generation_config and
    # raise its unknown-key refusal as a mislead (camelCase takes
    # precedence, per the docstring).
    safety_settings = opts.pop("safetySettings", None)
    snake_safety = opts.pop("safety_settings", None)
    if safety_settings is None:
        safety_settings = snake_safety
    store = opts.pop("store", None)

    payload: dict[str, Any] = {"contents": contents}
    if system_instruction is not None:
        payload["systemInstruction"] = system_instruction

    gc = _build_generation_config(opts, format_schema)
    # Precedence: caller max_tokens > bundle > calculated > fallthrough (always sent).
    if "maxOutputTokens" not in gc:
        if output_cap is not None:
            gc["maxOutputTokens"] = output_cap
        elif model_info is not None:
            gc["maxOutputTokens"] = output_cap_for("gemini", model_info).tokens
        else:
            gc["maxOutputTokens"] = default_output_cap("gemini", model).tokens
    # The normalized level resolves to the native
    # thinkingConfig from the model's row; a bool is refused by the
    # resolver, and a caller-supplied options thinkingConfig conflicts.
    if reasoning is not None:
        if "thinkingConfig" in gc:
            raise LLMKitRequestError(
                "Gemini: pass either reasoning= or options['thinkingConfig'], "
                "not both"
            )
        _resolved = resolve_reasoning("gemini", model, reasoning, model_info)
        if _resolved is not None:
            gc.update(_resolved.native)
            # Thought parts only come back when includeThoughts is true.
            if isinstance(gc.get("thinkingConfig"), dict):
                gc["thinkingConfig"] = {**gc["thinkingConfig"], "includeThoughts": True}
    # First-class parameters override options.
    if seed is not None:
        gc["seed"] = seed
    if stop is not None:
        gc["stopSequences"] = stop
    if gc:
        payload["generationConfig"] = gc

    if tools:
        # Check for Google Search grounding tools (dicts with
        # "googleSearch" or "googleSearchRetrieval" keys). These are
        # passed through as-is in the tools array, alongside any
        # function declarations.
        tool_entries: list[dict[str, Any]] = []
        function_tools = []
        for t in tools:
            if isinstance(t, dict) and ("googleSearch" in t or "googleSearchRetrieval" in t):
                # Grounding tool — pass through as-is.
                tool_entries.append(t)
            elif isinstance(t, dict) and "codeExecution" in t:
                # Gemini's built-in code-execution tool rides its own
                # dict shape with no function declaration: passing it
                # to _tools_to_gemini reads .name on a bare dict.
                tool_entries.append(t)
            else:
                function_tools.append(t)
        if function_tools:
            tool_entries.append(_tools_to_gemini(function_tools))
        payload["tools"] = tool_entries
    if tool_choice is not None:
        payload["toolConfig"] = _tool_choice_to_gemini(tool_choice)
    if safety_settings is not None:
        payload["safetySettings"] = safety_settings
    if store is not None:
        payload["store"] = store

    return payload


def _build_embed_payload(model: str, texts: list[str]) -> dict[str, Any]:
    """Build Gemini batchEmbedContents request.

    Each request MUST carry its own ``model`` ("models/<id>");
    the API answers HTTP 400 "model is not specified" otherwise.
    """
    full = model if model.startswith("models/") else f"models/{model}"
    return {
        "requests": [
            {"model": full, "content": {"parts": [{"text": t}]}}
            for t in texts
        ]
    }
