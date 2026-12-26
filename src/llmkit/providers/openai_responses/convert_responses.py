"""OpenAI Responses wire: request translation (spec 116).

Owns the payload builder and the typed-items walker that converts our
canonical ``Message`` list into Responses ``input`` items. Everything
wire-neutral (transport, retry, caps, usage recording, the error
taxonomy, the orchestration templates) rides the shared homes; this
module owns only what the Responses contract differs on:

- input items: messages become items (role text rides plain string
  content; user image blocks ride the typed parts face; an assistant
  tool-use turn splits into ``function_call`` items; Role.TOOL
  messages become ``function_call_output`` items linked by ``call_id``
  -- the linking key the Responses wire owns);
- tools ride the FLAT function shape ({"type": "function", "name",
  "description", "parameters"} -- no chat-wire envelope);
- tool_choice rides auto/none/required verbatim and a FLAT
  named-function dict;
- reasoning rides the envelope {"reasoning": {"effort": ...}} (the
  ladder resolves the effort; the envelope differs from the chat
  wire's top-level knob);
- structured output rides text.format;
- state faces (previous_response_id, store, include, instructions,
  truncation, metadata, ...) pass through the options allowlist
  verbatim;
- stop and seed refuse typed: the Responses wire carries neither.
"""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

from llmkit.diagnostics import log_warning
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitRequestError,
)
from llmkit.messages import ImageBlock, TextBlock, ToolResultBlock, ToolUseBlock
from llmkit.types import Tool, ToolChoice

if TYPE_CHECKING:
    from llmkit.messages import Message
    from llmkit.types import ResponseSchema

# The options allowlist: knobs the Responses wire accepts; everything
# else refuses typed (the fail-closed options law, one face per wire).
# State and passthrough faces ride through verbatim.
_OPTIONS_ALLOWED = frozenset({
    "temperature", "top_p",
    "max_tokens", "max_completion_tokens", "max_output_tokens",
    "previous_response_id", "store", "include", "instructions",
    "text", "parallel_tool_calls", "truncation",
    "prompt_cache_key", "user", "service_tier", "safety_identifier",
    "metadata", "verbosity",
})
# Chat-wire token-cap names that map onto the Responses face.
_MAX_TOKEN_KEYS = ("max_tokens", "max_completion_tokens")


def _refuse_chat_only(seed: Any, stop: Any) -> None:
    """The typed door for the two chat-wire knobs the Responses wire
    carries not (the SDK's create() declares neither on the wire): the
    caller routes the request through the chat-wire provider or drops
    the knob -- never a silent drop."""
    if seed is not None:
        raise LLMKitRequestError(
            "the Responses wire carries no seed (the chat-wire provider "
            "does); drop it or route openai/<model>")
    if stop is not None:
        raise LLMKitRequestError(
            "the Responses wire carries no stop sequences (the chat-wire "
            "provider does); drop it or route openai/<model>")


def _tool_to_responses(t: Any) -> dict[str, Any]:
    """One tool in the Responses flat function shape. The validation
    arm mirrors the chat builder's tool door: Tool or a dict with a
    non-empty str name and a dict parameters."""
    if isinstance(t, Tool):
        return {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }
    if isinstance(t, dict):
        if not isinstance(t.get("name"), str) or not t["name"]:
            raise LLMKitRequestError(
                f"Responses: tools item dict needs a non-empty 'name'; "
                f"got {t.get('name')!r}")
        if not isinstance(t.get("parameters"), dict):
            raise LLMKitRequestError(
                f"Responses: tools[{t.get('name')!r}] needs a "
                f"'parameters' dict")
        out = {"type": "function", "name": t["name"],
               "parameters": t["parameters"]}
        if t.get("description") is not None:
            out["description"] = t["description"]
        return out
    raise LLMKitRequestError(
        f"Responses: tools items must be Tool or dict; got "
        f"{type(t).__name__}")


def _tool_choice_to_responses(choice: Any) -> str | dict[str, Any]:
    """ToolChoice (or str/dict) to the Responses shape: the modes ride
    verbatim; a named function is the FLAT dict ({"type": "function",
    "name": ...}) -- the chat wire's nested envelope does not ride."""
    if isinstance(choice, ToolChoice):
        if choice.mode == "auto":
            return "auto"
        if choice.mode == "none":
            return "none"
        if choice.mode == "required":
            return "required"
        return {"type": "function", "name": choice.name}
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        return dict(choice)
    raise LLMKitRequestError(
        f"tool_choice must be ToolChoice, str, or dict; got "
        f"{type(choice).__name__}")


def _block_to_input_part(block: Any) -> dict[str, Any]:
    """One content block to a Responses input content part: TextBlock
    rides an input_text part; ImageBlock rides the chat walker's
    base64 data-url face on input_image."""
    if isinstance(block, TextBlock):
        return {"type": "input_text", "text": block.text}
    if isinstance(block, ImageBlock):
        b64 = base64.b64encode(block.data).decode("ascii")
        return {"type": "input_image",
                "image_url": f"data:{block.media_type};base64,{b64}"}
    raise LLMKitRequestError(
        f"Unsupported content block: {type(block).__name__}")


def _messages_to_responses_input(messages: list["Message"]) -> list[dict[str, Any]]:
    """Canonical Message list to Responses typed input items.

    Plain-text messages ride string content (the wire accepts both
    faces; the string one keeps histories compact); a user image
    requires the typed parts face. An assistant tool-use turn emits
    its prose first (a plain assistant item), then the function_call
    items in block order -- the replay shape the wire's multi-turn
    contract matches. Role.TOOL messages become function_call_output
    items; their tool_call_id maps onto the wire's call_id."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role.value == "tool":
            if not isinstance(m.content, list):
                raise LLMKitRequestError(
                    "Role.TOOL messages must have a list of "
                    "ToolResultBlock as content")
            for b in m.content:
                if not isinstance(b, ToolResultBlock):
                    raise LLMKitRequestError(
                        f"Role.TOOL message contains a "
                        f"{type(b).__name__}; expected ToolResultBlock.")
                if not isinstance(b.content, str):
                    raise LLMKitRequestError(
                        "ToolResultBlock.content must be a string "
                        "(JSON-serialise structured results); got "
                        f"{type(b.content).__name__}")
                out.append({
                    "type": "function_call_output",
                    "call_id": b.tool_call_id,
                    "output": b.content,
                })
            continue
        if isinstance(m.content, str):
            out.append({"role": m.role.value, "content": m.content})
            continue
        if m.content is None or not isinstance(m.content, list):
            raise LLMKitRequestError(
                f"non-list message content "
                f"({type(m.content).__name__}) is not a typed input face")
        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        for b in m.content:
            if isinstance(b, TextBlock):
                text_parts.append(b.text)
            elif isinstance(b, ImageBlock):
                image_parts.append(_block_to_input_part(b))
            elif isinstance(b, ToolUseBlock):
                calls.append({
                    "type": "function_call",
                    "call_id": b.id,
                    "name": b.name,
                    "arguments": json.dumps(b.input),
                })
            else:
                raise LLMKitRequestError(
                    f"Unsupported content block: {type(b).__name__}")
        if not (text_parts or image_parts or calls):
            raise LLMKitRequestError(
                "a message's block list is empty; nothing to send")
        if calls:
            if image_parts:
                raise LLMKitRequestError(
                    "an assistant tool-use turn carrying image parts is "
                    "not a replay shape the Responses wire defines")
            if text_parts:
                out.append({"role": m.role.value,
                            "content": " ".join(text_parts)})
            out.extend(calls)
        elif image_parts:
            if m.role.value == "assistant":
                raise LLMKitRequestError(
                    "an assistant turn carrying image parts is not an "
                    "input face the Responses wire accepts")
            parts = [{"type": "input_text", "text": t} for t in text_parts]
            parts.extend(image_parts)
            out.append({"role": m.role.value, "content": parts})
        elif text_parts:
            out.append({"role": m.role.value,
                        "content": " ".join(text_parts)})
    return out


def _format_schema_to_text_format(
    format_schema: dict[str, Any] | "ResponseSchema" | None,
) -> dict[str, Any] | None:
    """Canonical schema to the Responses ``text.format`` value.

    The Chat wire wraps the strict schema in a ``json_schema`` slot;
    Responses carries the shape flat. A ResponseSchema rides
    json_schema (strict or not -- both the wire accepts); a plain dict
    rides the non-strict json_object form."""
    if format_schema is None:
        return None
    from llmkit.types_schema import canonicalize_format_schema
    strict, name, schema_body = canonicalize_format_schema(format_schema)
    if schema_body is None:
        return None
    if isinstance(format_schema, dict):
        # The honest warn rides one face: a schema body provided
        # under json_object mode is not enforced (the chat wire's
        # wording AND firing condition -- a falsy body stays silent,
        # one warn both openai wires genuinely share).
        if format_schema:
            log_warning(
                "Responses json_object mode does not enforce the schema "
                "body; use ResponseSchema(name=..., schema=..., "
                "strict=True) for strict JSON-schema enforcement."
            )
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "name": name,
        "schema": schema_body,
        "strict": strict,
    }


def _route_minimum_floor() -> int | None:
    """This route's declared minimum output cap, or None.

    The bundled ``minimum_output_cap`` row is keyed by wire-provider
    route; the alias chain (``get_lookup`` resolves the wire key to
    its bundle provider) hands this module the OpenAI bundle, read at
    this module's spelling. A route with no declared spelling reads
    None -- the grace never invents a limit -- and a broken bundle
    read degrades to None here with a warn: the shared-era alias
    means this catch pre-empts the lookup's own fail-loud door, so
    the degrade says why it happened instead of staying silent.
    """
    try:
        from llmkit.model_info import get_lookup

        row = get_lookup("openai-responses").minimum_output_cap()
    except LLMKitConfigurationError as exc:
        log_warning(
            "Responses wire: the minimum-output-floor read degraded "
            f"to no-floor: {exc} (a broken bundle never clamps)"
        )
        return None
    if not row:
        return None
    return row.get("openai-responses")


def _build_responses_payload(
    model: str,
    messages: list["Message"],
    *,
    options: dict[str, Any] | None = None,
    stream: bool = False,
    format_schema: dict[str, Any] | "ResponseSchema" | None = None,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: Any = None,
) -> dict[str, Any]:
    """Build the OpenAI ``/v1/responses`` request payload.

    Signature mirrors the orchestration template's build_payload
    contract (model, messages, the first-class kwargs) so the shared
    ``aop_complete`` drives it unchanged. State faces ride the options
    allowlist passthrough; the typed refusals ride at the top."""
    _refuse_chat_only(seed, stop)

    if options is not None and not isinstance(options, dict):
        # A non-dict options value (a str raises ValueError, an int
        # raises TypeError, a pair-list silently mimics a dict) is
        # caller error: refused typed at the door, never a raw
        # escape and never a silently-accepted shape. The message
        # names the dict face it tests (a Mapping that is not a dict
        # subclasses is not accepted -- one home, one tested face).
        raise LLMKitRequestError(
            f"Responses wire: options must be a dict; "
            f"got {type(options).__name__}")
    opts = dict(options) if options else {}
    unknown = sorted(set(opts) - _OPTIONS_ALLOWED)
    if unknown:
        raise LLMKitRequestError(
            f"Responses wire: unsupported option(s): {', '.join(unknown)}")
    # The numerics the wire reads as floats: a bool would ride the
    # numeric slot (bool is an int subclass) and a string would ride
    # raw -- both refuse typed before any payload build.
    for key in ("temperature", "top_p"):
        val = opts.get(key)
        if val is not None and (
                isinstance(val, bool) or not isinstance(val, (int, float))):
            raise LLMKitRequestError(
                f"Responses wire: '{key}' must be a number; "
                f"got {type(val).__name__}")
    # The chat-wire token-cap faces map onto the one Responses face;
    # passing two is the ambiguous-face refusal.
    given = [k for k in _MAX_TOKEN_KEYS if k in opts]
    if len(given) > 1:
        raise LLMKitRequestError(
            f"Responses wire: pass exactly one of "
            f"{', '.join(_MAX_TOKEN_KEYS)}; got {', '.join(given)}")
    if given:
        if "max_output_tokens" in opts:
            raise LLMKitRequestError(
                "Responses wire: pass exactly one output-token face "
                "(the native max_output_tokens or one chat face)")
        opts["max_output_tokens"] = opts.pop(given[0])
    # One output-cap law across both openai wires: a caller-declared
    # max REPLACES the library's resolved cap; output_cap (the
    # library's resolved default) fills the slot only when the
    # caller declared no max of their own.
    if output_cap is not None and "max_output_tokens" not in opts:
        opts["max_output_tokens"] = output_cap
    # The route's declared minimum output floor (the bundle's
    # minimum_output_cap row, read through the alias chain).
    # Clamp-up-only: a caller ask below the floor rises to it (a tiny
    # ask is a probe artifact, not a budget judgment); an ask at or
    # above rides untouched -- the floor is a wire fact, the ask is
    # the caller's own ceiling (never clamped down). A non-int value
    # is not this grace's face (the wire reports it); a route with no
    # declared floor never clamps.
    floor = _route_minimum_floor()
    if floor is not None:
        asked = opts.get("max_output_tokens")
        if (
            isinstance(asked, int)
            and not isinstance(asked, bool)
            and asked < floor
        ):
            log_warning(
                "Responses wire: max_output_tokens lifted to the "
                f"provider floor {floor} (asked {asked})"
            )
            opts["max_output_tokens"] = floor

    payload: dict[str, Any] = {
        "model": model,
        "input": _messages_to_responses_input(messages),
    }
    payload.update(opts)

    text_val = payload.get("text")
    if text_val is not None and not isinstance(text_val, dict):
        raise LLMKitRequestError(
            f"Responses wire: the 'text' option must be a dict; "
            f"got {type(text_val).__name__}")
    tf = _format_schema_to_text_format(format_schema)
    if tf is not None:
        if text_val is not None and "format" in text_val:
            raise LLMKitRequestError(
                "Responses wire: format_schema (text.format) passed "
                "beside an options 'text' face; one home per wire")
        payload["text"] = {**(text_val or {}), "format": tf}

    if tools:
        payload["tools"] = [_tool_to_responses(t) for t in tools]
    if tool_choice is not None:
        payload["tool_choice"] = _tool_choice_to_responses(tool_choice)
        if isinstance(tool_choice, ToolChoice) \
                and tool_choice.disable_parallel_tool_use:
            if "parallel_tool_calls" in payload:
                raise LLMKitRequestError(
                    "Responses wire: parallel_tool_calls passed in options "
                    "beside a disable_parallel_tool_use tool_choice; one "
                    "face per wire")
            payload["parallel_tool_calls"] = False

    if reasoning is not None:
        from llmkit.reasoning import resolve_reasoning
        resolved = resolve_reasoning("openai-responses", model, reasoning,
                                     model_info)
        if resolved is not None:
            native = resolved.native or {}
            if "reasoning_effort" in native:
                # The ladder's chat native rides the reasoning_effort
                # knob; Responses carries the same knob inside the
                # reasoning envelope.
                payload["reasoning"] = {"effort": native["reasoning_effort"]}
            else:
                # The dict layer's native passthrough rides verbatim.
                payload.update(native)
    if stream:
        # The pinned SSE request face: stream=True on the wire.
        payload["stream"] = True
    return payload
