"""Canonical message types.

A ``Message`` is the unit of conversation that crosses the
provider boundary. Providers translate to their native shape
(Anthropic content blocks, OpenAI messages, Ollama messages).

Two content shapes are supported:

* ``content: str``  -- single text part. The most common case.
* ``content: list[ContentBlock]``  -- multi-part. Use for vision
  (text + image), tool calling (assistant's tool_use blocks),
  or any structured input a provider supports. An empty
  ``TextBlock.text`` inside a list rides -- deliberate: Anthropic
  accepts an empty user text block; only the beside-tool-use face
  bricks the live API (the anthropic provider strips it).

Example::

    from llmkit import Message, Role, TextBlock, ImageBlock

    Message(Role.SYSTEM, "You are a careful analyst.")
    Message(Role.USER, "What is in this diagram?")
    Message(Role.USER, [
        TextBlock("What is in this diagram?"),
        ImageBlock(data=png_bytes, media_type="image/png"),
    ])
    Message(Role.ASSISTANT, [
        TextBlock("I'll check the weather for you."),
        ToolUseBlock(id="call_1", name="get_weather",
                     input={"city": "Paris"}),
    ])
    Message(Role.TOOL, [
        ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
    ])
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Union, Any, get_args
from collections.abc import Sequence as _AbcSequence

from llmkit.errors import LLMKitRequestError


class Role(str, Enum):
    """Canonical conversation role.

    ``TOOL`` is for tool-result messages: a tool message
    carries a list of ``ToolResultBlock`` as its content.
    """

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class TextBlock:
    """Plain text content block."""

    text: str


@dataclass
class ImageBlock:
    """Image content block, carried as raw bytes.

    Providers translate to their native image shape (Anthropic wants
    base64-encoded in a ``source`` block; Ollama wants base64 strings
    in the ``images`` field; OpenAI wants a data URL or remote URL).
    """

    data: bytes
    media_type: str = "image/png"


@dataclass
class ToolUseBlock:
    """An assistant's tool invocation.

    When the model decides to call a tool, the assistant message
    that carries the call(s) is a list of ``TextBlock`` (any
    accompanying prose) and one ``ToolUseBlock`` per call. The
    ``id`` matches the corresponding ``ToolResultBlock.tool_call_id``
    in the next tool message.
    """

    id: str
    name: str
    input: dict[str, Any]
    #: Vendor extension data echoed back to the provider (copy it from ``ToolCall.provider_data``).
    provider_data: dict[str, Any] | None = None


@dataclass
class ToolResultBlock:
    """The result of a single tool call.

    Carried in a ``Role.TOOL`` message; one block per executed
    call. ``tool_call_id`` matches the ``ToolUseBlock.id`` from
    the assistant's turn. ``content`` is a string (the caller
    serialises structured results to JSON before passing them in).
    ``is_error`` flags exceptions so providers that support it
    (Anthropic) can mark the result as an error.
    """

    tool_call_id: str
    content: str
    is_error: bool = False


ContentBlock = Union[TextBlock, ImageBlock, ToolUseBlock, ToolResultBlock]
# The runtime isinstance tuple is DERIVED from the Union, so adding a block type
# is one edit (the Union) and the boundary check cannot silently reject it.
_CONTENT_BLOCK_TYPES: tuple[type, ...] = get_args(ContentBlock)


_KEYS_WALK_MAX_DEPTH = 100


def _non_string_keys(obj: Any, _depth: int = 0) -> bool:
    """True when any dict in *obj* -- at any nesting depth -- carries
    a non-string key: json.dumps silently coerces nested keys to the
    string spelling on the wire and serializes tuples as arrays, so
    a top-level-only dict/list walk would let the wire payload
    differ from the caller's intent.

    Depth-bounded like the schema walk: a payload nested deeper
    than :data:`_KEYS_WALK_MAX_DEPTH` -- including a self-referential
    chain -- raises :class:`LLMKitRequestError` at the gate instead
    of surfacing bare RecursionError from the walk itself."""
    if _depth > _KEYS_WALK_MAX_DEPTH:
        raise LLMKitRequestError(
            "nested payload exceeds the string-key walk depth "
            f"({_KEYS_WALK_MAX_DEPTH}); it may be cyclic or "
            "pathologically deep"
        )
    if isinstance(obj, dict):
        if any(not isinstance(k, str) for k in obj):
            return True
        return any(_non_string_keys(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_non_string_keys(v, _depth + 1) for v in obj)
    return False


def _json_payload_raises(obj: Any, message: str) -> None:
    """Refuse a payload that cannot ride ``json.dumps`` -- a
    non-serializable leaf or, on pathologically deep (cyclic)
    nesting, an uncaught ``RecursionError`` -- as the caller's typed
    error. The one home for the boundary gate: the wire dumps tool
    parameters, tool-use input, and provider_data verbatim, so an
    unserializable leaf must fail here, not inside a provider's
    builder. The except pair catches unserializable leaves and
    NaN/Infinity (``allow_nan=False``); ``RecursionError`` catches
    the deep/cyclic face the pair misses (json.dumps lets it escape
    untyped)."""
    try:
        json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as e:
        raise LLMKitRequestError(f"{message} ({e})") from e


def _validate_content(
    content: Union[str, list[ContentBlock]],
    *,
    role: Role,
) -> Union[str, list[ContentBlock]]:
    """Validate content.

    ``Role.TOOL`` requires an explicit ``list[ToolResultBlock]``
    with real ``tool_call_id``s -- a bare string is refused, not
    coerced (a coerced string would force every provider into an
    O(n) history lookup to recover the real tool_call_id).

    Returns the content unchanged (no coercion). Called from
    :func:`validate_messages` (the API boundary); raises
    :class:`llmkit.errors.LLMKitRequestError` on invalid input
    (the typed error -- not bare ``ValueError``/``TypeError``).

    Validation rules:
    - str content is OK for every role *except* Role.TOOL.
    - Any role with an EMPTY string content -> LLMKitRequestError
      ("" serializes to content:""; providers refuse empty turns).
    - list content must be a list of ContentBlock instances.
    - Role.TOOL with str content -> LLMKitRequestError
      (pass ToolResultBlock).
    - Role.TOOL with an empty list -> LLMKitRequestError
      (must have ≥1 result).
    - Role.TOOL with a list -> every entry must be a ToolResultBlock.
    - ANY role with an empty list -> LLMKitRequestError
      (a non-tool message with [] would fail late at the provider,
      e.g. OpenAI content:null -> 400).
    - ToolResultBlock outside a Role.TOOL message, and ToolUseBlock
      outside a Role.ASSISTANT message -> LLMKitRequestError
      (the negative checks -- a mis-rolled tool block must fail at
      the boundary, not at the provider wire).
    """
    if isinstance(content, str):
        if role == Role.TOOL:
            raise LLMKitRequestError(
                "Role.TOOL messages must carry a list of ToolResultBlock "
                "with an explicit tool_call_id; a bare string is not "
                "coerced. Pass Message(Role.TOOL, "
                "[ToolResultBlock(tool_call_id=<matching ToolUseBlock id>, "
                "content=<str>)])."
            )
        if not content:
            # Chat-completion providers refuse empty turns: "" serializes to
            # content:"" -> provider 400. Fail at the boundary beside the
            # empty-list face below.
            raise LLMKitRequestError(
                f"Message with role {role.value}: "
                f"content may not be empty (\"\" or [] both fail; "
                f"providers refuse empty turns)"
            )
        return content
    if not isinstance(content, list):
        raise LLMKitRequestError(
            f"Message content must be str or list[ContentBlock], got {type(content).__name__}"
        )
    for i, block in enumerate(content):
        if not isinstance(block, _CONTENT_BLOCK_TYPES):
            raise LLMKitRequestError(
                f"Message content[{i}] is {type(block).__name__}; "
                f"expected TextBlock, ImageBlock, ToolUseBlock, or ToolResultBlock"
            )
        # Field-content check at the boundary. Providers
        # base64-encode ImageBlock.data directly (Ollama's converter does
        # ``b64encode(b.data)``), so a non-bytes ``data`` (e.g. ``None``
        # from a deserialized history) would crash with a raw
        # TypeError deep in a provider. Fail here, at the API boundary,
        # with the typed error, for every provider. One guarded branch:
        # the data check fires before the media_type check.
        if isinstance(block, ImageBlock):
            if not isinstance(block.data, bytes):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ImageBlock.data must be bytes "
                    f"(got {type(block.data).__name__})"
                )
            if not isinstance(block.media_type, str) or not block.media_type:
                raise LLMKitRequestError(
                    f"Message content[{i}]: ImageBlock.media_type must be a "
                    f"non-empty string (got {block.media_type!r})"
                )
        # The other blocks' FIELD types get the
        # same boundary check (the ImageBlock fields above were
        # already checked; TextBlock/ToolUseBlock/ToolResultBlock
        # fields reached providers unvalidated and crashed deep).
        if isinstance(block, TextBlock):
            if not isinstance(block.text, str):
                raise LLMKitRequestError(
                    f"Message content[{i}]: TextBlock.text must be "
                    f"str (got {type(block.text).__name__})"
                )
        elif isinstance(block, ToolUseBlock):
            if not isinstance(block.id, str) or not isinstance(block.name, str):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock.id and .name "
                    f"must be str (got {type(block.id).__name__} / "
                    f"{type(block.name).__name__})"
                )
            if not block.id:
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock.id must be "
                    f"non-empty (the assistant turn's tool call must be "
                    f"addressable by its tool result)"
                )
            if not block.name:
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock.name must be "
                    f"non-empty (the wire refuses an unnamed tool call "
                    f"with a raw provider error)"
                )
            if not isinstance(block.input, dict):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock.input must "
                    f"be a dict (got {type(block.input).__name__})"
                )
            if _non_string_keys(block.input):
                # The wire dumps the dict verbatim as a JSON object:
                # non-string keys -- top-level OR nested -- silently
                # coerce on the wire and mask the caller's shape bug.
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock.input must "
                    f"be a dict with string keys at every level")
            # The wire dumps the dict verbatim over every provider:
            # JSON-serializable leaves only -- an unserializable
            # value (or a deep/cyclic RecursionError) must fail at
            # this boundary, not inside the provider's builder.
            _json_payload_raises(
                block.input,
                f"Message content[{i}]: ToolUseBlock.input must be "
                f"JSON-serializable",
            )
            if block.provider_data is not None:
                if not isinstance(block.provider_data, dict):
                    raise LLMKitRequestError(
                        f"Message content[{i}]: ToolUseBlock.provider_data "
                        f"must be a dict or None (got "
                        f"{type(block.provider_data).__name__})"
                    )
                if _non_string_keys(block.provider_data):
                    raise LLMKitRequestError(
                        f"Message content[{i}]: ToolUseBlock.provider_data "
                        f"must be a dict with string keys at every level")
                # provider_data rides verbatim back to the provider:
                # a non-serializable payload breaks the wire the
                # same way input does, so it reads the same gate.
                _json_payload_raises(
                    block.provider_data,
                    f"Message content[{i}]: ToolUseBlock.provider_data "
                    f"must be JSON-serializable",
                )
        elif isinstance(block, ToolResultBlock):
            if not isinstance(block.tool_call_id, str) or not isinstance(block.content, str):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolResultBlock.tool_call_id "
                    f"and .content must be str (got "
                    f"{type(block.tool_call_id).__name__} / "
                    f"{type(block.content).__name__})"
                )
            if not block.tool_call_id:
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolResultBlock.tool_call_id "
                    f"must be non-empty (it must name the ToolUseBlock.id "
                    f"it resolves)"
                )
            if not isinstance(block.is_error, bool):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolResultBlock.is_error "
                    f"must be bool (got {type(block.is_error).__name__})"
                )
    # Empty-list check applies to every role: a
    # non-tool message with no content would serialize to content:null
    # and fail late at the provider (OpenAI 400); fail at the boundary.
    if len(content) == 0:
        if role == Role.TOOL:
            raise LLMKitRequestError(
                "Role.TOOL messages must have at least one ToolResultBlock; "
                "got empty list"
            )
        raise LLMKitRequestError(
            f"Message with role {role.value} "
            "has an empty content list; pass a string or a list with at "
            "least one content block"
        )
    # Role-specific shape checks.
    if role == Role.TOOL:
        if not all(isinstance(b, ToolResultBlock) for b in content):
            raise LLMKitRequestError(
                "Role.TOOL messages must have a list of ToolResultBlock as content; "
                f"got {[type(b).__name__ for b in content]}"
            )
    else:
        # Negative checks. The TOOL branch above enforces
        # TOOL-only ToolResultBlock; these forbid tool blocks on the
        # non-TOOL / non-ASSISTANT side, so a mis-rolled tool block fails
        # at the boundary instead of at the provider wire 400.
        role_name = role.value
        for i, block in enumerate(content):
            if isinstance(block, ToolResultBlock):
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolResultBlock is only valid in "
                    f"Role.TOOL messages (got role {role_name!r})"
                )
            if isinstance(block, ToolUseBlock) and role != Role.ASSISTANT:
                raise LLMKitRequestError(
                    f"Message content[{i}]: ToolUseBlock is only valid in "
                    f"Role.ASSISTANT messages (got role {role_name!r})"
                )
    # Every provider's system slot is text-only: a tool block that
    # slipped into a SYSTEM turn fails here, at the boundary, instead
    # of at the provider wire 400.
    if role == Role.SYSTEM and not all(
        isinstance(block, TextBlock) for block in content
    ):
        raise LLMKitRequestError(
            "Role.SYSTEM messages must have a list of TextBlock as "
            f"content; got {[type(b).__name__ for b in content]}"
        )
    return content


@dataclass
class Message:
    """One turn in a conversation.

    Construction is pure normalization -- it never
    raises for validation. Valid role strings are coerced to the :class:`Role`
    enum; invalid roles and malformed content are stored as given
    and validated when the message list enters the library via
    :func:`validate_messages` (the API boundary -- every client
    method that takes ``messages`` calls it). Construction-time
    raises would cost O(n) validation on every ``Message`` built
    (histories, deserialization) and put bare ``ValueError``/
    ``TypeError`` outside the :class:`llmkit.errors.LLMKitError`
    hierarchy callers catch.
    """

    role: Role
    # Required (arity): an absent content is a caller programming
    # error the boundary cannot rescue -- there is no empty-content
    # face (validate_messages refuses empty for every role).
    content: Union[str, list[ContentBlock]]

    def __post_init__(self) -> None:
        # Coerce role strings to Role for ergonomics:
        # ``Message("system", "hi")`` works. An unknown role is
        # left as given (stored raw) -- validate_messages() raises
        # with the closest-match hint at the API boundary.
        if not isinstance(self.role, Role):
            try:
                self.role = Role(self.role)
            except (ValueError, TypeError):
                # ValueError: not a valid role name. TypeError:
                # unhashable input (e.g. a list) -- Role(...) can't
                # compare it. Both are left raw and rejected by
                # validate_messages() at the API boundary with the
                # closest-match hint. Construction stays side-effect-
                # free for ANY input (the "never raises for validation"
                # contract).
                pass


def _validate_tool_call_graph(messages: _AbcSequence[Message]) -> None:
    """Enforce the tool-call graph invariants at the boundary.

    One canonical validator BEFORE provider translation; every
    provider sees the same tool-call graph rules.

    The law (provider-neutral, sharpened against real-world shapes):

    - IDs are unique WITHIN one assistant turn: parallel calls in a
      single turn cannot collide. Cross-turn id reuse is LEGAL -- some
      local stacks (llama.cpp, older Ollama templates) reuse
      ``functions.<name>:<index>`` every turn.
    - Each :class:`ToolResultBlock` matches an open call carrying its
      id (cross-turn id reuse stays legal; the matching scan verifies
      openness against flat block order, not message-role adjacency;
      the open-calls state is one counter per id, decremented per
      result -- no per-id position bookkeeping exists or is needed).
    - Every open call CLOSES: the scan refuses a history that ends
      with a ToolUseBlock carrying no matching result (the mirror of
      the unmatched-result refusal; providers reject orphaned calls on
      the wire). Cross-turn id reuse stays legal -- each occurrence
      closes with its own result.
    - A result may arrive only AFTER its call, judged on FLAT BLOCK
      ORDER across the whole conversation -- never on message role
      structure (the wire roles vary per provider; THE BOUNDARY
      itself only admits ToolResultBlocks in Role.TOOL turns, and
      providers own their wire shapes).

    Raises :class:`LLMKitRequestError` (per-call input validation)
    naming the offending message index; tool-use payloads pass the
    same JSON-serializability gate the block boundary enforces.

    The scan runs on every surface: O(messages) either way -- plain
    text conversations pay the pass with only isinstance checks and
    no dict work.
    """
    open_calls: dict[str, int] = {}  # id -> count of unmatched occurrences
    for i, m in enumerate(messages):
        if not isinstance(m.content, list):
            continue
        # Assistant turns: register calls; within-turn duplicate ids refuse.
        if m.role == Role.ASSISTANT:
            ids_in_turn: set[str] = set()
            for b in m.content:
                if isinstance(b, ToolUseBlock):
                    if b.id in ids_in_turn:
                        raise LLMKitRequestError(
                            f"messages[{i}]: duplicate tool call id {b.id!r} "
                            f"within one assistant turn (parallel calls in "
                            f"one turn must have distinct ids)"
                        )
                    ids_in_turn.add(b.id)
                    open_calls[b.id] = open_calls.get(b.id, 0) + 1
        # TOOL results ride every message (provider shapes differ):
        # matched via the per-id count -- a repeated id across turns
        # decrements its own occurrences, never another id's slot.
        for b in m.content:
            if isinstance(b, ToolResultBlock):
                if open_calls.get(b.tool_call_id, 0) <= 0:
                    raise LLMKitRequestError(
                        f"messages[{i}]: ToolResultBlock references "
                        f"tool_call_id={b.tool_call_id!r}, which has no "
                        f"preceding open ToolUseBlock; association would "
                        f"be guesswork"
                    )
                open_calls[b.tool_call_id] -= 1

    # Closure, the mirror refusal: unmatched results are refused above;
    # calls with no closing result are refused here, before any
    # provider translation -- nothing orphaned rides the wire.
    unresolved = {tid: n for tid, n in open_calls.items() if n > 0}
    if unresolved:
        shown = ", ".join(
            f"{tid!r} x{n}" for tid, n in sorted(unresolved.items())
        )
        raise LLMKitRequestError(
            "ToolUseBlock(s) with no matching ToolResultBlock before the "
            f"conversation ends: {shown}; every call needs its result "
            "(add the matching assistant call or drop it)"
        )


def validate_messages(messages: _AbcSequence[Message]) -> None:
    """Validate a message sequence at the API boundary.

    Every client method that takes ``messages``
    (``complete``/``complete_stream``/``acomplete``/``acomplete_stream``)
    calls this before resolving a provider or building a request.
    Raises :class:`llmkit.errors.LLMKitRequestError` on the
    first invalid message (per-call input
    validation; configuration failures keep
    :class:`llmkit.errors.LLMKitConfigurationError`); the error
    names the failing index so the bad entry is easy to find.

    Accepts a ``Sequence`` (list/tuple), NOT a general ``Iterable``:
    a single-use iterator (generator) would be exhausted by the
    validation pass before the provider saw it, leaving the request
    with zero messages. Callers that build messages lazily should
    materialize to a list first. This is a static, re-checkable
    contract: ``Sequence`` supports ``len`` and repeated iteration,
    which is exactly what the boundary needs.

    Rules:
    - every entry must be a :class:`Message`;
    - ``role`` must be a valid :class:`Role` (strings are coerced at
      construction; an uncoercible role stored raw fails here with
      the closest-match hint);
    - content rules from :func:`_validate_content` apply, including
      the Role.TOOL shape checks.
    """
    if messages is None:
        raise LLMKitRequestError(
            "messages must be a list of Message, got None"
        )
    # Runtime enforcement of the Sequence-only contract:
    # a generator/iterator would be exhausted by the validation pass
    # before the provider saw it, leaving a zero-message request.
    # Fail loudly instead. (collections.abc.Sequence is the canonical
    # ABC with __instancecheck__ registered for list/tuple/str etc.)
    if not isinstance(messages, _AbcSequence) or isinstance(messages, (str, bytes)):
        raise LLMKitRequestError(
            f"messages must be a list or tuple of Message, got "
            f"{type(messages).__name__} (a string would iterate "
            f"per-character; single-use iterators are exhausted by "
            f"validation; materialize to a list first)"
        )
    # Emptiness is part of the boundary contract: executors call this
    # before resolving a provider, and the orchestrator (aop_complete)
    # calls it again in the provider layer. Defense in depth: the
    # client checks before provider resolution and the orchestrator
    # re-checks in the provider layer.
    if len(messages) == 0:
        raise LLMKitRequestError("at least one message is required")
    for i, m in enumerate(messages):
        if not isinstance(m, Message):
            raise LLMKitRequestError(
                f"messages[{i}] is {type(m).__name__}; expected Message"
            )
        if not isinstance(m.role, Role):
            # Name the likely typo; difflib is imported at module level.
            valid = [r.value for r in Role]
            close = difflib.get_close_matches(str(m.role), valid, n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise LLMKitRequestError(
                f"messages[{i}]: unknown role {m.role!r}{hint}; "
                f"expected one of {valid}"
            )
        try:
            _validate_content(m.content, role=m.role)
        except LLMKitRequestError as e:
            # Explicit ``from e``: the original frame (which block
            # failed, at what depth) rides the exception chain
            # deterministically; the wrapping message carries the
            # index and text.
            raise LLMKitRequestError(
                f"messages[{i}]: {e.message}"
            ) from e

    # The canonical tool-call graph check --
    # turn-scoped id uniqueness, latest-open-call matching, flat-order
    # result placement -- before any provider translation.
    _validate_tool_call_graph(messages)


__all__ = [
    "ContentBlock",
    "ImageBlock",
    "Message",
    "Role",
    "TextBlock",
    "ToolResultBlock",
    "ToolUseBlock",
    "validate_messages",
]
