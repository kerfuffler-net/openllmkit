"""Canonical provider response types and the format_schema surface.

The types here are the shared vocabulary every provider and the
client import; this module is their canonical home. ``provider.py``
holds the provider ABC and imports these types for its own use
(no re-export facade).
"""

from __future__ import annotations

import math
from types import MappingProxyType
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from llmkit.errors import LLMKitRequestError
from llmkit.wire_validation import (
    _json_payload_raises,
    _non_string_keys,  # the wire gates' one home
)


@dataclass
class Tool:
    """A tool the model can call.

    Canonical shape is Anthropic-flavoured: flat ``name`` /
    ``description`` / ``parameters`` (JSON Schema). Each provider
    translates to its native shape -- Anthropic passes through
    as-is; OpenAI and Ollama wrap each Tool in
    ``{"type": "function", "function": {...}}``.

    ``parameters`` is a JSON Schema dict describing the tool's
    arguments. Empty dict (``{}``) means "no parameters".

    ``provider_options``: per-provider extension
    namespace for vendor-specific knobs that don't belong on the
    canonical Tool shape. Each provider reads the keys it
    understands and ignores the rest. This is the canonical
    extension point — future provider-specific tool options go
    here, not as new top-level fields on Tool.

    Example: ``provider_options={"eager_input_streaming": True}``
    (Anthropic 2026) sets ``eager_input_streaming: true`` on the
    tool definition, disabling server-side JSON buffering of tool
    arguments during streaming. The model emits partial JSON
    earlier (latency-sensitive), at the cost of potentially
    receiving invalid JSON that the caller must guard against.
    Ignored by OpenAI and Ollama providers.
    """

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    provider_options: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        # A tool without a name cannot be called or referenced by a
        # ToolChoice (which refuses a falsy name for the same reason):
        # every provider builds the wire definition from this name.
        if not isinstance(self.name, str) or not self.name:
            raise LLMKitRequestError(
                f"Tool.name must be a non-empty string, got {self.name!r}"
            )
        if not isinstance(self.description, str):
            raise LLMKitRequestError(
                f"Tool.description must be a string (providers build the "
                f"wire definition from it verbatim); got "
                f"{type(self.description).__name__}"
            )
        # parameters is the JSON-object surface every provider builds
        # wire definitions from (key iteration, properties walks): a
        # non-dict shape deep-crashes a converter later instead of
        # refusing at the door.
        if not isinstance(self.parameters, dict):
            raise LLMKitRequestError(
                "Tool.parameters must be a dict; "
                f"got {type(self.parameters).__name__}"
            )
        if _non_string_keys(self.parameters):
            # json.dumps silently stringifies non-str keys -- top-level
            # OR nested -- so the wire definition's argument names would
            # differ from the caller's dict. The same nested-key law
            # ToolUseBlock.input reads.
            raise LLMKitRequestError(
                "Tool.parameters keys must all be strings at every level "
                "(they would be coerced on the wire)"
            )
        # parameters is the JSON-object surface the wire dumps --
        # unserializable or NaN/Infinity leaves refuse here, not
        # deep inside a provider's json.dumps later.
        _json_payload_raises(
            self.parameters, "Tool.parameters must be JSON-serializable"
        )
        # The boundary validates the extension namespace itself, not the
        # keys' meanings (each provider reads the keys it knows): a caller
        # that hands a YAML/INI string here gets a typed refusal at the
        # door instead of a deep crash inside a provider later.
        if self.provider_options is not None and (
            not isinstance(self.provider_options, dict)
            or _non_string_keys(self.provider_options)
        ):
            raise LLMKitRequestError(
                "Tool.provider_options must be a dict with string keys "
                f"at every level; got {self.provider_options!r}"
            )
        if self.provider_options is not None:
            # Rides to Anthropic's tool definition verbatim: the same
            # JSON gate parameters already reads.
            _json_payload_raises(
                self.provider_options,
                "Tool.provider_options must be JSON-serializable",
            )



@dataclass(frozen=True)
class ToolChoice:
    """How the model should choose tools.

    Four modes:

    - ``ToolChoice.auto()`` -- the model decides whether to
      call a tool. Default.
    - ``ToolChoice.none()`` -- the model MUST NOT call any
      tool. (Useful for chat-only responses on a
      tool-capable model.)
    - ``ToolChoice.required()`` -- the model MUST call at
      least one tool.
    - ``ToolChoice.tool("name")`` -- the model MUST call the
      named tool (Anthropic, OpenAI, Ollama all support
      this; OpenAI requires the function-call form).

    Beyond this dataclass, a raw dict passed as the first-class
    ``tool_choice=`` argument rides the wire verbatim -- the
    escape hatch for advanced cases (e.g. Anthropic's per-tool
    forced selection with tool-use-specific hints). The
    ``options`` mapping is not that door: ``tool_choice`` is a
    reserved request field there, refused loud.
    Per-provider translation:

    - **Anthropic:** ``auto`` -> {"type": "auto"};
      ``none`` -> {"type": "none"} (omitted if Anthropic
      rejects); ``required`` -> {"type": "any"};
      ``tool("x")`` -> {"type": "tool", "name": "x"}.
    - **OpenAI:** ``auto`` -> "auto"; ``none`` -> "none";
      ``required`` -> "required";
      ``tool("x")`` -> {"type": "function",
      "function": {"name": "x"}}.
    - **Ollama:** OpenAI-compatible shape. ``tool("x")``
      is supported by Ollama's tool-calling-capable models.

    A frozen dataclass: ``__eq__`` and ``__hash__`` come from the
    dataclass machinery. The factory methods (``auto()``, ``none()``,
    ``required()``, ``tool()``) remain the ergonomic constructors.
    """

    # Mode constants — ClassVar so the dataclass machinery treats
    # these as class attributes, not fields. ``__post_init__`` and
    # the factory methods validate and build on them.
    AUTO: ClassVar[str] = "auto"
    NONE: ClassVar[str] = "none"
    REQUIRED: ClassVar[str] = "required"
    TOOL: ClassVar[str] = "tool"

    mode: str = "auto"
    name: str | None = None
    disable_parallel_tool_use: bool = False

    def __post_init__(self) -> None:
        # Fail loud on an unknown mode: a typo'd mode
        # (e.g. "requried") would fall through every provider's
        # translation switch into the forced-tool branch and
        # silently ship {"type": "tool", "name": None} to the API.
        if self.mode not in (self.AUTO, self.NONE, self.REQUIRED, self.TOOL):
            raise LLMKitRequestError(
                f"ToolChoice.mode must be one of "
                f"{sorted((self.AUTO, self.NONE, self.REQUIRED, self.TOOL))}; "
                f"got {self.mode!r}. Use the factory methods auto()/none()/"
                f"required()/tool(name)."
            )
        if self.mode == self.TOOL and (
            not isinstance(self.name, str) or not self.name
        ):
            raise LLMKitRequestError(
                "ToolChoice.tool requires a non-empty string tool name: "
                "ToolChoice.tool(\"name\") or ToolChoice(mode=\"tool\", name=\"name\")."
            )
        if not isinstance(self.disable_parallel_tool_use, bool):
            raise LLMKitRequestError(
                f"ToolChoice.disable_parallel_tool_use must be a bool; "
                f"got {self.disable_parallel_tool_use!r}"
            )
    @classmethod
    def auto(cls, disable_parallel_tool_use: bool = False) -> "ToolChoice":
        return cls(cls.AUTO, disable_parallel_tool_use=disable_parallel_tool_use)

    @classmethod
    def none(cls, disable_parallel_tool_use: bool = False) -> "ToolChoice":
        return cls(cls.NONE, disable_parallel_tool_use=disable_parallel_tool_use)

    @classmethod
    def required(cls, disable_parallel_tool_use: bool = False) -> "ToolChoice":
        return cls(cls.REQUIRED, disable_parallel_tool_use=disable_parallel_tool_use)

    @classmethod
    def tool(
        cls, name: str, disable_parallel_tool_use: bool = False,
    ) -> "ToolChoice":
        return cls(
            cls.TOOL, name=name,
            disable_parallel_tool_use=disable_parallel_tool_use,
        )


@dataclass
class ToolCall:
    """One tool invocation emitted by the model.

    ``id`` is unique per call; it matches the
    ``ToolResultBlock.tool_call_id`` in the next tool message.
    ``arguments`` is the parsed JSON object (not a string).

    Construction-gate policy (one law, every door): ``id`` must be a
    string (``""`` rides as the designed default -- Gemini's
    functionCall parts omit id), ``name`` must be a non-empty string
    (a nameless call cannot be dispatched), ``arguments`` must be a
    dict (the parsed JSON object every executor reads). The provider
    parse doors refuse their own wire-bug faces as provider errors;
    this gate refuses the direct-construction face typed. Streaming
    accumulators flush permissive entries; their flushes translate
    gate refusals into the per-entry degrade the stream already
    applies.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    #: Vendor extension data a provider needs echoed back on the next turn (Gemini's
    #: ``thoughtSignature``). None for providers that need nothing; copy it onto the
    #: matching ``ToolUseBlock.provider_data`` when you replay the assistant turn.
    provider_data: dict[str, Any] | None = None
    #: True when the call was flushed under a
    #: length finish (its parse tree may be incomplete) -- an
    #: executor can see the truncation instead of trusting a
    #: half-formed call. False on every clean flush.
    truncated: bool = False

    def __post_init__(self) -> None:
        # A call without an id cannot be answered: the result is
        # matched by this exact string (an unmatchable id strands the
        # tool turn). A call without a name cannot be dispatched. A
        # non-dict arguments shape would deep-crash the executor
        # instead of refusing at the door.
        if not isinstance(self.id, str):
            raise LLMKitRequestError(
                f"ToolCall.id must be a string, got {type(self.id).__name__}"
            )
        if not isinstance(self.name, str) or not self.name:
            raise LLMKitRequestError(
                f"ToolCall.name must be a non-empty string, got {self.name!r}"
            )
        if not isinstance(self.arguments, dict):
            raise LLMKitRequestError(
                "ToolCall.arguments must be a dict; "
                f"got {type(self.arguments).__name__}"
            )


@dataclass
class PingResult:
    """Result of a health check against a provider.

    ``ok`` is True if the call returned without error. ``latency_ms``
    is the wall-clock duration of the call. ``error`` carries the
    exception type name on failure; the exception itself is in
    ``error_obj`` for callers that want to inspect the message.
    """

    ok: bool
    latency_ms: float
    error: str | None = None
    error_obj: BaseException | None = field(default=None, repr=False, compare=False)
    model_count: int = 0  # populated on success


# The canonical usage key set -- the single source of truth for the
# shape every provider's usage extraction emits. Providers that emit
# a subset still emit ALL of these keys (unknown values as None) so a
# consumer reading a specific key never hits a KeyError; the one-home
# rule keeps the extractors in lockstep (a divergent extractor is a
# silent data-loss bug on the merged path).
CANONICAL_USAGE_KEYS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_creation_input_tokens",
    "reasoning_tokens",
)


def empty_usage() -> dict[str, Any]:
    """A fresh usage dict with every canonical key set to ``None``.

    The starting shape for provider usage extraction; the caller fills
    in the keys the response actually carries. Guarantees the output
    of every extractor has the full canonical shape. The caller owns
    the dict afterward (mutated freely; nothing downstream reads the
    factory's own instance).
    """
    return {key: None for key in CANONICAL_USAGE_KEYS}


@dataclass(frozen=True)
class TokenUsage:
    """Aggregated token usage and cost across calls.

    Accumulated by ``LLMClient`` automatically as ``complete()`` is
    called. Read via ``client.usage``.

    ``embed()`` / ``embed_images()`` do NOT accumulate: the provider
    embed API returns only vectors (no usage report), so the engine
    has nothing to record. Embed token cost is not tracked.

    **Frozen** (immutable). All accumulation goes through
    :meth:`accumulated` (a pure function returning a new instance;
    the no-op call with no usage and no cost returns ``self`` --
    the identity, documented at the no-op arm), and
    :meth:`LLMClient.record_usage`, which atomically
    replaces ``client.usage`` under the client lock. This eliminates
    in-place mutation racing with concurrent calls.

    The ``cost_usd`` field is computed from the model's pricing
    table (see ``llmkit.pricing``). It is None when no pricing
    entry exists for the model. Set ``client.cost_tracking = False``
    to disable cost computation (usage is still tracked).

    ``cost_usd`` is the KNOWN-cost total. When a
    call's usage is recorded but its cost cannot be resolved (no
    pricing row for the model, or ``cost_tracking=False``), the
    call's tokens still accumulate while its spend does not;
    ``unpriced_calls`` counts exactly those calls. Zero means the
    total is complete; nonzero means it under-reports by exactly
    N calls' spend.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    # Per-model breakdown. Each entry is (input_tokens, output_tokens,
    # cost_usd), keyed by the model id. Useful for cost-by-model reports.
    by_model: Mapping[str, tuple[int, int, float | None]] = field(
        default_factory=dict
    )
    # Extended usage. Accumulated across calls, 0 when
    # the provider doesn't report them.
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    # Calls whose usage was recorded but whose cost
    # was never resolved to a number (no pricing row, or cost
    # tracking disabled). The count makes the under-report
    # impossible to miss without destroying the known subtotal.
    unpriced_calls: int = 0

    def __post_init__(self) -> None:
        # by_model is exposed READ-ONLY on the frozen dataclass: a
        # bare dict field would be mutable state on an immutable
        # value. accumulated() already replaces the dict wholesale;
        # the proxy fences external mutation AND wraps a private
        # copy, so the caller's construction dict and the instance's
        # view are independent from construction on. frozen=True is
        # NOT the guard here -- it stops attribute REASSIGNMENT; the
        # MappingProxyType is what makes the mapping read-only. The
        # object.__setattr__ write is the sanctioned way to install
        # that proxy on a frozen instance.
        object.__setattr__(
            self, "by_model", MappingProxyType(dict(self.by_model))
        )

    def accumulated(
        self, model: str, usage: dict[str, Any] | None, cost: float | None
    ) -> "TokenUsage":
        """Return a new TokenUsage with one call's usage/cost added.

        Pure function: this instance is not modified. The result is a
        new :class:`TokenUsage` with the input/output/extended token
        counts and cost summed, and the ``by_model`` breakdown updated.
        ``LLMClient.record_usage`` calls this under the client lock and
        replaces ``client.usage`` with the result.
        """
        if cost is not None and (isinstance(cost, bool)
                                 or not isinstance(cost, (int, float))
                                 or not math.isfinite(cost)
                                 or cost < 0):
            # A non-numeric, non-finite, or negative caller cost would
            # either crash the sum as a bare TypeError, ride an inf/nan
            # into the totals, or corrupt the accounting silently
            # (negative costs are never honest usage): the boundary
            # refuses typed.
            raise LLMKitRequestError(
                f"cost must be a finite non-negative number, got {cost!r}")
        if usage is not None and not isinstance(usage, dict):
            # record_usage's shape gate covers its own path; a direct
            # accumulated() caller reads the same contract here -- the
            # reads below would die on a non-dict as a bare
            # AttributeError.
            raise LLMKitRequestError(
                f"usage must be a dict or None, got {type(usage).__name__}")
        if usage is not None and not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for key in ("input_tokens", "output_tokens")
                if (v := usage.get(key)) is not None):
            # A string (the wire's token-count bug) or a bool would
            # crash the sums below as a bare TypeError or ride 1/0
            # into the totals; a negative count corrupts the totals
            # silently (the shape gate's own nonnegative law): the
            # boundary refuses typed.
            raise LLMKitRequestError(
                "usage input_tokens/output_tokens must be non-negative "
                "integers (bool excluded) when present")
        if usage is not None and not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for key in ("reasoning_tokens", "cached_input_tokens",
                            "cache_creation_input_tokens")
                if (v := usage.get(key)) is not None):
            # A string rides the adds below as a bare TypeError; a bool
            # rides 1/0 into the totals (bool subclasses int); a
            # negative count corrupts the totals silently: the same
            # boundary law the primary counts read, on the extended
            # fields.
            raise LLMKitRequestError(
                "usage reasoning_tokens/cached_input_tokens/"
                "cache_creation_input_tokens must be non-negative "
                "integers (bool excluded) when present")
        if not usage and cost is None:
            # The no-op face: no entries and no cost -- the identity
            # return is the honest state.
            return self
        # A falsy usage with a cost rides: the counts read zero
        # (items), the cost still reaches the totals.
        items = usage or {}
        in_t = items.get("input_tokens") or 0
        out_t = items.get("output_tokens") or 0
        # Copy the per-model breakdown into a plain dict for the new
        # instance (by_model is a read-only view).
        by_model = dict(self.by_model)
        prev = by_model.get(model, (0, 0, None))
        prev_cost = (prev[2] or 0.0) + (cost or 0.0)
        # Preserve 0.0 when cost tracking is active and the cost is
        # genuinely zero (e.g. free-tier model) -- "cost not tracked"
        # reads None, "cost tracked as zero" reads 0.0.
        # A PRIOR tracked zero survives an unpriced follow-up
        # call: "cost not tracked" (None) and "tracked as
        # genuinely zero" (0.0, e.g. a free-tier model) stay
        # distinct. The per-model entry is None only when NO call
        # for this model ever carried a resolved cost AND none was
        # zero-tracked.
        was_tracked = prev[2] is not None
        this_tracked = cost is not None
        by_model[model] = (
            prev[0] + in_t,
            prev[1] + out_t,
            round(prev_cost, 12) if (this_tracked or was_tracked) else None,
        )
        total_cost = self.cost_usd
        if cost is not None:
            # Round with the per-model entries (12 places): an
            # unrounded total drifted against the rounded sum of
            # parts over many calls (the by_model rows round()).
            total_cost = round((total_cost or 0.0) + cost, 12)
        return TokenUsage(
            input_tokens=self.input_tokens + in_t,
            output_tokens=self.output_tokens + out_t,
            cost_usd=total_cost,
            by_model=by_model,
            reasoning_tokens=self.reasoning_tokens
            + (items.get("reasoning_tokens") or 0),
            cached_input_tokens=self.cached_input_tokens
            + (items.get("cached_input_tokens") or 0),
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + (items.get("cache_creation_input_tokens") or 0),
            # Cost None on a usage-bearing call means
            # its spend is unknown -- count it.
            unpriced_calls=self.unpriced_calls
            + (1 if cost is None else 0),
        )

@dataclass(frozen=True)
class ReasoningInfo:
    """What a normalized reasoning request actually did.

    ``requested`` is the caller's level ("off"/"on"/"max" or the dict
    form); ``native`` is the provider-native setting actually sent;
    ``exact`` is False when the level was DEGRADED (e.g. "off" on a model
    that cannot disable thinking); ``rung`` names the rung that
    answered: the bundled row's provenance source (``ModelInfo.source``,
    e.g. the bundled-exact or bundled-family spelling) when a bundled
    row answered, or the literal "provider" when the provider's own
    built-in default profile answered; ``tokens`` is the
    provider-reported reasoning token count (None when not reported).
    """

    requested: Any
    native: dict[str, Any]
    exact: bool
    rung: str
    tokens: int | None = None


@dataclass
class ChatResponse:
    """Canonical completion response.

    ``text`` is the primary assistant message. ``raw`` is the
    provider-native response dict, useful for debugging or for callers
    that need fields ``llmkit`` doesn't surface yet (e.g. logprobs,
    citations).
    """

    text: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    provider: str = ""
    usage: dict[str, Any] | None = None  # CANONICAL_USAGE_KEYS: five keys, extended keys always present
    finish_reason: str | None = None
    # The model's deliberation
    # text, where the provider returns one -- honest None where
    # it doesn't (never a faked empty). include_reasoning=False
    # yields None even when the provider thought.
    reasoning: str | None = None
    tool_calls: list["ToolCall"] = field(default_factory=list)
    # Set only when a reasoning level was requested.
    reasoning_info: ReasoningInfo | None = None
    # Provider-native stop details for refusal-class finishes
    # (anthropic: {"type": "refusal", "category": ..., "explanation": ...}),
    # honest None where the provider reports none. The normalized
    # finish_reason stays coarse on purpose -- the category/explanation
    # ride here, one seat on the shared contract.
    stop_details: dict[str, Any] | None = None
    # Generated-media blocks (provider-native mime + bytes): text and
    # media mix in one reply -- a music model returns its caption and
    # its audio in one turn (Lyria's shape); an image model may return
    # prose beside its bytes. An empty list means the turn carried no
    # media; the field is honest presence, not a guess.
    media: "list[MediaBlock]" = field(default_factory=list)


@dataclass
class MediaBlock:
    """One generated-media block on the response face.

    ``media_type`` is the MIME type exactly as the provider named it
    (image/png, audio/mpeg, audio/L16;codec=pcm;rate=24000); ``data``
    is the raw bytes. Callers write it out; the library never
    re-encodes.
    """

    media_type: str
    data: bytes


@dataclass
class StreamChunk:
    """One event in a streaming completion.

    ``text`` is the **incremental** delta since the previous chunk, not
    a cumulative re-send. The caller accumulates: ::

        full = "".join(chunk.text for chunk in stream)

    ``finish_reason`` is ``None`` for all but the final chunk. The
    final chunk carries ``finish_reason`` when the stream reached its
    natural end (or its terminator carried one); a truncated end and
    a ``[DONE]`` whose frames never carried a reason arrive as
    ``final=True`` with ``finish_reason=None``; some providers also
    set ``usage`` on the final chunk, each in its own stream
    protocol: Anthropic splits usage across ``message_start``/
    ``message_delta`` (no opt-in), OpenAI requires
    ``stream_options={"include_usage": true}``, Ollama reports it
    on the ``done: true`` snapshot, Gemini carries it on the
    terminal event.

    ``tool_calls`` is a list of complete tool invocations
    emitted by the model. The library buffers internal state and
    emits a chunk with ``tool_calls`` only when a tool call is
    COMPLETE -- on the provider's terminal chunk (OpenAI: on the
    ``[DONE]`` terminator, with the final ``finish_reason`` already
    captured from the ``finish_reason: "tool_calls"`` chunk;
    Anthropic: buffered through ``content_block_stop``, emitted
    on the ``message_stop`` final chunk). The caller never sees
    partial JSON. Default empty list.

    ``truncated`` marks the abnormal-cut face: the stream ended
    without its natural termination event (no ``message_stop`` on
    Anthropic, no ``done: true`` on Ollama, no ``[DONE]`` on OpenAI
    -- usually a network cut or a server-side stall). When
    ``True``, any buffered tool calls the model committed to before
    the cut are flushed on the same chunk (each flushed call
    carrying ``ToolCall.truncated=True`` when its parse tree may be
    incomplete) so the caller can act on them; ``finish_reason`` is
    always ``None`` on a ``truncated`` chunk -- the marker never
    reads as a natural end (a length finish flushes its calls on a
    normal terminal chunk, with the reason set). Default ``False``.

    ``final`` marks the last chunk of the stream. Every provider riding
    the shared streaming lifecycle sets ``final=True`` on its terminal
    chunk (OpenAI and vLLM on the ``[DONE]`` terminator,
    openai-responses on ``response.completed`` / ``response.incomplete``,
    Anthropic on ``message_stop``, Ollama on ``done: true``, Gemini on
    its end marker), so a consumer can rely on ``chunk.final`` as a
    uniform stream-end signal. The truncation
    marker chunk (see ``truncated``)
    also sets ``final=True`` for ALL providers: a
    truncation is a stream-end condition, so a consumer inspecting
    ``chunk.final`` (and/or ``chunk.truncated``) detects the stream
    end uniformly instead of relying on the textless marker being
    filtered out. Default ``False``.

    ``raw`` is the provider-native event payload -- useful for
    debugging or for callers that need fields ``llmkit`` doesn't
    surface (logprobs, tool calls, citations).
    """

    text: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    tool_calls: list["ToolCall"] = field(default_factory=list)
    truncated: bool = False
    final: bool = False
    # A thinking/reasoning delta, carried whenever include_reasoning
    # is not False (None preserves -- the caller did
    # not opt out; explicit False strips; True includes). Content
    # deltas stay in ``text``, byte-identical.
    reasoning: str | None = None
    # Stamped on the FINAL, non-truncated chunk of a
    # stream opened with a reasoning level; None everywhere else.
    reasoning_info: ReasoningInfo | None = None
    # Provider-native stop details riding REFUSAL-class finishes
    # beside finish_reason (anthropic populates it today; honest
    # None where the provider reports none). Same pairing law as
    # ChatResponse.stop_details: wherever finish_reason rides,
    # stop_details rides beside it.
    stop_details: dict[str, Any] | None = None


@dataclass
class TranscriptionResult:
    """Canonical transcription response (onnx provider).

    ``text`` is the assembled transcription (all chunks joined,
    whitespace-trimmed). ``language`` is the language CODE actually
    used -- the forced/default language, or the detected one when
    auto-detection ran; ``None`` only if the model entry declared no
    default and detection is impossible. ``duration`` is the audio's
    duration in seconds (decoded input, not wall-clock), or ``None``
    when the wire carries no duration face (an honest unknown -- never
    a fabricated zero). ``note`` is
    None on a full decode; when a chunk cannot decode the result
    degrades (text carries the chunks decoded so far) and the note
    names the failed chunk + reason.
    """

    text: str = ""
    language: str | None = None
    duration: float | None = None
    note: str | None = None
    # The networked transcribers' faces (model, per-call usage); the
    # onnx rows construct without them and stay honest at the
    # defaults.
    model: str = ""
    usage: dict[str, Any] | None = None


@dataclass
class SynthesisResult:
    """Canonical synthesis response (onnx provider).

    ``audio`` is the rendered WAV bytes (RIFF/WAVE PCM); ``duration``
    is the rendered audio's length in seconds (not wall-clock);
    ``sample_rate`` is the container's rate. The request's knobs
    (voice via the model id, speed, volume, sentence pause) do not
    ride the result.
    """

    audio: bytes = b""
    model: str = ""
    duration: float = 0.0
    sample_rate: int = 0

# ---------------------------------------------------------------------------
# The format_schema surface (ResponseSchema and the serialize/copy/
# size-cap/canonicalize family) lives in ``types_schema.py``; its
# names are re-exported here and ``__all__`` keeps the star-import
# face controlled.
# ---------------------------------------------------------------------------
from llmkit.types_schema import (
    ResponseSchema,
    canonicalize_format_schema,
)

__all__ = [
    "CANONICAL_USAGE_KEYS",
    "ChatResponse",
    "MediaBlock",
    "PingResult",
    "ReasoningInfo",
    "ResponseSchema",
    "StreamChunk",
    "SynthesisResult",
    "TokenUsage",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "TranscriptionResult",
    "canonicalize_format_schema",
    "empty_usage",
]
