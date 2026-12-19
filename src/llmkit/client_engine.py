"""Client engine: per-operation orchestration.

The per-operation ORCHESTRATION (validate -> resolve -> retry/backoff ->
provider call -> usage recording) written ONCE per operation shape,
sync + async: the public methods on llmkit.client.LLMClient /
AsyncLLMClient are thin adapters that build a frozen op and hand it
here. No lambdas, no reflection -- the op carries the call state, the
engine dispatches on shape (module-level function per shape,
transport-split pair where the await difference lives).

Retry policy comes from llmkit.retry (sync: time.sleep, async:
asyncio.sleep); usage is recorded exactly once per successful call,
under the right lock (record_usage keeps its intentional
sync/async split at the PUBLIC surface; the engine picks the right
one). The sync engines never touch an
AsyncClient (the sync bridge lives in the provider's transport).

Import note: the client classes are imported under TYPE_CHECKING only
(no runtime circular import -- llmkit.client imports this module at
runtime).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterator

from llmkit.constants import (
    BYTES_PER_TOKEN,
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
)
from llmkit import learning as _learning
from llmkit.density import estimate_request, record_actual
from llmkit.errors import LLMKitRequestError
from llmkit.request import CompletionRequest
from llmkit.messages import ImageBlock, validate_messages
from llmkit.retry import (
    _log_success_after_retry,
    _retry_first_chunk_async,
    _retry_first_chunk_sync,
    _retry_loop_async,
    _retry_loop_sync,
)
from llmkit.stream_session import _StreamSession
from llmkit.types import ChatResponse, StreamChunk

if TYPE_CHECKING:
    from llmkit.client import AsyncLLMClient, LLMClient
    from llmkit.client.base import ClientMixin
    from llmkit.messages import Message
    from llmkit.types import ResponseSchema, Tool, ToolChoice, TranscriptionResult
    from llmkit.types import SynthesisResult


@dataclass(frozen=True)
class _CompleteOp:
    """Call state for the complete shape (the public surface, verbatim)."""
    model: str | None
    messages: list["Message"]
    options: dict[str, Any] | None = None
    format_schema: "dict[str, Any] | ResponseSchema | None" = None
    tools: list["Tool"] | None = None
    tool_choice: "ToolChoice | str | dict[str, Any] | None" = None
    seed: int | None = None
    stop: list[str] | None = None
    retries: int | None = None
    retry_budget: float | None = None
    retry_backoff: float | None = None
    # Normalized reasoning: the request axis + the
    # response axis, orthogonal, threaded per-call.
    reasoning: str | dict[str, Any] | None = None
    include_reasoning: bool | None = None
    # Structured output: None = model
    # metadata decides; True = consumer asserts a tested
    # capability; False = hard off (A/B).
    structured_output: bool | None = None


@dataclass(frozen=True)
class _EmbedOp:
    """Call state for the embed shape."""
    model: str | None
    texts: list[str]
    retries: int | None = None
    retry_budget: float | None = None
    retry_backoff: float | None = None
    input_type: str | None = None


_INPUT_TYPES = ("query", "document")


def _check_input_type(input_type: str | None) -> None:
    """None or one of the declared input types; anything else is refused."""
    if input_type is not None and input_type not in _INPUT_TYPES:
        # Per-call input validation: the bad value goes out in the
        # typed hierarchy like every other caller-argument refusal.
        from llmkit.errors import LLMKitRequestError
        raise LLMKitRequestError(
            f"input_type must be None or one of {_INPUT_TYPES}, got {input_type!r}")


def _require_input_type_support(provider: Any, input_type: str | None) -> None:
    from llmkit.capabilities import capabilities_of

    if input_type is not None and not capabilities_of(provider).supports_embed_input_type:
        from llmkit.errors import LLMKitNotSupportedError
        raise LLMKitNotSupportedError(
            provider=getattr(provider, "provider_key", "unknown"),
            capability="embed input_type",
            hint="omit input_type for this provider",
        )


@dataclass(frozen=True)
class _EmbedImagesOp:
    """Call state for the local image-embed shape (no retries: the
    deterministic local call does not fail transiently)."""
    model: str | None
    images: list[bytes]


@dataclass(frozen=True)
class _TranscribeOp:
    """Call state for the local transcription shape (no retries)."""
    model: str | None
    audio: "bytes | list[bytes]"
    language: str | None = None


@dataclass(frozen=True)
class _SpeakOp:
    """Call state for the local synthesis shape (no retries)."""
    model: str | None
    text: str
    speed: float | None = None
    volume: float | None = None
    sentence_pause_s: float | None = None
    comma_pause_s: float | None = None


def _learn_from_call(
    model: str,
    messages: Any,
    usage: dict[str, Any] | None,
    *,
    tools: Any,
    format_schema: Any,
) -> bool:
    """Feed the in-memory learner one (RAW request estimate, actual input tokens) pair.

    Tool definitions (with their provider_options), tool-use input (with its provider_data),
    tool-result text and the response schema all count (they are
    part of the input the provider billed); ``input_tokens`` is the TOTAL input on every provider
    (cache buckets are folded at the provider seam), so cache usage does not skip a pair. A request
    with an image is skipped: the estimator cannot see it. Returns True if the learner counted it.
    """
    if not usage or not messages or not _learning.is_enabled():
        return False
    for m in messages:
        content = m.content
        if not isinstance(content, str) and any(isinstance(b, ImageBlock) for b in content):
            return False
    raw = estimate_request(messages, tools=tools, format_schema=format_schema).tokens
    return record_actual(model, raw, usage.get("input_tokens"))


def _feed_learner_safely(
    client: "ClientMixin",
    model_name: str,
    messages: Any,
    usage: dict[str, Any] | None,
    *,
    tools: Any,
    format_schema: Any,
) -> None:
    """Feed the learner after a successful call; a learner failure is
    logged at DEBUG and never breaks the call."""
    try:
        _learn_from_call(model_name, messages, usage,
                         tools=tools, format_schema=format_schema)
    except Exception as learn_err:  # the learner must never break a successful call
        client._log.debug("learning feed skipped: %s", learn_err)


def _record_and_learn_sync(
    client: "LLMClient",
    model_name: str,
    messages: Any,
    usage: dict[str, Any] | None,
    *,
    tools: Any,
    format_schema: Any,
    warning_fmt: str,
    provider_key: str | None = None,
) -> None:
    """Success epilogue shared by the sync engines (complete + stream):
    record usage once, then feed the learner -- each wrapped so
    neither failure can turn a successful response into an exception
    (the caller already has the answer). Recording happens AFTER the
    retry loop returned successfully, so a record_usage failure
    cannot trigger a retry of an already-successful call.
    Transport twin of ``_record_and_learn_async`` (the await
    difference lives there, per this module's transport-split
    doctrine)."""
    try:
        client.record_usage(model_name, usage, provider_key=provider_key)
    except Exception as record_err:
        client._log.warning(warning_fmt, record_err)
    _feed_learner_safely(
        client, model_name, messages, usage,
        tools=tools, format_schema=format_schema,
    )


async def _record_and_learn_async(
    client: "AsyncLLMClient",
    model_name: str,
    messages: Any,
    usage: dict[str, Any] | None,
    *,
    tools: Any,
    format_schema: Any,
    warning_fmt: str,
    provider_key: str | None = None,
) -> None:
    """Async twin of ``_record_and_learn_sync``: same epilogue, but the
    await stays INSIDE the try so a failure raised while awaiting
    record_usage is logged (warning), not raised into the caller."""
    try:
        await client.record_usage(model_name, usage, provider_key=provider_key)
    except Exception as record_err:
        client._log.warning(warning_fmt, record_err)
    _feed_learner_safely(
        client, model_name, messages, usage,
        tools=tools, format_schema=format_schema,
    )


def _execute_complete_sync(client: "LLMClient", op: "_CompleteOp") -> ChatResponse:
    """Engine: sync complete (retry loop, usage recorded once)."""
    # Boundary validation: every door validates (the orchestrator
    # aop_complete validates again inside the provider layer). This
    # door runs before client-side resolution, so unvalidated
    # messages never pass one.
    validate_messages(op.messages)
    provider, model_name = client._resolve(op.model, capability=COMPLETE_CAPABILITY)
    row = client._row_for_request(provider.provider_key, model_name)
    _check_message_cap(client, provider, model_name, op.messages, row)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    _refuse_unsupported_options(provider, op)
    # The per-attempt closure calls the provider and logs
    # success-after-retry; usage recording lives OUTSIDE the closure
    # (after the loop returns) so a record_usage failure cannot trigger
    # a retry of an already-successful call (theoretical double-billing).
    def _attempt(attempt: int, total_wait: float) -> ChatResponse:
        _kw = _reasoning_axes_kw(op)
        _kw.update(_output_cap_kw(client, provider, model_name, op.options, row))
        resp = provider.complete(_build_request(model_name, op, _kw))
        _log_success_after_retry(
            client._log, full_model, attempt, total_wait,
            usage=resp.usage,
        )
        return resp

    resp = _retry_loop_sync(
        client._log, full_model, backoff, budget, max_retries, _attempt,
        client_default_retries=client.default_retries,
    )
    _record_and_learn_sync(
        client, model_name, op.messages, resp.usage,
        tools=op.tools, format_schema=op.format_schema,
        provider_key=provider.provider_key,
        warning_fmt="complete() succeeded but record_usage raised: %s",
    )
    return resp


async def _execute_complete_async(client: "AsyncLLMClient", op: "_CompleteOp") -> ChatResponse:
    """Engine: async complete (asyncio.sleep backoff, usage under the
    asyncio lock, recorded once)."""
    # Boundary validation: every door validates (the orchestrator
    # validates again in the provider layer); this one runs first
    # (see _execute_complete_sync).
    validate_messages(op.messages)
    provider, model_name = client._resolve(op.model, capability=COMPLETE_CAPABILITY)
    row = await asyncio.to_thread(client._row_for_request, provider.provider_key, model_name)
    _check_message_cap(client, provider, model_name, op.messages, row)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    _refuse_unsupported_options(provider, op)

    async def _attempt(attempt: int, total_wait: float) -> ChatResponse:
        _kw = _reasoning_axes_kw(op)
        _kw.update(_output_cap_kw(client, provider, model_name, op.options, row))
        resp = await provider.acomplete(_build_request(model_name, op, _kw))
        _log_success_after_retry(
            client._log, full_model, attempt, total_wait,
            usage=resp.usage,
        )
        return resp

    resp = await _retry_loop_async(
        client._log, full_model, backoff, budget, max_retries, _attempt,
        client_default_retries=client.default_retries,
    )
    await _record_and_learn_async(
        client, model_name, op.messages, resp.usage,
        tools=op.tools, format_schema=op.format_schema,
        provider_key=provider.provider_key,
        warning_fmt="acomplete() succeeded but record_usage raised: %s",
    )
    return resp

def _execute_embed_sync(client: "ClientMixin", op: "_EmbedOp") -> list[list[float]]:
    """Engine: sync embed (retry policy uniform with complete())."""
    _check_input_type(op.input_type)
    # The caller-input gate rides BEFORE resolution: a bad payload is
    # the caller's bug and must never burn provider resolution or an
    # outbound capability probe first.
    if not isinstance(op.texts, list) or not all(
            isinstance(t, str) for t in op.texts):
        # A bare string (the natural misuse) or a non-string entry
        # would surface the provider's error shape; the boundary
        # refuses the caller-input face typed.
        raise LLMKitRequestError(
            "texts must be a list of strings; got "
            f"{type(op.texts).__name__}" if not isinstance(op.texts, list)
            else f"texts carries a non-string entry at index "
            f"{next(i for i, t in enumerate(op.texts) if not isinstance(t, str))}")
    provider, model_name = client._resolve(op.model, capability=EMBED_CAPABILITY)
    _require_input_type_support(provider, op.input_type)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    # total_wait is accepted to match the shared retry loop signature;
    # unused here (no usage to log for embeds).
    def _attempt(_attempt_num: int, _total_wait: float) -> list[list[float]]:
        if op.input_type is None:
            return provider.embed(model_name, op.texts)
        return provider.embed(model_name, op.texts, input_type=op.input_type)

    return _retry_loop_sync(
        client._log, full_model, backoff, budget, max_retries, _attempt,
        client_default_retries=client.default_retries,
    )


async def _execute_embed_async(client: "AsyncLLMClient", op: "_EmbedOp") -> list[list[float]]:
    """Engine: async embed (asyncio.sleep backoff)."""
    _check_input_type(op.input_type)
    # The caller-input gate rides BEFORE resolution (the sync twin's
    # hoist law): a bad payload is the caller's bug and never burns
    # provider resolution first.
    if not isinstance(op.texts, list) or not all(
            isinstance(t, str) for t in op.texts):
        # A bare string (the natural misuse) or a non-string entry
        # would surface the provider's error shape; the boundary
        # refuses the caller-input face typed.
        raise LLMKitRequestError(
            "texts must be a list of strings; got "
            f"{type(op.texts).__name__}" if not isinstance(op.texts, list)
            else f"texts carries a non-string entry at index "
            f"{next(i for i, t in enumerate(op.texts) if not isinstance(t, str))}")
    provider, model_name = client._resolve(op.model, capability=EMBED_CAPABILITY)
    _require_input_type_support(provider, op.input_type)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    async def _attempt(_attempt_num: int, _total_wait: float) -> list[list[float]]:
        if op.input_type is None:
            return await provider.aembed(model_name, op.texts)
        return await provider.aembed(model_name, op.texts, input_type=op.input_type)

    return await _retry_loop_async(
        client._log, full_model, backoff, budget, max_retries, _attempt,
        client_default_retries=client.default_retries,
    )



def _execute_embed_images_sync(client: "ClientMixin", op: "_EmbedImagesOp") -> list[list[float]]:
    """Engine: local image embed (resolve + delegate; no retry loop)."""
    # The caller-input gate rides BEFORE resolution (the embed texts
    # hoist law): a bad payload is the caller's bug and never burns
    # provider resolution first.
    if not isinstance(op.images, list) or not all(
            isinstance(x, bytes) for x in op.images):
        # Same door law as embed texts: a non-list shape or a
        # non-bytes entry refuses typed at the engine (the provider
        # would surface a raw error deep past resolution).
        raise LLMKitRequestError(
            "embed_images() images must be a list of bytes "
            "(got a non-list or a non-bytes entry)")
    provider, model_name = client._resolve(
        op.model, capability=EMBED_CAPABILITY
    )
    return provider.embed_images(model_name, op.images)


async def _execute_embed_images_async(client: "AsyncLLMClient", op: "_EmbedImagesOp") -> list[list[float]]:
    """Engine: local image embed, async (resolve + delegate)."""
    # The caller-input gate rides BEFORE resolution (the sync twin's
    # hoist law): a bad payload is the caller's bug and never burns
    # provider resolution first.
    if not isinstance(op.images, list) or not all(
            isinstance(x, bytes) for x in op.images):
        # Same door law as embed texts: a non-list shape or a
        # non-bytes entry refuses typed at the engine (the provider
        # contract reads bytes; a raw provider error deep past
        # resolution is the escape the taxonomy refuses).
        raise LLMKitRequestError(
            "embed_images() images must be a list of bytes "
            "(got a non-list or a non-bytes entry)")
    provider, model_name = client._resolve(
        op.model, capability=EMBED_CAPABILITY
    )
    return await provider.aembed_images(model_name, op.images)


_CALLER_CAP_KEYS = ("max_tokens", "max_completion_tokens", "num_predict")


def _build_request(model_name: str, op: "_CompleteOp", extra: dict[str, Any]) -> CompletionRequest:
    """The one CompletionRequest the provider receives."""
    return CompletionRequest(
        model=model_name, messages=op.messages, options=op.options,
        format_schema=op.format_schema, tools=op.tools, tool_choice=op.tool_choice,
        seed=op.seed, stop=op.stop, **extra,
    )


def _output_cap_kw(
    client: "ClientMixin", provider: Any, model: str, options: dict[str, Any] | None = None, row: Any = None,
) -> dict[str, Any]:
    """The cap that ships: the caller's explicit max_tokens / max_completion_tokens /
    num_predict wins; else the resolved row's output cap. The ``output_cap`` keyword
    itself only goes out when the client holds a resolved row (so providers and test
    doubles without the keyword never see it).

    Logs (DEBUG, once per request build) what actually goes out and where it came from:
    ``caller`` (options carry one and it ships), ``resolved:<ladder source>`` (the row's
    cap ships), or ``no output_cap sent`` with the bundled-ladder or caller-option note
    when no row is resolved. No response field carries this.
    """
    from llmkit.output_cap import default_output_cap, output_cap_for

    # options is per-call caller input (dict or None by the door's
    # contract): a truthy non-dict would crash on options.get below
    # before any provider code runs.
    if options is not None and not isinstance(options, dict):
        raise LLMKitRequestError(
            f"options must be a dict or None; got {type(options).__name__}"
        )
    caller = next((options[k] for k in _CALLER_CAP_KEYS if options and options.get(k) is not None), None)
    row_cap = None if row is None else output_cap_for(provider.provider_key, row)
    if row_cap is not None and caller is not None:
        client._log.debug("output cap %s source=caller (%s/%s)", caller, provider.provider_key, model)
    elif row_cap is not None:
        client._log.debug(
            "output cap %s source=resolved:%s (%s/%s)", row_cap.tokens, row_cap.source, provider.provider_key, model)
    elif caller is not None:
        client._log.debug(
            "no output_cap sent (caller option %s rides options, not the output_cap keyword) (%s/%s)",
            caller, provider.provider_key, model)
    else:
        cap = default_output_cap(provider.provider_key, model)
        client._log.debug(
            "no output_cap sent (no resolved row; the bundled ladder would carry %s) (%s/%s)",
            cap.tokens, provider.provider_key, model)
    if row_cap is None:
        return {}
    return {
        "output_cap": caller if caller is not None else row_cap.tokens,
        "model_info": row,
    }


def _message_cap(override: "int | None", row: Any = None) -> "int | None":
    """The per-message byte cap. An explicit
    override wins; else BYTES_PER_TOKEN bytes per token of the resolved row's context
    window; unknown window -> None (no cap -- never a guess)."""
    if override is not None:
        return override
    window = row.context_window if row is not None else None
    return window * BYTES_PER_TOKEN if window else None


def _message_size(message: Any) -> int:
    """One message's boundary size, in bytes (the per-message read
    under the ``max_message_bytes`` cap): str content counts its
    utf-8 length, blocks count their field encodings, and a
    tool-use input and its provider_data (which rides the wire
    verbatim) count their JSON serialization (a
    non-serializable face refuses typed, not with raw TypeError,
    while the cap is in force)."""
    import json as _json
    from llmkit.messages import ImageBlock, TextBlock, ToolResultBlock, ToolUseBlock
    content = message.content
    if isinstance(content, str):
        return len(content.encode("utf-8"))
    total = 0
    for b in content:
        if isinstance(b, TextBlock):
            total += len(b.text.encode("utf-8"))
        elif isinstance(b, ImageBlock):
            total += len(b.data)
        elif isinstance(b, ToolResultBlock):
            total += len(b.content.encode("utf-8"))
        elif isinstance(b, ToolUseBlock):
            # A non-serializable tool input is a caller contract
            # violation: refuse typed when a cap is in force instead
            # of letting json.dumps raise raw TypeError from a
            # size-measurement helper; without a cap the message
            # serializes first and meets the raw error at the wire.
            try:
                total += len(_json.dumps(b.input).encode("utf-8"))
                if b.provider_data is not None:
                    # provider_data rides the wire verbatim (the
                    # boundary's own law), so the cap counts its bytes.
                    total += len(_json.dumps(b.provider_data).encode("utf-8"))
            except (TypeError, ValueError, RecursionError) as e:
                from llmkit.errors import LLMKitRequestError

                raise LLMKitRequestError(
                    f"tool input is not JSON-serializable: {e}"
                ) from e
    return total


def _check_message_cap(
    client: "ClientMixin", provider: Any, model: str, messages: Any, row: Any = None,
) -> None:
    """Refuse an oversize message at the boundary, before any wire call."""
    cap = _message_cap(client._max_message_bytes, row)
    if cap is None:
        return
    from llmkit.errors import LLMKitRequestTooLargeError
    for i, m in enumerate(messages):
        size = _message_size(m)
        if size > cap:
            detail = (
                "ClientConfig.max_message_bytes; raise it to allow this"
                if client._max_message_bytes is not None
                else "derived from the model context window; override with "
                "ClientConfig.max_message_bytes"
            )
            raise LLMKitRequestTooLargeError(
                f"messages[{i}] is {size} bytes; exceeds the message cap {cap} ({detail})"
            )


def _check_audio_cap(client: "ClientMixin", audio: "bytes | list[bytes]") -> None:
    """Refuse oversize audio at the boundary,
    before provider resolution. The cap is ``ClientConfig.max_audio_bytes``."""
    cap = client._max_audio_bytes
    items = audio if isinstance(audio, list) else [audio]
    for i, item in enumerate(items):
        if not isinstance(item, bytes):
            from llmkit.errors import LLMKitRequestError
            label = f"audio[{i}]" if isinstance(audio, list) else "audio"
            raise LLMKitRequestError(
                f"{label} must be bytes; got {type(item).__name__} "
                f"(the audio doors take raw bytes)"
            )
        if len(item) > cap:
            from llmkit.errors import LLMKitRequestTooLargeError
            label = f"audio[{i}]" if isinstance(audio, list) else "audio"
            raise LLMKitRequestTooLargeError(
                f"{label} is {len(item)} bytes; exceeds max_audio_bytes="
                f"{cap} (raise ClientConfig.max_audio_bytes to allow it)"
            )


def _execute_transcribe_sync(client: "ClientMixin", op: "_TranscribeOp") -> "TranscriptionResult | list[TranscriptionResult]":
    """Engine: local transcription (resolve + delegate; no retry loop)."""
    _check_audio_cap(client, op.audio)
    provider, model_name = client._resolve(
        op.model, capability=TRANSCRIBE_CAPABILITY
    )
    options: dict[str, Any] | None = None
    if op.language is not None:
        options = {"language": op.language}
    return provider.transcribe(model_name, op.audio, options=options)


async def _execute_transcribe_async(client: "AsyncLLMClient", op: "_TranscribeOp") -> "TranscriptionResult | list[TranscriptionResult]":
    """Engine: local transcription, async (resolve + delegate)."""
    _check_audio_cap(client, op.audio)
    provider, model_name = client._resolve(
        op.model, capability=TRANSCRIBE_CAPABILITY
    )
    options: dict[str, Any] | None = None
    if op.language is not None:
        options = {"language": op.language}
    return await provider.atranscribe(model_name, op.audio, options=options)


def _speak_options(op: "_SpeakOp") -> dict[str, float] | None:
    """The per-render knobs that were actually set. A knob the caller
    left unset does not ride: the provider treats an absent knob as
    its engine default, never as an explicit 'unset' override."""
    # The engine boundary: the CLI parses float knobs (argparse
    # type=float), but a library caller builds _SpeakOp directly -- a
    # non-numeric knob (or a bool flag) refuses typed here, never as
    # a piper-side conversion error.
    knobs: dict[str, float] = {}
    if op.speed is not None:
        knobs["speed"] = op.speed
    if op.volume is not None:
        knobs["volume"] = op.volume
    if op.sentence_pause_s is not None:
        knobs["sentence_pause_s"] = op.sentence_pause_s
    if op.comma_pause_s is not None:
        knobs["comma_pause_s"] = op.comma_pause_s
    for knob_name, knob_value in (
        ("speed", op.speed),
        ("volume", op.volume),
        ("sentence_pause_s", op.sentence_pause_s),
        ("comma_pause_s", op.comma_pause_s),
    ):
        if knob_value is not None and not (
                isinstance(knob_value, float)
                or (isinstance(knob_value, int)
                    and not isinstance(knob_value, bool))):
            # The library numeric law: float knobs want int-not-bool
            # accepted (an int is a whole float); bool is a flag and
            # stays refused.
            raise LLMKitRequestError(
                f"synthesis knob {knob_name!r} must be a float, got "
                f"{type(knob_value).__name__}"
            )
    return knobs or None


def _execute_speak_sync(
    client: "ClientMixin", op: "_SpeakOp",
) -> "SynthesisResult":
    """Engine: local synthesis (resolve + delegate; no retry loop)."""
    provider, model_name = client._resolve(
        op.model, capability=SPEAK_CAPABILITY
    )
    if not isinstance(op.text, str) or not op.text:
        # The engine is the last caller-input door speak has: a
        # non-string text is the boundary's typed refusal, not a
        # provider-internal TypeError deep past resolution.
        raise LLMKitRequestError(
            f"speak() text must be a non-empty string, got "
            f"{type(op.text).__name__}")
    return provider.speak(
        model_name, op.text, options=_speak_options(op)
    )


async def _execute_speak_async(
    client: "AsyncLLMClient", op: "_SpeakOp",
) -> "SynthesisResult":
    """Engine: local synthesis, async (resolve + delegate)."""
    provider, model_name = client._resolve(
        op.model, capability=SPEAK_CAPABILITY
    )
    if not isinstance(op.text, str) or not op.text:
        # The engine is the last caller-input door speak has: a
        # non-string text is the boundary's typed refusal, not a
        # provider-internal TypeError deep past resolution.
        raise LLMKitRequestError(
            f"speak() text must be a non-empty string, got "
            f"{type(op.text).__name__}")
    return await provider.aspeak(
        model_name, op.text, options=_speak_options(op)
    )


def _refuse_unsupported_options(provider: Any, op: "_CompleteOp") -> None:
    """Refuse, before any wire call, a per-call knob the provider never declared
    support for: any non-None ``reasoning`` needs ``capabilities.reasoning`` and
    any non-None ``structured_output`` needs ``capabilities.structured_output_override``.
    One guard for all four engines, so a silently ignored knob (or a TypeError from a
    provider signature that lacks it) never reaches the wire."""
    from llmkit.errors import LLMKitNotSupportedError
    from llmkit.capabilities import capabilities_of

    if op.reasoning is not None \
            and not capabilities_of(provider).reasoning:
        raise LLMKitNotSupportedError(
            provider=provider.provider_key,
            capability="reasoning",
            hint=f"the {provider.provider_key} provider does not "
                 f"support reasoning",
        )
    if op.structured_output is not None \
            and not capabilities_of(provider).structured_output_override:
        raise LLMKitNotSupportedError(
            provider=provider.provider_key,
            capability="structured_output",
            hint=f"the {provider.provider_key} provider does not accept the "
                 f"structured_output override",
        )


def _reasoning_axes_kw(op: "_CompleteOp") -> dict[str, Any]:
    """The reasoning axes and the structured_output override ride
    ONLY when set (providers and test doubles whose signatures
    predate these kwargs never see them). One home for every call path --
    complete, acomplete, both streams."""
    kw: dict[str, Any] = {}
    if op.reasoning is not None:
        kw["reasoning"] = op.reasoning
    if op.include_reasoning is not None:
        kw["include_reasoning"] = op.include_reasoning
    if op.structured_output is not None:
        kw["structured_output"] = op.structured_output
    return kw


def _stamp_reasoning_info(
    provider: Any, model_name: str, op: "_CompleteOp", chunk: StreamChunk, row: Any,
) -> None:
    """Stamp ReasoningInfo on the final, non-truncated chunk of a stream
    opened with a reasoning level. tokens = the final usage's reasoning_tokens
    (the thinking subset of output_tokens); None when not reported."""
    if op.reasoning is None or not chunk.final or chunk.truncated:
        return
    from llmkit.diagnostics import log_warning
    from llmkit.reasoning import resolve_reasoning
    from llmkit.types import ReasoningInfo

    resolved = resolve_reasoning(provider.provider_key, model_name, op.reasoning, row)
    if resolved is None:
        return
    if resolved.warning:
        log_warning(resolved.warning)
    tokens = (chunk.usage or {}).get("reasoning_tokens")
    chunk.reasoning_info = ReasoningInfo(
        requested=resolved.requested,
        native=resolved.native,
        exact=resolved.exact,
        rung=resolved.rung,
        tokens=tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None,
    )


def _execute_complete_stream_sync(
    client: "LLMClient", op: "_CompleteOp",
) -> Iterator[StreamChunk]:
    """Engine: sync streaming complete (generator
    passthrough, no buffering).

    Eager part (validate -> resolve -> retry params) runs at the
    call, so a bad message list or unknown model raises from the
    call itself; the returned generator carries only the stream
    mechanics (first-chunk retry, session policy, clean-exit usage).
    """
    validate_messages(op.messages)
    provider, model_name = client._resolve(op.model, capability=COMPLETE_CAPABILITY)
    _refuse_unsupported_options(provider, op)
    row = client._row_for_request(provider.provider_key, model_name)
    _check_message_cap(client, provider, model_name, op.messages, row)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    def _wrap() -> Iterator[StreamChunk]:
        # The stream error policy, partial-text
        # accumulation, and clean-exit usage recording live in
        # the shared _StreamSession; this generator keeps only
        # the sync mechanics (yield / for / gen.close()).
        gen = None
        session = _StreamSession(
            provider.provider_key, model_name,
            max_stream_text=client._max_stream_text,
        )
        try:
            # Retry the initial HTTP request only.
            # _retry_first_chunk_sync closes the abandoned
            # generator on every failed attempt and retries
            # only until the first chunk is obtained; mid-stream
            # errors are not retried.
            gen, first_chunk = _retry_first_chunk_sync(
                client._log, full_model, backoff, budget, max_retries,
                open_stream=lambda: provider.complete_stream(_build_request(
                    model_name, op,
                    {**_reasoning_axes_kw(op), **_output_cap_kw(client, provider, model_name, op.options, row)},
                )),
                exhausted_log=lambda e: client._log.warning(
                    "%s stream failed after %d retries: %s",
                    full_model, max_retries, e,
                ),
                budget_exhausted_log=lambda e: client._log.warning(
                    "%s stream budget exhausted: %s",
                    full_model, e,
                ),
                client_default_retries=client.default_retries,
            )
            # First chunk obtained -- stream is live. From here to
            # the inner finally, any raise must still close gen:
            # the pre-yield stamping carries its own guard and the
            # outer finally is the backstop.
            try:
                _stamp_reasoning_info(provider, model_name, op, first_chunk, row)
                session.note_chunk(first_chunk)
            except BaseException:
                gen.close()
                raise
            try:
                yield first_chunk
                for chunk in gen:
                    _stamp_reasoning_info(provider, model_name, op, chunk, row)
                    session.note_chunk(chunk)
                    yield chunk
                # The for-loop exhausted without an exception --
                # the stream completed normally.
                session.mark_clean_exit()
            finally:
                # Close the live generator on consumer early break
                # (or an in-consumer exception); otherwise the
                # httpx connection leaks until GC. Idempotent: an
                # already-closed generator tolerates close().
                gen.close()
        except Exception as e:
            # The wrap policy lives in the session: passthrough
            # types re-raise bare; everything else is wrapped in
            # LLMKitStreamError with partial_text (cause preserved).
            wrapped = session.wrap_error(e)
            if wrapped is e:
                raise
            raise wrapped from e
        finally:
            # Backstop: if the pre-yield stamping raised, the inner
            # finally never entered and gen is still live.
            if gen is not None:
                gen.close()
            # Record usage only on a clean exit; the recording
            # itself must never raise into the caller's finally.
            usage = session.usage_to_record()
            if usage:
                _record_and_learn_sync(
                    client, model_name, op.messages, usage,
                    tools=op.tools, format_schema=op.format_schema,
                    provider_key=provider.provider_key,
                    warning_fmt="stream completed but record_usage raised: %s",
                )
    return _wrap()


def _execute_complete_stream_async(
    client: "AsyncLLMClient", op: "_CompleteOp",
) -> AsyncIterator[StreamChunk]:
    """Engine: async streaming complete (generator
    passthrough, no buffering). Mirror of the sync engine; the
    eager part runs at the call (including the explicit-cap override
    refuse -- it needs no I/O), the async generator carries the
    async mechanics (first-chunk retry, async-for, aclose)."""
    validate_messages(op.messages)
    provider, model_name = client._resolve(op.model, capability=COMPLETE_CAPABILITY)
    _refuse_unsupported_options(provider, op)
    # The EXPLICIT-override cap runs eagerly at the call (row=None --
    # it needs no I/O): an oversize message under max_message_bytes
    # refuses from the call itself. The row-derived cap still rides
    # the generator's first iteration (it needs the resolved row,
    # which the async engine does not pay for at call time).
    _check_message_cap(client, provider, model_name, op.messages, row=None)
    max_retries, budget, backoff, full_model = client._resolve_retry(
        op.retries, op.retry_budget, op.retry_backoff, provider, model_name
    )

    async def _wrap() -> AsyncIterator[StreamChunk]:
        # Mirror of the sync wrapper -- the shared
        # policy lives in _StreamSession; this generator carries the
        # async mechanics plus the row I/O and the row cap face.
        row = await asyncio.to_thread(client._row_for_request, provider.provider_key, model_name)
        # The row-derived cap face stays here (first next/__anext__):
        # resolving the row round-trips the provider, an I/O wait an
        # async call must not absorb.
        _check_message_cap(client, provider, model_name, op.messages, row)
        agen = None
        session = _StreamSession(
            provider.provider_key, model_name,
            max_stream_text=client._max_stream_text,
        )
        try:
            # Retry the initial HTTP request only.
            # _retry_first_chunk_async closes the abandoned async
            # generator on every failed attempt and retries only
            # until the first chunk is obtained.
            agen, first_chunk = await _retry_first_chunk_async(
                client._log, full_model, backoff, budget, max_retries,
                open_stream=lambda: provider.acomplete_stream(_build_request(
                    model_name, op,
                    {**_reasoning_axes_kw(op), **_output_cap_kw(client, provider, model_name, op.options, row)},
                )),
                exhausted_log=lambda e: client._log.warning(
                    "%s async stream failed after %d retries: %s",
                    full_model, max_retries, e,
                ),
                budget_exhausted_log=lambda e: client._log.warning(
                    "%s async stream budget exhausted: %s",
                    full_model, e,
                ),
                client_default_retries=client.default_retries,
            )
            # First chunk obtained. The stream is live: any raise
            # from here to the inner finally must still aclose
            # agen -- the pre-yield stamping carries its own guard
            # and the outer finally is the backstop.
            try:
                _stamp_reasoning_info(provider, model_name, op, first_chunk, row)
                session.note_chunk(first_chunk)
            except BaseException:
                await agen.aclose()
                raise
            try:
                yield first_chunk
                async for chunk in agen:
                    _stamp_reasoning_info(provider, model_name, op, chunk, row)
                    session.note_chunk(chunk)
                    yield chunk
                # The async-for exhausted without an exception --
                # the stream completed normally.
                session.mark_clean_exit()
            finally:
                # Close the live async generator on consumer
                # early break so the httpx connection is not
                # leaked until GC. Idempotent: a closed async
                # generator tolerates aclose().
                await agen.aclose()
        except Exception as e:
            # The wrap policy lives in the session (shared with
            # the sync path).
            wrapped = session.wrap_error(e)
            if wrapped is e:
                raise
            raise wrapped from e
        finally:
            # Backstop: if the pre-yield stamping raised, the inner
            # finally never entered and agen is still live.
            if agen is not None:
                await agen.aclose()
            # Record usage only on a clean exit; the recording
            # itself must never raise into the caller's finally.
            usage = session.usage_to_record()
            if usage:
                await _record_and_learn_async(
                    client, model_name, op.messages, usage,
                    tools=op.tools, format_schema=op.format_schema,
                    provider_key=provider.provider_key,
                    warning_fmt="stream completed but record_usage raised: %s",
                )
    return _wrap()
