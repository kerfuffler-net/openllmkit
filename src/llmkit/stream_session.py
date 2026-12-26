"""Stream-session state: partial-text accumulation, the spec-096 error
policy, and the record-usage-only-on-clean-exit rule.

``_StreamSession`` is shared
by the sync and async stream wrappers in ``llmkit.client`` --
everything that is not sync/async mechanics lives here,
single-sourced (spec 096). The generators keep only their mechanics:
yield vs async-for, ``gen.close()`` vs ``await agen.aclose()``, and
sync vs async usage recording.
"""

from __future__ import annotations

from typing import Any

from llmkit.constants import DEFAULT_MAX_STREAM_TEXT
from llmkit.errors import (
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitLifecycleError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
    LLMKitRequestError,
    LLMKitStreamError,
    LLMKitStreamTextOverflowError,
    LLMKitStreamTimeoutError,
)
from llmkit.types import StreamChunk

class _StreamSession:
    """Shared state + error policy for the sync/async stream wrappers.

    Everything that is not sync/async mechanics lives here,
    single-sourced:

    - partial-text accumulation (spec 096) and last-chunk tracking;
    - the spec-096 error policy (``wrap_error``): ``LLMKitStreamError``,
      ``LLMKitAuthError``, ``LLMKitRateLimitError``, ``LLMKitNotSupportedError``,
      ``LLMKitQuotaError``, ``LLMKitRequestError``,
      ``LLMKitConfigurationError``, and ``LLMKitLifecycleError`` pass
      through unwrapped so callers can catch them specifically
      (caller-fixable faults keep their type); everything else becomes
      ``LLMKitStreamError`` with ``partial_text`` attached;
    - clean-exit tracking and the record-usage-only-on-clean-exit
      rule (``usage_to_record``): a mid-stream failure must not
      record the stale/partial usage of the last chunk before the
      error.

    The generators keep only their mechanics: yield vs async-for,
    ``gen.close()`` vs ``await agen.aclose()``, and sync vs async
    usage recording.
    """

    __slots__ = (
        "provider_key", "model_name", "last_chunk", "_text_parts", "_total",
        "max_stream_text", "clean_exit",
    )

    def __init__(
        self,
        provider_key: str,
        model_name: str,
        max_stream_text: int | None = DEFAULT_MAX_STREAM_TEXT,
    ) -> None:
        self.provider_key = provider_key
        self.model_name = model_name
        self.last_chunk: StreamChunk | None = None
        # The aggregate streamed-text cap (chars): the runaway
        # tool-loop guard. None = unbounded.
        self.max_stream_text = max_stream_text
        self._total = 0
        # Accumulate chunk text in a list and join at the end. `self.
        # partial_text += chunk.text` per chunk is O(n^2) -- each
        # concatenation reallocates and copies the whole buffer, a
        # measurable hotspot on long streams (multi-thousand-token
        # responses, tool-use loops that re-enter the stream wrapper).
        # A list append + single join at the end is amortized O(n).
        self._text_parts: list[str] = []
        # Must be False from construction (not first assigned inside
        # the stream body) so the immediate-error path -- the
        # provider raising before the first chunk -- reads a defined
        # value in usage_to_record().
        self.clean_exit = False

    def mark_clean_exit(self) -> None:
        """The wrapped provider stream completed without an exception."""
        self.clean_exit = True

    @property
    def partial_text(self) -> str:
        """Accumulated stream text (read-only view of the buffer)."""
        return "".join(self._text_parts)

    def note_chunk(self, chunk: StreamChunk) -> None:
        """Track a yielded chunk: last-chunk + partial-text accumulation."""
        self.last_chunk = chunk
        if chunk.text:
            self._text_parts.append(chunk.text)
            self._total += len(chunk.text)
            if (
                self.max_stream_text is not None
                and self._total > self.max_stream_text
            ):
                raise LLMKitStreamTextOverflowError(
                    self.provider_key,
                    f"stream text exceeded max_stream_text="
                    f"{self.max_stream_text} chars (aggregate)",
                    partial_text=self.partial_text,
                )

    def wrap_error(self, error: Exception) -> Exception:
        """Apply the spec-096 error policy; return the error to raise.

        Returns the SAME exception object for the typed stream/auth
        errors (the caller re-raises it bare, preserving its traceback
        and identity) -- ``LLMKitStreamTimeoutError``, ``LLMKitStreamError``,
        ``LLMKitAuthError``, ``LLMKitRateLimitError``, ``LLMKitNotSupportedError``,
        ``LLMKitQuotaError`` -- attaching the session's accumulated
        ``partial_text`` to the stream errors in place, merged after
        the session's accumulated buffer: the payload reads
        chronologically -- the text the caller already saw, then the
        provider's own unyielded copy -- so neither recovery source
        is lost. A mid-stream 401 is an auth problem, not a stream
        problem -- wrapping it would hide the type from
        ``except LLMKitAuthError`` handlers; ``LLMKitQuotaError`` is equally
        actionable (operator intervention) and must not be hidden
        either.

        Caller-fixable faults pass through typed (the wrapper does not
        own them): ``LLMKitRequestError``, ``LLMKitConfigurationError``,
        and ``LLMKitLifecycleError`` ride non-retryable to the caller,
        so a permanent input error never burns the retry budget as a
        status-None stream error.

        Everything else -- typed provider-family members outside the
        pass-through lists (``LLMKitProviderError`` itself and its
        other subclasses, e.g. a ``LLMKitMalformedResponseError``
        raised mid-stream) as well as untyped exceptions
        (``httpx.Timeout``, ``json.JSONDecodeError``, transport
        errors) -- is wrapped in a NEW ``LLMKitStreamError`` with
        ``partial_text``; the call site preserves the original as
        ``__cause__``, so the typed identity stays recoverable off
        the chain. The wrapped stream error carries the ORIGINAL
        provider status and any declared retryability on the original
        (the retry classifier reads the truth: a permanent 4xx stays
        non-retryable, a transport face keeps its retryable read, a
        declared non-retryable deterministic bug stays non-retryable).
        The stream boundary reports stream failures: a
        caller needing the original type reads the cause.
        """
        if isinstance(error, (LLMKitStreamTimeoutError, LLMKitStreamError)):
            # The provider raised the typed stream error mid-stream. It
            # cannot track yielded text, so merge the session's
            # accumulated buffer with its own unyielded copy in place,
            # chronological order: the yielded text the caller saw
            # first, then the unyielded suffix (``or ''`` takes a
            # provider that left its copy unset) -- the caller recovers
            # everything produced before the failure, uncapped (the
            # recovery payload is content, not an error message). Returning the same
            # object (rather than reconstructing) preserves the original
            # identity, args, subclass attributes, and traceback; the
            # call site sees ``wrapped is e`` and re-raises bare. It also
            # avoids the double ``[provider]`` prefix that a
            # ``str(error)``-based reconstruction would add (the
            # StreamTimeout error string already carries it).
            if getattr(error, "_llmkit_merged_once", False):
                # Merged exactly once on a prior session: the identity
                # the caller pinned stays, and neither the text nor
                # the traceback re-touches (a reused scripted error
                # never accumulates session buffers). The first
                # session's merged payload stays the recovery face.
                return error
            error.partial_text = self.partial_text + (
                error.partial_text or "")
            # The merge stamps its instance (an exception carries its
            # own __dict__): a scripted error reused across streams
            # merges at most once, identity by construction -- no
            # hash/equality face or module-side table rides the
            # check, and a fresh instance is unstamped and merges.
            error._llmkit_merged_once = True
            return error
        if isinstance(
            error,
            (LLMKitAuthError, LLMKitRateLimitError, LLMKitNotSupportedError, LLMKitQuotaError),
        ):
            # Returned as-is: their type is what the caller catches.
            return error
        if isinstance(
            error,
            (LLMKitRequestError, LLMKitConfigurationError, LLMKitLifecycleError),
        ):
            # The wrapper does not own these: a caller-fixable input,
            # configuration, or lifecycle fault passes through typed,
            # never as a status-None stream error the retry table
            # would call retryable.
            return error
        original_status = (
            error.status if isinstance(error, LLMKitProviderError) else None
        )
        original_declared = (
            getattr(error, "retryable", None)
            if isinstance(error, LLMKitProviderError) else None
        )
        wrap = LLMKitStreamError(
            self.provider_key, original_status,
            f"stream error: {error}",
            # The recovery payload rides whole: the session buffer is
            # the caller's recovery face (content, never capped).
            partial_text=self.partial_text,
        )
        # A declared classification on the original rides the wrap:
        # the retry decision reads the truth, not the status alone.
        if original_declared is not None:
            wrap.retryable = original_declared
        return wrap

    def usage_to_record(self) -> dict[str, Any] | None:
        """Usage to record at stream end, or None.

        Only a clean exit (the generator exhausted without an
        exception) with a usage-bearing last chunk produces a value;
        a mid-stream failure returns None so stale/partial usage is
        never recorded.
        """
        if self.clean_exit and self.last_chunk is not None and self.last_chunk.usage:
            return self.last_chunk.usage
        return None

