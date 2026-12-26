"""Shared streaming lifecycle state.

The shared-template providers' sync and async streaming methods
(Anthropic, OpenAI, vLLM, openai-responses, Ollama, Gemini) share one
:class:`StreamLifecycle` state machine so the sync and async paths
cannot drift:

- ``clean_exit`` / ``errored`` tracking
- the ``finally`` contract: yield a ``truncated=True`` chunk when the
  stream ends without a clean terminator AND no typed error was
  raised
- the ``ReadTimeout`` -> ``LLMKitStreamTimeoutError`` mapping (spec 095)

The provider-specific parts (SSE line parsing, event dispatch, tool-
call buffering, final-chunk construction) stay in the provider's
streaming methods, because they genuinely differ between providers
(Anthropic named SSE events vs OpenAI ``data:`` lines vs Ollama
newline-JSON) and between sync/async transport primitives.
"""

from __future__ import annotations

import dataclasses
import sys

import httpx
from typing import TYPE_CHECKING, Any

from llmkit.errors import LLMKitStreamTimeoutError
from llmkit.types import CANONICAL_USAGE_KEYS

if TYPE_CHECKING:
    from llmkit.types import StreamChunk, ToolCall


class StreamLifecycle:
    """Shared streaming-loop invariant state.

    Instantiate one per streaming call; the provider's sync or async
    streaming method populates ``stop_reason`` / ``final_usage`` as
    it reads events, sets :meth:`mark_clean_exit` when it sees the
    terminator, and calls :meth:`truncated_final_chunk` in its
    ``finally`` block.

    The sync and async paths use the identical state machine, so the
    truncated-chunk contract (and the suppression on the error path)
    is enforced in one place.
    """

    def __init__(self, provider_key: str) -> None:
        self.provider_key = provider_key
        self.clean_exit = False
        self.errored = False
        # Set True when the consumer abandons the generator early (break,
        # token budget, cancellation). The finally block must NOT yield the
        # truncated marker in that case -- yielding inside a finally while
        # GeneratorExit is in flight raises RuntimeError('generator ignored
        # GeneratorExit'). The provider's finally checks this before yielding.
        self.early_closed = False
        self.stop_reason: str | None = None
        # Provider-native stop details (an anthropic refusal carries
        # {"type", "category", "explanation"}); rides beside
        # stop_reason so the pairing never splits.
        self.stop_details: dict[str, Any] | None = None
        self.final_usage: dict[str, Any] | None = None
        # Usage carried by Anthropic's ``message_start``
        # event (the input side of Anthropic's split usage).
        # ``merge_initial_usage`` combines this with
        # the ``message_delta`` usage before the final chunk is emitted.
        self.initial_usage: dict[str, Any] | None = None

    def mark_clean_exit(self) -> None:
        """The stream reached its terminator ([DONE] / message_stop)."""
        self.clean_exit = True

    def mark_stop_reason(self, stop_reason: str | None) -> None:
        """Record the provider's normalized finish/stop reason."""
        self.stop_reason = stop_reason

    def mark_stop_details(self, stop_details: dict[str, Any] | None) -> None:
        """Record the provider-native stop details (refusal category
        and explanation; no normalization -- these are informational
        passthrough, like ``raw``)."""
        self.stop_details = stop_details

    def mark_initial_usage(self, usage: dict[str, Any] | None) -> None:
        """Record the ``message_start`` usage (input side of the split)."""
        self.initial_usage = usage

    def mark_final_usage(self, usage: dict[str, Any] | None) -> None:
        """Record the terminal event's usage (the final-chunk usage)."""
        self.final_usage = usage

    def merge_initial_usage(self, delta_usage: dict[str, Any] | None) -> dict[str, Any] | None:
        """Combine the ``message_start`` usage (input_tokens)
        with the ``message_delta`` usage (output_tokens).

        Anthropic's streaming protocol splits usage across two events:
        ``message_start`` carries ``usage.input_tokens`` (the prompt), and
        ``message_delta`` carries ``usage.output_tokens`` (the completion).
        The merge takes input_tokens from the initial usage and
        output_tokens from the delta usage, falling back to either
        side's value when the other is missing.

        The merged dict carries the union of both usages' keys, falling
        back to the full five-key canonical set (``CANONICAL_USAGE_KEYS``
        in ``llmkit.types``) so a consumer that reads a specific key
        never hits a missing entry; with no usage on either side the
        merged result is ``None``.

        ``delta_usage`` (the message_delta usage) wins over
        ``initial_usage`` on key conflicts -- the delta is the later event
        and carries the authoritative completion-side counts.
        """
        if self.initial_usage is None and delta_usage is None:
            return None
        # Canonical key set (single source of truth in llmkit.types).
        canonical = CANONICAL_USAGE_KEYS
        # Union of both usages' keys so no key is silently dropped.
        keys = set(canonical)
        keys.update((self.initial_usage or {}).keys())
        keys.update((delta_usage or {}).keys())
        merged: dict[str, Any] = {}
        for key in keys:
            delta_val = (delta_usage or {}).get(key)
            initial_val = (self.initial_usage or {}).get(key)
            # Delta (later event) wins on conflict; fall back to initial.
            merged[key] = delta_val if delta_val is not None else initial_val
        return merged

    def mark_early_closed(self) -> None:
        """The consumer abandoned the generator before a clean terminator.

        Set from the provider's ``finally`` when it detects it is running
        under GeneratorExit (early close). Suppresses the truncated-chunk
        yield so we do not yield from a finally while GeneratorExit is in
        flight, which would raise
        ``RuntimeError('generator ignored GeneratorExit')``.
        """
        self.early_closed = True

    def mark_errored(self) -> None:
        """A typed error was raised mid-stream; suppress the
        truncated-chunk yield so the caller sees the exception, not
        a partial chunk too."""
        self.errored = True

    def note_finally_exception(self) -> None:
        """Record the active exception as the stream's exit cause.

        Call from the streaming generator's ``finally`` block. The
        full contract:

        - no active exception: nothing to record (normal flow; the
          truncated-chunk decision falls through to clean_exit/errored);
        - ``GeneratorExit`` (consumer abandoned): early-closed -- the
          truncated marker must not be yielded (yielding from a finally
          under GeneratorExit raises RuntimeError);
        - any other active ``Exception``: errored -- the caller is about
          to see that exception, so the marker is noise. Defensive:
          the ``except Exception`` handler usually marks this already;
        - any other active ``BaseException`` (KeyboardInterrupt,
          SystemExit, asyncio.CancelledError): early-closed -- the
          ``except Exception`` handler did NOT run for these, and yielding
          a truncated chunk during cancellation/keyboard-interrupt masks
          the real exit; the finally must suppress it.

        Idempotent by the set-once marks: a second call on the same
        lifecycle overwrites the same flag with the same value
        (mark_early_closed / mark_errored), so the template's
        ``finally`` block and the final-chunk rebuild
        (``_openai_stream_final``) may both call it on the same
        lifecycle -- both run inside the same active-exception window;
        the exc_type gate classifies, the set-once marks de-duplicate.
        """
        exc_type = sys.exc_info()[0]
        if exc_type is None:
            return
        if exc_type is GeneratorExit or not issubclass(exc_type, Exception):
            self.mark_early_closed()
        else:
            self.mark_errored()

    def read_timeout_error(self, e: httpx.ReadTimeout) -> LLMKitStreamTimeoutError:
        """Map a ReadTimeout to :class:`LLMKitStreamTimeoutError` (spec 095).

        The per-event read timeout is wired through a
        per-request ``httpx.Timeout(read=stream_timeout)`` on every
        streaming call (default 900s). httpx applies the read
        timeout between chunks at the socket level (verified
        empirically), so a stalled stream raises ReadTimeout and is
        mapped here to the typed error instead of letting the httpx
        exception leak out. First-chunk timeouts ride the normal
        retry loop (transport error); mid-stream timeouts are not
        retried. The client-level wrapper (spec 096) attaches the
        accumulated partial text before the caller sees it.
        """
        self.errored = True
        return LLMKitStreamTimeoutError(
            self.provider_key,
            f"stream read timeout: {e}",
        )

    def truncated_final_chunk(
        self,
        tool_calls: "list[ToolCall] | None" = None,
    ) -> "StreamChunk | None":
        """Build the final ``truncated=True`` chunk if the stream did
        not end cleanly and no typed error was raised.

        Returns ``None`` when no chunk should be yielded (clean exit
        or error path) -- the template owns the after-finally yield
        (the provider's ``finally`` builds; the template forwards),
        and an early close unwinds on GeneratorExit before that
        marker yield: nothing is forwarded on the close face.

        The marker unconditionally carries ``final=True``:
        a truncation IS a stream-end condition, so a consumer
        doing ``break when chunk.final`` stops after it. The
        signature carries no marker override: a call site reaching
        this builder emits a terminal marker, never a mid-stream
        one. It carries ``finish_reason=None`` (and
        ``stop_details=None``, by the pairing law): a truncated
        stream never reads as a natural end, so a stop reason
        observed mid-stream does not ride the marker. Usage still
        rides when the provider reported it.
        """
        if self.clean_exit or self.errored or self.early_closed:
            return None
        from llmkit.types import StreamChunk

        # Every call riding the truncated marker was flushed under an
        # abnormal end -- its parse tree may be incomplete. The marker
        # rides each ToolCall (one home for every streaming call) so an
        # executor can see the truncation instead of trusting a
        # half-formed call.
        # The marker rides copies of the caller's calls: the
        # chunk is the only face that carries truncated=True --
        # the caller's list stays pristine (its calls may be
        # logged or replayed elsewhere).
        marked = [
            dataclasses.replace(tc, truncated=True)
            for tc in tool_calls or []
        ]
        # The marker's law (types.py, StreamChunk.truncated): a
        # truncated stream never reads as a natural end -- a stop
        # reason the provider observed mid-stream must NOT ride the
        # marker, or consumers classify the cut as a complete
        # response. The pairing law keeps stop_details beside it;
        # usage still rides when reported.
        return StreamChunk(
            text="",
            finish_reason=None,
            stop_details=None,
            usage=self.final_usage,
            tool_calls=marked,
            truncated=True,
            final=True,
        )