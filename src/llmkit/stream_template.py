"""The shared streaming method skeleton.

Every provider's sync/async streaming pair ran the same wrapper
scaffolding -- HTTP context entry, the 4xx body read, the pump
drive, the ReadTimeout -> LLMKitStreamTimeoutError mapping, the
transport-error wraps, the pump close, and the truncated-chunk
finally -- in ~200-line near-identical twins. That scaffolding drifted in
three separate classes (the generator close, the 4xx body guard,
the pump close). This module owns the
skeleton ONCE; the providers own only what genuinely differs (the
streaming 4xx response is rebuilt header-less on purpose: no mapper
reads them, and a carried stale content-length would lie -- the sync
path's original-response 4xx handoff is the headerful face):

- preflight (validation specifics, gates, payload build, URL)
  stays in the provider's method body -- it is lazy under the
  generator, matching the existing pins;
- the per-event step function (wire semantics, accumulation)
  is the provider's, shared with its twin, passed as a hook;
- the final-chunk contract closure is the provider's (OpenAI
  flushes in-flight tool calls via its `_openai_stream_final`
  helper; the others build from their pending lists).

Two variants, sync and async -- the same shape as ``retry.py``:
async primitives cannot be driven from sync code, so there is no
clean single-body parameterization (the retry.py precedent,
deadlock-verified). The two bodies below are intentionally
parallel; the step functions and lifecycle they share are
single-sourced in :mod:`llmkit.stream_pump` and
:mod:`llmkit.stream_lifecycle`.

Design notes (the decisions this template locks in):

- **Context entry inside the try.** httpx sends the request on
  context entry, so connect/TLS/DNS errors must occur inside
  the outer try to map to ``LLMKitProviderError`` ("transport error:
  ...") -- never leak raw httpx exceptions. Both wrap
  points keep the same type + message; the tier difference
  lives in WHERE they raise, not in WHAT they raise).
- **The bounded read-body idiom, adopted for all providers.** On a
  4xx, read the body for the error message, but a failed read
  must not discard the known status code -- guard it and raise
  the typed error from the response as-is.
- **ReadTimeout maps at the OUTER level**: a
  read timeout during the pump OR during context entry is a
  :class:`LLMKitStreamTimeoutError` (spec 095); mid-stream transport
  failures map to ``LLMKitProviderError``.
- **The pump generator is closed in a finally**: every exit
  path -- clean, errored, or
  consumer-abandoned -- closes the pump so the underlying
  line iterator unwinds exactly once. No per-except-arm closes.
- **The truncated-marker finally is outermost but never
  yields**: the finally BUILDS the marker via
  the provider's ``final_chunk_fn`` (the note-finally-exception
  + build contract; for OpenAI this is ``_openai_stream_final``); the
  template yields the returned chunk AFTER the finally, outside
  every handler. Yielding from inside a finally while
  GeneratorExit/CancelledError is in flight raises
  RuntimeError('generator ignored GeneratorExit'); the
  structure, not each closure's vigilance, guarantees safety.
- **The programming-shaped passthrough**: a deterministic hook bug
  (TypeError, AttributeError, KeyError, ValueError) keeps its own
  face -- never wrapped into the retryable status-None form, never
  retried. An UNNAMED bare failure outside those faces lands typed
  as the declared non-retryable hook face (the classifier reads
  ``retryable=False``; a deterministic bug never burns the budget)
  while staying inside the LLMKitError hierarchy, with the original
  riding ``__cause__``. The exceptions are the decode faces (``json.JSONDecodeError``,
  ``UnicodeDecodeError`` -- ValueError subclasses), which ride the
  retryable wrap so the documented transient-decode retry stays live.
- **Preflight validation parity (all providers)**: the
  template enforces the empty-list guard (naming the method --
  the message is pinned) and full ``validate_messages`` for
  every provider's streaming pair. Provider-specific gates
  (e.g. Ollama's cloud structured-output gate) run in the
  method body BEFORE the template, preserving the
  gate-beats-empty-message ordering pin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncGenerator, Callable, Generator, Iterable

import json
import logging
import ssl

import httpx

from llmkit.errors import (
    LLMKitError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import validate_messages
from llmkit.retry import _aclose_quietly, _close_quietly
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_pump import apump, pump
from llmkit.transport import ProviderTransport

_LOG = logging.getLogger("llmkit.stream_template")

if TYPE_CHECKING:
    from llmkit.types import StreamChunk

__all__ = ["StreamHooks", "build_stream_timeout", "stream_http_error", "stream_template", "astream_template"]


class _UnnamedHookFaceError(LLMKitProviderError):
    """The unnamed-hook-face wrap: a bare non-ProviderError failure
    outside every documented passthrough face. Declared
    non-retryable: a deterministic bug or an exotic failure face
    never burns the retry budget; the typed caller-facing hierarchy
    holds and the original rides ``__cause__``."""

    retryable = False


def build_stream_timeout(connect: float, read: float) -> httpx.Timeout:
    """The one streaming timeout shape: no overall/write/pool bound,
    a connect bound, and a per-read bound between chunks."""
    return httpx.Timeout(None, connect=connect, read=read)


def stream_http_error(provider: Any, model: str, options: dict[str, Any] | None) -> Callable[[httpx.Response], Exception]:
    """The shared ``http_error`` hook: the provider's typed error
    builder carrying the per-call context dict."""
    return lambda resp: provider.http_error(
        resp, context={"model": model, "options": options or {}},
    )


_LIMITED_ERROR_BODY_BYTES = ProviderTransport.ERROR_BODY_MAX_BYTES


def _bounded_error_read(resp: "httpx.Response") -> "httpx.Response":
    """Read a streaming 4xx error body under the same byte bound the
    transport's _ERROR_BODY_MAX_BYTES home enforces:
    only the first _LIMITED_ERROR_BODY_BYTES land in the response the
    mapper receives, so a hostile or broken endpoint cannot turn every
    failed stream into an unbounded read. The returned response is a
    fresh public-face Response carrying the status and the bounded
    body -- deliberately not headers (no mapper reads them; a carried
    stale content-length would lie); a longer body keeps only its first
    bound bytes in memory (one oversized chunk never buffers whole) and
    the response truncates at the bound exactly where the parse-side
    bound degrades.

    Raises httpx.HTTPError through on stream-read failure: the
    bounded read-body contract (a failed read never discards the
    status code) is owned
    by the caller's except arm.
    """
    buf = bytearray()
    for chunk in resp.iter_bytes():
        # one oversized chunk must never live fully in memory
        buf.extend(chunk[: _LIMITED_ERROR_BODY_BYTES - len(buf)])
        if len(buf) >= _LIMITED_ERROR_BODY_BYTES:
            break
    try:
        request = getattr(resp, "request", None)
    except RuntimeError:
        # An unset request face (real httpx raises RuntimeError at
        # property access); a missing face reads as None via getattr.
        request = None
    return httpx.Response(
        status_code=resp.status_code,
        content=bytes(buf),
        request=request,
    )


async def _bounded_error_aread(resp: "httpx.Response") -> "httpx.Response":
    """Async mirror of _bounded_error_read: the sync/async split is the
    line primitive; the bound law is shared, the loop is not."""
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        # one oversized chunk must never live fully in memory
        buf.extend(chunk[: _LIMITED_ERROR_BODY_BYTES - len(buf)])
        if len(buf) >= _LIMITED_ERROR_BODY_BYTES:
            break
    try:
        request = getattr(resp, "request", None)
    except RuntimeError:
        # An unset request face (real httpx raises RuntimeError at
        # property access); a missing face reads as None via getattr.
        request = None
    return httpx.Response(
        status_code=resp.status_code,
        content=bytes(buf),
        request=request,
    )


@dataclass(frozen=True)
class StreamHooks:
    """The provider-owned hooks of one streaming call.

    One frozen value instead of seven loose keyword closures: a provider
    builds it once and hands it to the sync or async template. Field
    meanings: ``open_stream`` (zero-arg, returns the httpx stream context
    manager), ``http_error`` (resp -> typed Exception), ``events`` (resp ->
    wire-event iterator), ``step_fn`` (event -> chunks), ``stop_after``
    (terminal-condition predicate), ``lifecycle`` (the call's
    StreamLifecycle), ``final_chunk_fn`` (truncated-marker builder).
    """

    open_stream: Callable[[], Any]
    http_error: Callable[[httpx.Response], Exception]
    events: Callable[[httpx.Response], Any]
    step_fn: Callable[[Any], Iterable[Any]]
    stop_after: Callable[[], bool]
    lifecycle: StreamLifecycle
    final_chunk_fn: Callable[[], "StreamChunk | None"]



def _preflight(method: str, messages: Any) -> None:
    """Shared preflight for both template bodies.

    The empty-list guard (naming the method -- the message text is
    pinned) plus full ``validate_messages``. Single-sourced so the
    sync and async template bodies share even the preflight.
    """
    if not messages:
        raise LLMKitRequestError(
            f"{method}() requires at least one message"
        )
    validate_messages(messages)


def stream_template(
    *,
    provider_key: str,
    method: str,
    messages: Any,
    hooks: StreamHooks,
) -> Generator["StreamChunk", None, None]:
    """The shared sync streaming skeleton (see module docstring).

    Args:
        provider_key: Provider key for error messages.
        method: The calling method's name (``"complete_stream"``) --
            names the pinned empty-message error.
        messages: The caller's message list (validated here).
        hooks: The provider-owned :class:`StreamHooks` (open_stream,
            http_error, events, step_fn, stop_after, lifecycle,
            final_chunk_fn; see its docstring).

    Yields:
        The provider's :class:`StreamChunk` objects.
    """
    open_stream, http_error, events = hooks.open_stream, hooks.http_error, hooks.events
    step_fn, stop_after = hooks.step_fn, hooks.stop_after
    lifecycle, final_chunk_fn = hooks.lifecycle, hooks.final_chunk_fn
    _preflight(method, messages)

    # Bound here so the after-finally yield never reads an
    # unbound name on any path.
    final_chunk: "StreamChunk | None" = None
    try:
        with open_stream() as resp:
            if resp.status_code >= 400:
                # Read the body (bounded) for the error message; a
                # failed read must not discard the known status code.
                try:
                    resp = _bounded_error_read(resp)
                except httpx.HTTPError:
                    # A mid-read failure leaves the streamed response
                    # unusable for body reads: re-raising on the
                    # original response would send the mapper through
                    # _response_body, which reads resp.content UNBOUNDED
                    # on a partially-consumed stream. Raise on a
                    # bodyless placeholder instead; the request face is
                    # best-effort (the helper's own None degrade -- a
                    # test double without it rides None).
                    try:
                        request = resp.request
                    except (RuntimeError, AttributeError):
                        request = None
                    resp = httpx.Response(
                        resp.status_code, content=b"", request=request,
                    )
                raise http_error(resp)

            pump_gen = pump(events(resp), step_fn, stop_after=stop_after)
            try:
                yield from pump_gen
            finally:
                # Every exit path closes the pump exactly once:
                # the underlying line iterator unwinds through one
                # close, not per-except-arm duplicates. A close-time
                # raise is logged, never replaces the in-flight stream
                # failure (the retry cleanup contract).
                _close_quietly(pump_gen, _LOG, provider_key, method)
    except httpx.ReadTimeout as e:
        # A read timeout anywhere in the request lifetime (context
        # entry's header read, or mid-stream between chunks) is the
        # typed LLMKitStreamTimeoutError (spec 095). The lifecycle
        # records the errored exit: a late final-chunk build must not
        # ride a truncated marker onto an already-failing stream.
        lifecycle.mark_errored()
        raise lifecycle.read_timeout_error(e) from e
    except (httpx.HTTPError, ssl.SSLError) as e:
        # Connect/TLS/send-phase transport failure (context entry):
        # wrapped as LLMKitProviderError so the typed family carries
        # transport failures. Mid-stream transport failures hit the
        # same mapping after propagating out of the pump.
        lifecycle.mark_errored()
        raise LLMKitProviderError(
            provider_key, None, f"transport error: {e}"
        ) from e
    except LLMKitError:
        lifecycle.mark_errored()
        raise
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        # A decode failure is a PROTOCOL face, not a programming bug:
        # it rides the retryable status-None wrap so the documented
        # transient-decode retry stays live. The arm sits BEFORE the
        # programming-shaped family: both decode errors are ValueError
        # subclasses and would otherwise be swallowed by it.
        lifecycle.mark_errored()
        raise LLMKitProviderError(
            provider_key, None, f"stream decode failed: {e}"
        ) from e
    except (TypeError, AttributeError, KeyError, ValueError):
        # A deterministic hook bug keeps its own face: the retry
        # classifier reads TypeError as a permanent member (retry.py)
        # and the other three fall through to its deny default --
        # all non-retryable. The wrapped status-None form would read
        # retryable and burn the retry budget on a non-transient bug.
        lifecycle.mark_errored()
        raise
    except Exception as e:
        # An unnamed bare failure outside the documented passthrough
        # faces stays inside the typed LLMKitError hierarchy as the
        # declared non-retryable hook face: the classifier reads the
        # declaration, so a deterministic bug never burns the retry
        # budget. GeneratorExit/CancelledError are BaseException and
        # keep their pass-through above this arm.
        lifecycle.mark_errored()
        raise _UnnamedHookFaceError(
            provider_key, None, f"stream pump failed: {e}"
        ) from e
    finally:
        # The template never yields from inside a finally --
        # while GeneratorExit (consumer
        # break/close) or CancelledError is in flight, a yield
        # here raises RuntimeError('generator ignored
        # GeneratorExit'). The finally BUILDS the marker; the
        # yield happens AFTER it, outside every handler, where
        # an in-flight exception simply skips it. The structure
        # guarantees the safety for every final_chunk_fn, bare
        # or lifecycle-aware.
        # note_finally_exception() runs FIRST: its contract
        # (stream_lifecycle) is exactly this block -- BaseException
        # paths (CancelledError/KeyboardInterrupt/GeneratorExit)
        # leave early_closed set so truncated_final_chunk() never
        # builds a spurious marker (nor mutates tc.truncated on
        # in-flight tool-call objects) while the real exception is
        # in flight. The lifecycle contract holds in both shipped
        # templates.
        lifecycle.note_finally_exception()
        # A provider's final-chunk closure raising must not mask the
        # in-flight exception at the call site above (the same
        # cleanup-masking law the retry template documents): the
        # marker-build failure logs and leaves the marker unbuilt.
        # The happy path is NOT a swallow: the lifecycle above has
        # already classified the exit (errored/early_closed on
        # every exception face, clean_exit alone on success), so a
        # marker bug on a successful stream keeps its own raise --
        # the final chunk is real stream output, not cleanup.
        try:
            final_chunk = final_chunk_fn()
        except Exception as e:
            if not (lifecycle.errored or lifecycle.early_closed):
                raise
            _LOG.warning(
                "final_chunk_fn failed (%s); the in-flight exit "
                "keeps its face", e)
            final_chunk = None
    if final_chunk is not None:
        yield final_chunk


async def astream_template(
    *,
    provider_key: str,
    method: str,
    messages: Any,
    hooks: StreamHooks,
) -> AsyncGenerator["StreamChunk", None]:
    """Async mirror of :func:`stream_template` (see module docstring).

    ``open_stream`` returns the async stream context manager,
    ``events`` returns an async wire-event iterator, and the pump
    is :func:`llmkit.stream_pump.apump`. The two template bodies
    are intentionally parallel -- the sync/async split is the
    line primitive, not the skeleton (the retry.py precedent).
    """
    open_stream, http_error, events = hooks.open_stream, hooks.http_error, hooks.events
    step_fn, stop_after = hooks.step_fn, hooks.stop_after
    lifecycle, final_chunk_fn = hooks.lifecycle, hooks.final_chunk_fn
    _preflight(method, messages)

    # Bound here so the after-finally yield never reads an
    # unbound name on any path.
    final_chunk: "StreamChunk | None" = None
    try:
        async with open_stream() as resp:
            if resp.status_code >= 400:
                # The async mirror of the 4xx arm above: the body
                # read is bounded (_bounded_error_aread); a failed
                # read must not discard the known status code.
                try:
                    resp = await _bounded_error_aread(resp)
                except httpx.HTTPError:
                    # A mid-read failure leaves the streamed response
                    # unusable for body reads: re-raising on the
                    # original response would send the mapper through
                    # _response_body, which reads resp.content UNBOUNDED
                    # on a partially-consumed stream. Raise on a
                    # bodyless placeholder instead; the request face is
                    # best-effort (the helper's own None degrade -- a
                    # test double without it rides None).
                    try:
                        request = resp.request
                    except (RuntimeError, AttributeError):
                        request = None
                    resp = httpx.Response(
                        resp.status_code, content=b"", request=request,
                    )
                raise http_error(resp)

            pump_gen = apump(events(resp), step_fn, stop_after=stop_after)
            try:
                async for chunk in pump_gen:
                    yield chunk
            finally:
                # The close-time raise is logged, never replaces the
                # in-flight stream failure (the retry cleanup contract)
                # -- and the pump still closes exactly once.
                await _aclose_quietly(pump_gen, _LOG, provider_key, method)
    except httpx.ReadTimeout as e:
        # A read timeout (header read or mid-stream) is the typed
        # LLMKitStreamTimeoutError; the lifecycle records the errored
        # exit so a late final-chunk build stays off a failing stream.
        lifecycle.mark_errored()
        raise lifecycle.read_timeout_error(e) from e
    except (httpx.HTTPError, ssl.SSLError) as e:
        lifecycle.mark_errored()
        raise LLMKitProviderError(
            provider_key, None, f"transport error: {e}"
        ) from e
    except LLMKitError:
        lifecycle.mark_errored()
        raise
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        # A decode failure is a PROTOCOL face, not a programming bug:
        # it rides the retryable status-None wrap so the documented
        # transient-decode retry stays live. The arm sits BEFORE the
        # programming-shaped family: both decode errors are ValueError
        # subclasses and would otherwise be swallowed by it.
        lifecycle.mark_errored()
        raise LLMKitProviderError(
            provider_key, None, f"stream decode failed: {e}"
        ) from e
    except (TypeError, AttributeError, KeyError, ValueError):
        # A deterministic hook bug keeps its own face: the retry
        # classifier reads TypeError as a permanent member (retry.py)
        # and the other three fall through to its deny default --
        # all non-retryable. The wrapped status-None form would read
        # retryable and burn the retry budget on a non-transient bug.
        lifecycle.mark_errored()
        raise
    except Exception as e:
        # An unnamed bare failure outside the documented passthrough
        # faces stays inside the typed LLMKitError hierarchy as the
        # declared non-retryable hook face: the classifier reads the
        # declaration, so a deterministic bug never burns the retry
        # budget. GeneratorExit/CancelledError are BaseException and
        # keep their pass-through above this arm.
        lifecycle.mark_errored()
        raise _UnnamedHookFaceError(
            provider_key, None, f"stream pump failed: {e}"
        ) from e
    finally:
        # The template never yields from inside a finally --
        # while GeneratorExit (consumer
        # break/close) or CancelledError is in flight, a yield
        # here raises RuntimeError('generator ignored
        # GeneratorExit'). The finally BUILDS the marker; the
        # yield happens AFTER it, outside every handler, where
        # an in-flight exception simply skips it. The structure
        # guarantees the safety for every final_chunk_fn, bare
        # or lifecycle-aware.
        # note_finally_exception() runs FIRST: its contract
        # (stream_lifecycle) is exactly this block -- BaseException
        # paths (CancelledError/KeyboardInterrupt/GeneratorExit)
        # leave early_closed set so truncated_final_chunk() never
        # builds a spurious marker (nor mutates tc.truncated on
        # in-flight tool-call objects) while the real exception is
        # in flight. The lifecycle contract holds in both shipped
        # templates.
        lifecycle.note_finally_exception()
        # A provider's final-chunk closure raising must not mask the
        # in-flight exception at the call site above (the same
        # cleanup-masking law the retry template documents): the
        # marker-build failure logs and leaves the marker unbuilt.
        # The happy path is NOT a swallow: the lifecycle above has
        # already classified the exit (errored/early_closed on
        # every exception face, clean_exit alone on success), so a
        # marker bug on a successful stream keeps its own raise --
        # the final chunk is real stream output, not cleanup.
        try:
            final_chunk = final_chunk_fn()
        except Exception as e:
            if not (lifecycle.errored or lifecycle.early_closed):
                raise
            _LOG.warning(
                "final_chunk_fn failed (%s); the in-flight exit "
                "keeps its face", e)
            final_chunk = None
    if final_chunk is not None:
        yield final_chunk
