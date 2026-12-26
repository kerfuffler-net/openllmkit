"""Retry machinery: backoff, budget accounting, and retry
diagnostics.

Holds the retryable-error classifier, exponential-backoff wait
computation, the RetryContext diagnostic dataclass, the retry log
helpers, the shared pure retry-decision function (``_decide_retry`` /
``_RetryDecision``), and the shared sync/async retry loops used by
``LLMClient`` / ``AsyncLLMClient`` in ``llmkit.client``.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time

from dataclasses import dataclass
from typing import AsyncGenerator, Awaitable, Callable, Generator, TypeVar, Any

from llmkit.errors import LLMKitProviderError, LLMKitRateLimitError, LLMKitAuthError, LLMKitNotSupportedError, LLMKitQuotaError, LLMKitMalformedResponseError, LLMKitRequestError, LLMKitStreamTextOverflowError
from llmkit.types import StreamChunk
from json import JSONDecodeError

_T = TypeVar("_T")

# Errors that are never worth retrying. Retrying these wastes time
# and tokens without changing the outcome.
#
# LLMKitAuthError: bad credentials (retrying won't help).
# LLMKitQuotaError: account out of tokens (needs operator intervention).
# LLMKitNotSupportedError: provider doesn't support this capability.
# TypeError: wrong arg type — genuine programming bug.
#
# ValueError is NOT blanket-retryable and NOT phrase-matched: retry
# decisions are type/status-based only. The one
# ValueError that signals a transient condition is JSONDecodeError —
# a 200 response whose body was truncated mid-JSON (network hiccup),
# which is retried like any garbled transmission. Any other ValueError
# is a programming/input bug that fails identically on every attempt.
_NON_RETRYABLE = (
    LLMKitAuthError,
    LLMKitQuotaError,
    LLMKitNotSupportedError,
    # LLMKitRequestError: bad input for this
    # call -- retrying the same input fails identically.
    LLMKitRequestError,
    # LLMKitStreamTextOverflowError: the cap fires identically on
    # every attempt.
    LLMKitStreamTextOverflowError,
    TypeError,
)

# Seedable jitter. The dedicated Random instance is a single
# namespace tests can seed deterministically -- either directly
# (``llmkit.retry._jitter_rng.seed(42)``) or through the public
# helper ``llmkit.retry.seed_jitter(42)``. Python's Random methods
# are not guaranteed thread-safe; the retry loops are user-facing
# on any thread, so every read and seed holds one module lock.
_jitter_lock = threading.Lock()
# The absolute wait ceiling: with a budget of ``inf`` (the unlimited
# default) no budget min() binds, so the exponentiated base wait
# grows unbounded -- past float range it produces ``inf`` and any
# sleep of it raises a bare OverflowError mid-retry. The ceiling
# sits far above every real retry budget and keeps the computed
# wait always finite and sleepable.
_MAX_RETRY_WAIT_S = 21600.0
_jitter_rng = random.Random()

def seed_jitter(seed: int) -> None:
    """Seed the jitter source for deterministic retry waits. The
    dedicated instance is process-wide; seeding it makes every later
    retry wait deterministic until re-seeded."""
    with _jitter_lock:
        _jitter_rng.seed(seed)


def _is_retryable(err: Exception) -> bool:
    """Determine if an error is worth retrying. See spec 091.

    Module-level function used by the shared retry loops.

    Retry decisions are **type/status-based only**: every HTTP
    failure is already classified into a typed error at the
    boundary (spec 090/091) -- message-phrase matching would be a
    redundant second classifier. ``JSONDecodeError`` (a 200 body
       truncated mid-JSON) is the only ``ValueError`` that retries;
       HTTP 408 (Request Timeout) retries like the provider SDKs do.
    """
    # Provider-family declarations are authoritative inside this
    # classifier: a declared True/False wins before every type arm
    # (the shipped declarations carry the verdicts the arms below
    # encode; None derives from them). The retry loops'
    # _NON_RETRYABLE fast-path arm re-raises its members before this
    # classifier runs -- overriding a fast-path member means
    # subclassing LLMKitProviderError directly.
    if isinstance(err, LLMKitProviderError):
        declared = getattr(err, "retryable", None)
        if declared is not None:
            return bool(declared)
    if isinstance(err, _NON_RETRYABLE):
        return False
    if isinstance(err, JSONDecodeError):
        # Malformed/truncated 200 body: transient network condition,
        # retry. (JSONDecodeError subclasses ValueError, so this must
        # be checked before the generic ValueError fallthrough.)
        return True
    if isinstance(err, LLMKitMalformedResponseError):
        return True
    if isinstance(err, LLMKitRateLimitError):
        return True
    if isinstance(err, LLMKitProviderError):
        if err.status is None:
            return True
        # 408 Request Timeout: the server itself timed out and is
        # asking for a retry (OpenAI/Anthropic SDKs both retry it).
        return err.status == 408 or err.status >= 500
    return False


def _compute_retry_wait(
    attempt: int,
    backoff: float,
    budget_remaining: float,
) -> float:
    """Compute the sleep time for a retry attempt with exponential
    backoff and +/-25% jitter. Shared by sync and async retry loops.

    The base wait is capped to the budget BEFORE jitter is applied so
    that the jitter preserves its randomness even when the budget is
    tight. Applying jitter before capping would lose the randomness
    and cause thundering herd when multiple clients hit budget limits.

    ``backoff`` is clamped to >= 0 -- a negative
    ``retry_backoff`` (misconfigured option) would otherwise produce a
    negative wait and ``time.sleep()`` / ``asyncio.sleep()`` raise
    ValueError mid-retry. This is the single choke point: all four
    retry loops (sync/async x complete/stream) compute their wait here.
    ``budget_remaining <= 0`` is already handled by the caller
    (``_decide_retry`` returns give-up) before this runs.
    """
    backoff = max(backoff, 0.0)
    # The exponent caps at the largest finite float power of two
    # (2**1023) so the POWER never raises OverflowError; the
    # multiply may still reach inf (float multiplication overflows
    # silently), and the final min() -- the absolute ceiling and
    # the budget -- is what keeps the returned wait finite and
    # sleepable (a zero backoff stays zero). A raw OverflowError
    # never escapes the retry contract.
    exp = min(attempt - 1, 1023)
    base_wait = min(backoff * (2.0 ** exp), budget_remaining)
    # One lock: a torn generator state under concurrent retries is
    # invisible at one call site; the read holds the jitter lock.
    with _jitter_lock:
        jitter = _jitter_rng.uniform(0.75, 1.25)
    wait = base_wait * jitter
    # Final caps: the absolute ceiling first (the always-finite,
    # always-sleepable face under an infinite budget), then the
    # jittered wait's own budget cap (it may exceed budget).
    return float(min(wait, _MAX_RETRY_WAIT_S, budget_remaining))

@dataclass(frozen=True)
class _RetryDecision:
    """Pure result of one retry decision.

    Bundles the outcome of :func:`_decide_retry` so the four retry
    loops (sync/async x complete/stream) share a single decision
    function and differ only in their execution (the call primitive
    and the sleep primitive).
    """
    # One of: "retry", "exhausted", "budget_exhausted", "rethrow".
    action: str
    wait: float = 0.0


def _decide_retry(
    err: Exception,
    attempt: int,
    max_retries: int,
    budget_remaining: float,
    base_wait: float,
) -> _RetryDecision:
    """Pure retry decision.

    Given the error from a failed attempt and the current retry
    state, decide what the loop must do NEXT. No side effects: no
    logging, no sleeping, no I/O -- the caller applies the decision
    (logs the right message, sleeps for ``wait``, re-raises). All
    four retry loops delegate to this single function.

    Order of checks is significant:

    1. ``_is_retryable`` -- if the error is not worth retrying, the
       caller re-raises immediately (no log, no budget math).
    2. ``attempt > max_retries`` -- retries exhausted; caller logs
       ``_log_retry_exhausted`` and re-raises. Checked BEFORE the
       budget so a max-retries overrun reports exhaustion, not
       budget.
    3. ``budget_remaining <= 0`` -- retry budget spent; caller logs
       ``_log_budget_exhausted`` and re-raises.
    4. otherwise -- retry after ``_compute_retry_wait`` seconds.

    Returns :class:`_RetryDecision` with ``action`` in
    ``{"retry", "exhausted", "budget_exhausted", "rethrow"}`` and,
    for ``"retry"``, the jittered ``wait``.
    """
    if not _is_retryable(err):
        return _RetryDecision(action="rethrow")
    if attempt > max_retries:
        return _RetryDecision(action="exhausted")
    if budget_remaining <= 0:
        return _RetryDecision(action="budget_exhausted")
    wait = _compute_retry_wait(attempt, base_wait, budget_remaining)
    return _RetryDecision(action="retry", wait=wait)


@dataclass(frozen=True)
class RetryContext:
    """Diagnostic context for one retry attempt.

    Bundles the arguments previously passed positionally to
    :func:`_log_retry_from_ctx` and :func:`_retry_loop_*`. The dataclass
    form lets new diagnostic fields (attempt wall-clock, transport
    name, attempt bytes, etc.) be added without expanding the
    signature on every call site -- the inner functions read what
    they need from ``ctx`` and ignore the rest.

    Frozen so a single context can be safely passed through the
    retry machinery without an accidental mutation between the
    decision (retry?) and the log (what to write).
    """
    log: logging.Logger
    full_model: str
    attempt: int
    max_retries: int
    wait: float
    budget_remaining: float
    client_default_retries: int | None
    error: Exception


def _log_retry_from_ctx(ctx: RetryContext) -> None:
    """Log a retry attempt from a :class:`RetryContext`.

    Pure-Python; takes no transport. The sync and async retry
    loops construct the context directly and call this function --
    there is no positional shim.

    Storm-alert threshold compares against ``client_default_retries``
    (the client baseline), not ``max_retries`` (the per-call override),
    so the storm alert does not fire on the routine last retry of a
    standard retry sequence.
    """
    storm_threshold = (
        ctx.client_default_retries
        if ctx.client_default_retries is not None
        else ctx.max_retries
    )
    if ctx.attempt > storm_threshold:
        ctx.log.info(
            "retry storm: %s attempt %d/%d (default %d), wait %.1fs, "
            "budget %.1fs remaining (error: %s)",
            ctx.full_model, ctx.attempt, ctx.max_retries, storm_threshold,
            ctx.wait, ctx.budget_remaining - ctx.wait,
            type(ctx.error).__name__,
        )
    else:
        # Both arms report the same attempt (the one that failed and
        # is being retried after): the debug arm must not print a
        # count one past what the failure record shows.
        ctx.log.debug(
            "retrying %s after %s attempt %d/%d, wait %.1fs, "
            "budget %.1fs remaining",
            ctx.full_model, type(ctx.error).__name__, ctx.attempt,
            ctx.max_retries, ctx.wait, ctx.budget_remaining - ctx.wait,
        )


def _log_retry_exhausted(
    log: logging.Logger,
    full_model: str,
    max_retries: int,
    total_wait: float,
    error: Exception,
) -> None:
    """Log that retries are exhausted at WARNING level."""
    log.warning(
        "%s failed after %d retries (total wait: %.1fs) "
        "last error: %s",
        full_model, max_retries, total_wait, error,
    )


def _log_budget_exhausted(
    log: logging.Logger,
    full_model: str,
    total_wait: float,
    budget: float,
    error: Exception,
) -> None:
    """Log that retry budget is exhausted at WARNING level."""
    log.warning(
        "%s failed: retry budget exhausted "
        "(%.1fs used, %.1fs budget) last error: %s",
        full_model, total_wait, budget, error,
    )


def _log_success_after_retry(
    log: logging.Logger,
    full_model: str,
    attempt: int,
    total_wait: float,
    usage: dict[str, Any] | None = None,
) -> None:
    """Log success after retries at INFO level.

    Spec 091 example log format includes input/output token counts
    when usage is provided. The call site in complete() passes
    ``resp.usage`` (the dict from the provider); the async path
    passes the same.
    """
    if attempt > 1:
        if usage:
            in_tok = usage.get("input_tokens") or 0
            out_tok = usage.get("output_tokens") or 0
            log.info(
                "%s succeeded after %d retries (total wait: %.1fs, "
                "total tokens: %d in / %d out)",
                full_model, attempt - 1, total_wait,
                in_tok, out_tok,
            )
        else:
            log.info(
                "%s succeeded after %d retries (total wait: %.1fs)",
                full_model, attempt - 1, total_wait,
            )


# ---------------------------------------------------------------------------
# Shared retry machinery
#
# The retry loop (backoff, budget accounting, retryable-
# error classification, storm-alert logging) is shared by both
# paths via the helpers below; the sync and async variants differ
# only in the sleep primitive.
# ---------------------------------------------------------------------------


def _close_quietly(
    gen: Generator[StreamChunk, None, None],
    log: logging.Logger,
    full_model: str,
    phase: str,
) -> None:
    """Close an abandoned sync stream generator, logging close failures.

    Single home for the sync first-chunk loop's two cleanup copies
    (the non-retryable arm and the retry arm differ only in the
    ``phase`` message tail). A custom provider's generator close()
    could raise; cleanup must never mask the original error, so the
    failure is logged at WARNING and the original exception
    propagates untouched.
    """
    try:
        gen.close()
    except Exception as cleanup_err:
        log.warning(
            "%s: generator close() raised during %s: %s",
            full_model, phase, cleanup_err,
        )


async def _aclose_quietly(
    agen: AsyncGenerator[StreamChunk, None],
    log: logging.Logger,
    full_model: str,
    phase: str,
) -> None:
    """Async twin of :func:`_close_quietly` (``await agen.aclose()``).

    The close/aclose primitive difference is real, so the sync and
    async first-chunk loops each get one helper; this one
    single-sources the async loop's two cleanup copies.
    """
    try:
        await agen.aclose()
    except Exception as cleanup_err:
        log.warning(
            "%s: async generator aclose() raised during %s: %s",
            full_model, phase, cleanup_err,
        )


def _emit_exhausted(
    action: str,
    e: Exception,
    log: logging.Logger,
    full_model: str,
    max_retries: int,
    total_wait: float,
    budget: float,
    exhausted_log: Callable[[Exception], None] | None = None,
    budget_exhausted_log: Callable[[Exception], None] | None = None,
) -> None:
    """Log the give-up outcome for a retry loop; the caller then raises.

    Single home of the exhausted / budget_exhausted dispatch, shared
    by all four retry loops (sync/async x complete/stream). The
    first-chunk loops pass their optional log hooks; the complete
    loops pass none and get the default WARNING logging.
    """
    if action == "exhausted":
        if exhausted_log is not None:
            exhausted_log(e)
        else:
            _log_retry_exhausted(log, full_model, max_retries, total_wait, e)
    else:  # "budget_exhausted"
        if budget_exhausted_log is not None:
            budget_exhausted_log(e)
        else:
            _log_budget_exhausted(log, full_model, total_wait, budget, e)


def _log_retry_attempt(
    log: logging.Logger,
    full_model: str,
    attempt: int,
    max_retries: int,
    wait: float,
    budget_remaining: float,
    client_default_retries: int | None,
    error: Exception,
) -> None:
    """Log one retry attempt (shared glue; sync and async call alike).

    The RetryContext construction + :func:`_log_retry_from_ctx` call,
    previously duplicated verbatim in all four retry loops,
    single-sourced here. Pure Python and lock-free, so both loop
    families share it.
    """
    _log_retry_from_ctx(RetryContext(
        log=log,
        full_model=full_model,
        attempt=attempt,
        max_retries=max_retries,
        wait=wait,
        budget_remaining=budget_remaining,
        client_default_retries=client_default_retries,
        error=error,
    ))


def _retry_loop_sync(
    log: logging.Logger,
    full_model: str,
    base_wait: float,
    budget: float,
    max_retries: int,
    call: Callable[[int, float], _T],
    client_default_retries: int | None = None,
) -> _T:
    """Run ``call(attempt)`` with retry/backoff/budget. Sync sleep.

    The sync and async variants differ only in the sleep
    primitive -- both delegate to the helpers ``_is_retryable``,
    ``_compute_retry_wait``, ``_log_retry_from_ctx``,
    ``_log_retry_exhausted``, ``_log_budget_exhausted``.

    The sync and async loops keep separate bodies (``call`` returns
    a value vs a coroutine; ``time.sleep`` vs ``asyncio.sleep``).
    The control flow
    therefore stays in each loop's body; the policy decisions
    (retryable check, backoff math, storm-alert logging) are shared.

    The decision logic (retryable? exhausted? budget spent? how long
    to wait?) is a single pure function, :func:`_decide_retry`,
    shared by all four loops. Each loop owns only its execution (the
    call primitive + the sleep primitive +, for the stream loops,
    generator cleanup).
    """
    attempt = 0
    total_wait = 0.0
    while True:
        attempt += 1
        try:
            return call(attempt, total_wait)
        except _NON_RETRYABLE:
            raise
        except Exception as e:
            # Decision logic shared via _decide_retry;
            # this loop owns only the execution (time.sleep + call).
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                e, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "rethrow":
                raise
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, e, log, full_model,
                    max_retries, total_wait, budget,
                )
                raise
            _log_retry_attempt(
                log, full_model, attempt, max_retries,
                decision.wait, budget_remaining,
                client_default_retries, e,
            )
            time.sleep(decision.wait)
            total_wait += decision.wait


async def _retry_loop_async(
    log: logging.Logger,
    full_model: str,
    base_wait: float,
    budget: float,
    max_retries: int,
    call: Callable[[int, float], Awaitable[_T]],
    client_default_retries: int | None = None,
) -> _T:
    """Async twin of :func:`_retry_loop_sync` (``await asyncio.sleep``).

    See :func:`_retry_loop_sync` for the shared-factory rationale.
    Both loops share the same control-flow primitives
    (``_is_retryable``, ``_compute_retry_wait``, ``_log_retry_from_ctx``,
    ``_log_retry_exhausted``, ``_log_budget_exhausted``); the
    per-loop body is unavoidable sync/async glue (the call return
    type and the sleep primitive).
    """
    attempt = 0
    total_wait = 0.0
    while True:
        attempt += 1
        try:
            return await call(attempt, total_wait)
        except _NON_RETRYABLE:
            raise
        except Exception as e:
            # Same shared decision as the sync twin;
            # this loop owns only the execution (await asyncio.sleep).
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                e, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "rethrow":
                raise
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, e, log, full_model,
                    max_retries, total_wait, budget,
                )
                raise
            _log_retry_attempt(
                log, full_model, attempt, max_retries,
                decision.wait, budget_remaining,
                client_default_retries, e,
            )
            await asyncio.sleep(decision.wait)
            total_wait += decision.wait


def _retry_first_chunk_sync(
    log: logging.Logger,
    full_model: str,
    base_wait: float,
    budget: float,
    max_retries: int,
    open_stream: Callable[[], Generator[StreamChunk, None, None]],
    exhausted_log: Callable[[Exception], None] | None = None,
    budget_exhausted_log: Callable[[Exception], None] | None = None,
    client_default_retries: int | None = None,
) -> tuple[Generator[StreamChunk, None, None], StreamChunk]:
    """Retry stream creation + first ``next()`` (sync).

    The sync and async variants differ only in the next/close
    primitives and the sleep primitive -- both delegate to the
    shared helpers ``_is_retryable``, ``_compute_retry_wait``,
    ``_log_retry``, ``_log_retry_exhausted``,
    ``_log_budget_exhausted``.

    The sync and async loops keep separate bodies, like
    :func:`_retry_loop_sync`: driving the async ``__anext__`` /
    ``aclose`` primitives from a sync body is not sound under an
    embedding event loop, and there is no clean parameterization
    that handles both without runtime value inspection.
    """
    attempt = 0
    total_wait = 0.0
    while True:
        attempt += 1
        gen = None
        try:
            gen = open_stream()
            first_chunk = next(gen)
            return gen, first_chunk
        except StopIteration:
            # An empty first chunk (the generator exhausted before
            # yielding) reads as RuntimeError inside the caller's
            # generator frame (PEP 479): refuse typed at the face
            # instead. The generator closes first (the same
            # deterministic-release law as every other abandon path in
            # this loop). The empty endpoint rides the shared retry
            # decision like any transient transport fault (the
            # documented retry-budget contract): a flaky endpoint
            # recovers within its budget; a dead one burns the budget
            # and rides the exhausted face loud.
            if gen is not None:
                _close_quietly(gen, log, full_model, "empty stream cleanup")
            _provider = (
                full_model.split("/", 1)[0] if "/" in full_model
                else full_model
            )
            _empty = LLMKitProviderError(
                _provider, None,
                "stream returned no chunks (empty response; the "
                "stream ended before its first chunk)",
            )
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                _empty, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "retry":
                _log_retry_attempt(
                    log, full_model, attempt, max_retries,
                    decision.wait, budget_remaining,
                    client_default_retries, _empty,
                )
                time.sleep(decision.wait)
                total_wait += decision.wait
                continue
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, _empty, log, full_model,
                    max_retries, total_wait, budget,
                    exhausted_log, budget_exhausted_log,
                )
            raise _empty
        except _NON_RETRYABLE:
            # A non-retryable first-chunk error (LLMKitAuthError,
            # LLMKitQuotaError, LLMKitNotSupportedError, TypeError):
            # release the abandoned generator deterministically before
            # re-raising (the live HTTP connection must not ride GC).
            if gen is not None:
                _close_quietly(gen, log, full_model, "non-retryable cleanup")
            raise
        except Exception as e:
            # Generator cleanup must not mask the original error
            # that triggered the retry decision. A custom provider's
            # generator close() could raise; log and re-raise the
            # original exception from 'e' (not the cleanup error).
            if gen is not None:
                _close_quietly(gen, log, full_model, "retry cleanup")
            # Shared decision; this loop owns the
            # generator cleanup + time.sleep execution.
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                e, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "rethrow":
                raise
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, e, log, full_model,
                    max_retries, total_wait, budget,
                    exhausted_log, budget_exhausted_log,
                )
                raise
            _log_retry_attempt(
                log, full_model, attempt, max_retries,
                decision.wait, budget_remaining,
                client_default_retries, e,
            )
            time.sleep(decision.wait)
            total_wait += decision.wait


async def _retry_first_chunk_async(
    log: logging.Logger,
    full_model: str,
    base_wait: float,
    budget: float,
    max_retries: int,
    open_stream: Callable[[], AsyncGenerator[StreamChunk, None]],
    exhausted_log: Callable[[Exception], None] | None = None,
    budget_exhausted_log: Callable[[Exception], None] | None = None,
    client_default_retries: int | None = None,
) -> tuple[AsyncGenerator[StreamChunk, None], StreamChunk]:
    """Async twin of :func:`_retry_first_chunk_sync`.

    See :func:`_retry_first_chunk_sync` for the shared-factory
    rationale. Closes the abandoned async generator
    (``await agen.aclose()``) on every failed attempt.
    The control flow is shared via the helpers; the per-loop body
    is the unavoidable sync/async glue.
    """
    attempt = 0
    total_wait = 0.0
    while True:
        attempt += 1
        agen = None
        try:
            agen = open_stream()
            # anext() is the async-iteration protocol (mirrors the
            # sync twin's next(gen)); calling __anext__ directly
            # bypasses it and would behave differently for a custom
            # provider returning an async iterator, not a true async
            # generator.
            first_chunk = await anext(agen)
            return agen, first_chunk
        except StopAsyncIteration:
            # The sync twin's empty-first-chunk face: refusing typed
            # here keeps the caller's generator frame from reading it
            # as RuntimeError (PEP 479). The generator closes first
            # (the same deterministic-release law as the sync twin's
            # abandon path); the empty endpoint rides the shared
            # retry decision exactly like the sync twin.
            if agen is not None:
                await _aclose_quietly(
                    agen, log, full_model, "empty stream cleanup"
                )
            _provider = (
                full_model.split("/", 1)[0] if "/" in full_model
                else full_model
            )
            _empty = LLMKitProviderError(
                _provider, None,
                "stream returned no chunks (empty response; the "
                "stream ended before its first chunk)",
            )
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                _empty, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "retry":
                _log_retry_attempt(
                    log, full_model, attempt, max_retries,
                    decision.wait, budget_remaining,
                    client_default_retries, _empty,
                )
                await asyncio.sleep(decision.wait)
                total_wait += decision.wait
                continue
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, _empty, log, full_model,
                    max_retries, total_wait, budget,
                    exhausted_log, budget_exhausted_log,
                )
            raise _empty
        except _NON_RETRYABLE:
            # Release the async generator on the non-retryable path
            # (deterministic close, not GC).
            if agen is not None:
                await _aclose_quietly(
                    agen, log, full_model, "non-retryable cleanup"
                )
            raise
        except Exception as e:
            # Async generator cleanup must not mask the original
            # error. Log the cleanup failure and let the original
            # 'e' propagate to the retry decision logic below.
            if agen is not None:
                await _aclose_quietly(agen, log, full_model, "retry cleanup")
            # Shared decision; this loop owns the
            # async-generator cleanup + await asyncio.sleep execution.
            budget_remaining = budget - total_wait
            decision = _decide_retry(
                e, attempt, max_retries, budget_remaining, base_wait
            )
            if decision.action == "rethrow":
                raise
            if decision.action in ("exhausted", "budget_exhausted"):
                _emit_exhausted(
                    decision.action, e, log, full_model,
                    max_retries, total_wait, budget,
                    exhausted_log, budget_exhausted_log,
                )
                raise
            _log_retry_attempt(
                log, full_model, attempt, max_retries,
                decision.wait, budget_remaining,
                client_default_retries, e,
            )
            await asyncio.sleep(decision.wait)
            total_wait += decision.wait


