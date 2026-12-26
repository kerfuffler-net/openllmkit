# 091 -- Retry Policy

When a call to an external provider fails, the client may retry
automatically. This spec defines which errors are retryable, the
backoff strategy, logging behavior, and the public API.

## Public API

`LLMClient` carries three retry parameters (on `ClientConfig`,
with `_UNSET`-sentinel constructor overrides per spec 100) and
optional per-call overrides on `complete()` /
`complete_stream()` / `embed()`.

```python
class LLMClient:  # constructor on ClientMixin (client.py)
    def __init__(
        self,
        config: ClientConfig | None = None,
        *,
        # _UNSET sentinels: passed overrides the config field,
        # omitted keeps it. DEFAULTS live on ClientConfig.
        default_retries: int | None = _UNSET,   # max retry attempts (3)
        retry_budget: float | None = _UNSET,    # max total seconds (30.0)
        retry_backoff: float | None = _UNSET,   # initial backoff (0.5)
    ): ...

    def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        # Retry overrides for this call:
        retries: int | None = None,        # None = use default_retries
        retry_budget: float | None = None, # None = use default
        retry_backoff: float | None = None,# None = use default
    ) -> ChatResponse: ...
```

Overrides use the instance default when `None`. `retries=0` means
no retries (immediate failure on first error).

## Default values

| Parameter | Default | Meaning |
|---|---|---|
| `default_retries` | 3 | Three retry attempts |
| `retry_budget` | 30.0 seconds | Total wall-clock budget |
| `retry_backoff` | 0.5 seconds | First retry waits 0.5s |

### None normalization at construction

The documented None-clears contract lets a caller pass
`default_retries=None` / `retry_budget=None` / `retry_backoff=None`
to clear a config field. A raw `None` reaching the retry loops
would raise `TypeError` on the first *failed* attempt (`budget -
total_wait` with `budget=None`, or the `attempt > max_retries`
comparison with `max_retries=None`), so the client normalizes the
three values at the single storage point in `ClientMixin.__init__`:

| Value passed | Normalized to | Meaning |
|---|---|---|
| `default_retries=None` | `0` | an explicit None means "no retries" |
| `retry_budget=None` | `float("inf")` | unlimited budget |
| `retry_backoff=None` | `0.5` | the class default base wait |

A per-call `retries=None` / `retry_budget=None` /
`retry_backoff=None` override is resolved against these normalized
instance values (so a None override means "use the instance
default", not "clear it again"). A successful call never touches
these values, so the normalization only matters on the failure
path -- which is exactly when retries are needed.

These values were chosen for typical LLM usage patterns:
- 3 retries covers brief network hiccups and rate-limit windows
- 30s budget prevents hanging on persistent failures
- 0.5s initial backoff is fast enough to not be noticeable, slow
  enough to avoid immediate re-triggering

## Backoff strategy

Exponential backoff with jitter:

```
retry N (1-indexed):
    base_wait = min(retry_backoff * 2^(N-1), retry_budget_remaining)
    wait = min(base_wait * jitter, retry_budget_remaining)
    jitter = uniform(0.75, 1.25)   # ±25%
```
The jittered wait is re-capped to the remaining budget by the
final `min` (a jittered wait above the budget is clamped).

The jitter source is a dedicated, process-wide `random.Random`
instance -- seedable for deterministic tests through the public
helper `llmkit.retry.seed_jitter(seed)` (every later retry wait
deterministic until re-seeded).

The `retry_budget` is the **total wall-clock time** for all retry
waits combined. If 3 retries at 0.5s/1s/2s = 3.5s total wait,
and the budget is 30s, the full backoff schedule applies. If the
budget is 2s, the third retry waits the REMAINING budget only
(capped-wait: a positive fraction of its scheduled 2s -- a wait
never exceeds the budget's remainder).

When the budget is exhausted, the last error is raised immediately
— no further waits.

The backoff input is clamped at the single choke point
(`_compute_retry_wait`): `backoff = max(backoff, 0.0)`. A negative
`retry_backoff` (a misconfigured option) would otherwise produce a
negative wait and a `ValueError` from `time.sleep()` /
`asyncio.sleep()` mid-retry. All four retry loops (sync/async x
complete/stream) compute their wait through this one function.

## Retryable vs non-retryable errors

### Retryable

- **5xx errors** (`LLMKitProviderError` with any status >= 500)
  — the server had a transient issue
- **408 Request Timeout** (`LLMKitProviderError` with status 408)
  — the server itself timed out and asks for a retry; the provider
  SDKs (OpenAI, Anthropic) both retry 408
- **`LLMKitRateLimitError`** — provider rate-limit window; backoff is
  the correct response
- **`JSONDecodeError`** — a 200 response whose body was
  truncated mid-JSON (network hiccup); a transient condition that
  fails identically on no retry but may succeed on the next
- **`LLMKitMalformedResponseError`** — a truncated/malformed 200
  body wrapped at the transport boundary; the typed face of the
  same transient condition, checked beside `JSONDecodeError` in
  `_is_retryable`
- **Transport errors** (`LLMKitProviderError` with `status=None`)
  — connection refused, timeout, DNS failure; transient

### Non-retryable (short-circuit immediately)

- **`LLMKitAuthError`** — wrong credentials; won't fix by retrying
- **`LLMKitQuotaError`** — out of funds; retry wastes time
- **`ValueError`** / **`TypeError`** / **`LLMKitNotSupportedError`**
  — programming errors; retry changes nothing (``ValueError`` is
  not a ``_NON_RETRYABLE`` tuple member -- it falls through to the
  general catch and reads non-retryable at ``_is_retryable``; end
  behavior identical). Retry decisions are
  type/status-based only: every HTTP failure is already classified
  into a typed error at the boundary (spec 090/091), so no
  message-phrase matcher is consulted. The one `ValueError`
  that IS retryable is `JSONDecodeError` (listed above).
- **`LLMKitRequestError`** — bad input for this call (bad message
  shape, bad option values); retrying the same input fails
  identically. `LLMKitRequestTooLargeError` subclasses it, so the
  `isinstance(err, _NON_RETRYABLE)` check catches it directly — not
  by fallthrough.
- **4xx errors** (`LLMKitProviderError` with status 400-499, except 408)
  — bad request, validation, not found; won't fix by retrying
- **`LLMKitConfigurationError` / `LLMKitLifecycleError` /
  `LLMKitJsonError`** — the client-side error family that IS
  non-retryable by FALLTHROUGH in `_is_retryable`: they are not in
  `_NON_RETRYABLE` and match no retryable branch (they are not
  `LLMKitProviderError`s), so the classification falls to the final
  `return False`. Configuration mistakes, wrong-lifecycle usage, and
  unparseable model text are permanent conditions.
- **`LLMKitStreamTextOverflowError`** — the stream-text cap's caller
  policy abort: an `_NON_RETRYABLE` tuple member (it subclasses
  `LLMKitRequestError`, not `LLMKitProviderError`; the explicit
  membership keeps the abort non-retryable regardless) — the abort
  never retries.

**Key design decision:** 4xx errors are non-retryable. This means
a malformed request or model-not-found failure fails fast. The
exceptions are 5xx (server errors), 408 (request timeout),
transport errors, `JSONDecodeError` (truncated body), and
`LLMKitRateLimitError` (429), which are always retryable because the
server or network — not the request — is at fault.

**Declared retryability (the encoding):** retryability lives ON the
error classes — `LLMKitProviderError` carries ``retryable``;
`None` derives from the rules above (the status rule for provider
errors), a declared `True` / `False` wins, and the shipped
declarations are `LLMKitAuthError` / `LLMKitQuotaError`
non-retryable and `LLMKitRateLimitError` /
`LLMKitMalformedResponseError` retryable. `_is_retryable` reads the
declaration down the MRO; a new provider-error subclass derives
from the status rule unless it declares. One home for the
classification: the class itself, not a parallel table.

**Classification principle:** classify once, decide once.
Classification happens at the boundary (status code → typed error,
spec 090); the retry loop only reads the type. A new transient
failure mode is answered structurally ("what type should that be?")
— never by adding another phrase to a list.

## Streaming behavior

**The retry wrapper only retries the initial HTTP request.** It
does NOT retry a streaming body that drops mid-flight.

When `complete_stream()` is called:
1. The retry wrapper makes the initial HTTP request.
2. If that fails with a retryable error, the wrapper retries.
3. Once the stream starts flowing, the wrapper is done.
4. If the stream drops mid-flight (connection reset, network
   drop), the iterator raises. The caller handles this — no
   automatic retry of the stream body.

This is intentional: retrying a stream means re-sending the
entire message history, which burns tokens on the retry. The
caller has more context about whether a partial stream is
usable and should decide whether to retry their own loop.

## Logging

Retries are logged at different levels based on severity:

### DEBUG — routine retries

Each retry attempt is logged at `DEBUG` level:

```
DEBUG [llmkit.llmclient] retrying openai/gpt-4o after LLMKitRateLimitError attempt 1/3, wait 0.5s, budget 29.5s remaining
```

(One line; the attempt is logged as `attempt+1` and the error is
named by type.)

This is quiet for normal operation. A single retry from a brief
hiccup does not generate console output.

### INFO — retry storm alert

If the number of retries exceeds the configured `default_retries`
threshold, each additional retry is logged at `INFO` level:

```
INFO [llmkit.llmclient] retry storm: openai/gpt-4o attempt 4/3 (default 3), wait 4.0s, budget 25.5s remaining (error: LLMKitRateLimitError)
```

This alerts the caller to a sustained issue — retries that exceed
the expected budget are worth seeing in production logs.

### WARNING — budget exhausted

When the retry budget is exhausted (the budget ran out with
retries still remaining -- the give-up face distinct from
retries-exhausted):

```
WARNING [llmkit.llmclient] openai/gpt-4o failed: retry budget exhausted (9.2s used, 10.0s budget) last error: LLMKitRateLimitError: slow down
```

This is logged when the retry budget runs out mid-loop, before
the retry arithmetic gives up. It tells the caller: "we tried,
but it didn't work." The retries-exhausted face -- the same
give-up shape after the LAST retry attempt -- keeps its own
"failed after N retries" wording, so operators matching log
lines never conflate budget exhaustion with retry exhaustion.

The stream path logs its own wording through the
`exhausted_log` / `budget_exhausted_log` hooks the client engine
passes to the first-chunk loops (instead of the retry.py
default wording):

```
WARNING [llmkit.llmclient] openai/gpt-4o stream failed after 3 retries: LLMKitRateLimitError: slow down
WARNING [llmkit.llmclient] openai/gpt-4o stream budget exhausted: LLMKitRateLimitError: slow down
```

(async twins: "... async stream failed after ..." / "... async
stream budget exhausted: ...").

### Summary at INFO — call succeeded after retries

When a call succeeds after one or more retries, a summary is
logged at `INFO` level:

```
INFO [llmkit.llmclient] openai/gpt-4o succeeded after 2 retries (total wait: 1.5s, total tokens: 12400 in / 3200 out)
```

(Without usage on the response the summary drops the token
segment.)

This gives operational visibility into call health without
spawning debug-level noise.

## `LLMClient` internal state

The retry state is local to each `complete()`/`complete_stream()`
call — no persistent state on the client object. Each call gets
a fresh retry budget counter.

The `LLMClient` stores the default retry config at construction:

```python
# The values are normalized at construction (None -> 0 / inf / 0.5)
# and stored via the ClientConfig merge; the retry loops read the
# shared llmclient logger (no "retry" child logger exists):
self._log = logging.getLogger("llmkit.llmclient")
```

## Thread safety

The retry wrapper operates on the caller's thread. The httpx
`Client` used by the provider is thread-safe by design. Concurrent
`complete()` calls each get their own retry budget — no shared
state between retry attempts on different calls.

## Edge cases

### `retries=0`

No retries. The call fails immediately with the first error.

### `retries=1`

One attempt (the original) + one retry. Same as `default_retries=1`.

### `retry_budget=0`

The budget is exhausted before any wait is computed: the FIRST
failure raises immediately -- no retries happen at all.
(`budget_remaining <= 0` is checked before the wait calculation;
the loop logs budget exhaustion and re-raises.)

### Multiple errors in sequence

The wrapper tracks the last error. Each retry attempt uses the
error type from the most recent failure to decide if the next
retry is retryable. If an error is non-retryable, the loop exits
immediately.

## Shared retry machinery

The retry loop (backoff, budget accounting, retryable-error
classification, storm-alert logging) is shared by the four call
sites (sync/async x complete/stream) via module-level helpers in
`llmkit/retry.py`:

- `_retry_loop_sync` / `_retry_loop_async` — non-streaming retry
  loop; the call site supplies a per-attempt callback.
- `_retry_first_chunk_sync` / `_retry_first_chunk_async` — stream
  retry (generator creation + first chunk); closes the abandoned
  generator on EVERY failed attempt — including the non-retryable
  path (the non-retryable short-circuit closes the live
  HTTP connection too) — via `_close_quietly` /
  `_aclose_quietly` (`gen.close()` / `await agen.aclose()`). Cleanup
  failures are logged at WARNING and never mask the original
  error.
- The loop delegates the DECISION to the pure `_decide_retry` /
  `_RetryDecision` pair (`"retry"` / `"exhausted"` /
  `"budget_exhausted"` / `"rethrow"`), shared by ALL FOUR loops with
  a documented check order: (1) `_is_retryable` first — a
  non-retryable error rethrows immediately, no log, no budget
  math; (2) `attempt > max_retries` — retries exhausted (checked
  BEFORE the budget so an overrun reports exhaustion, not budget);
  (3) `budget_remaining <= 0` — budget spent; (4) otherwise retry
  after the `_compute_retry_wait` seconds. The first-chunk loops
  take `exhausted_log` / `budget_exhausted_log` hooks so the client
  engine supplies its own streaming-flavored messages (see the
  Logging section).
- The jitter RNG is a dedicated seedable module-level
  `random.Random()` instance: tests seed it through the public
  helper `llmkit.retry.seed_jitter(42)` to make retry wait times
  deterministic.
- `_is_retryable` is module level
  (the mixin carries no delegating method).
- The retry loops call `_log_retry_attempt`, which constructs the
  `RetryContext` and calls `_log_retry_from_ctx`; the storm alert
  compares the
  per-call attempt count against the client baseline
  (`client_default_retries` on the context), not the per-call
  `retries=` override.

The public API (`retries`, `retry_budget`, `retry_backoff` kwargs)
is unchanged.
