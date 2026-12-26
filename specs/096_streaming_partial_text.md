# 096 -- Streaming Partial Text Tracking

When a streaming provider encounters an error mid-flight, the
caller receives a `LLMKitProviderError` (or subclass) from the iterator.
The error does not carry the partial text that was accumulated
before the failure — the caller must manually track it.

The package defines a `LLMKitStreamError` exception and a client-level
iterator wrapper that tracks partial text, so callers don't need
to manually buffer chunks themselves.

## The problem

When a streaming call fails mid-flight, the consumer receives
an exception from the iterator:

```python
try:
    for chunk in client.complete_stream(messages, model="anthropic/claude-haiku-4-5-20251001"):
        buffer += chunk.text
except LLMKitProviderError as e:
    print(f"Error: {e}")  # No partial text here
    # caller already has `buffer`, but this is manual and fragile
```

The caller must manually track `buffer` to know what text was
produced before the error. If the caller does not track it
themselves, no partial text is available at all.

## The solution

**Buffering lives on the client, not the provider.** The client
wraps the provider's iterator with a partial-text tracking layer
that catches errors and attaches the accumulated text. Providers
keep their existing streaming code intact.

```
LLMClient.complete_stream()
    └── _wrap(
            └── Provider.complete_stream()
                └── client-side partial-text wrapper
                    └── provider SSE iterator
```

### New exception class

```python
class LLMKitStreamError(LLMKitProviderError):
    """Error raised during streaming that includes partial text."""
    
    partial_text: str  # text accumulated before the error (content, never the error-message cap: the caller already received these chunks on the wire)
    
    def __init__(
        self,
        provider: str,
        status: int | None,
        message: str,
        partial_text: str = "",
    ) -> None:
        self.partial_text = partial_text
        super().__init__(provider, status, message)
```

### Client-level wrapper

The sync and async wrappers share one policy object,
`_StreamSession` (``llmkit.stream_session``). The session owns partial-text
accumulation, the error policy below, and clean-exit usage
recording; the `_wrap()` generators keep only their sync/async
mechanics. The wrapper lives in
`LLMClient.complete_stream._wrap()` /
`AsyncLLMClient.acomplete_stream._wrap()` around the provider
iterator, tracking partial text and raising `LLMKitStreamError` on
failure:

```python
class _StreamSession:
    """Shared stream state + error policy."""
    __slots__ = ("provider_key", "model_name", "last_chunk",
                 "_text_parts", "clean_exit")

    def note_chunk(self, chunk: StreamChunk) -> None:
        """Track a yielded chunk: last-chunk + partial-text accumulation
        (+ the aggregate streamed-text cap: a running total over
        ``max_stream_text`` raises ``LLMKitStreamTextOverflowError``,
        default ``DEFAULT_MAX_STREAM_TEXT``)."""
        self.last_chunk = chunk
        if chunk.text:
            self._text_parts.append(chunk.text)
            # partial_text is a read-only property joining the list
            # buffer (amortized O(n) append, never str += concat).

    def wrap_error(self, error: Exception) -> Exception:
        """Apply the stream error policy; return the error to raise."""
        # LLMKitStreamError: returned as the SAME object (identity,
        #   traceback, and original message preserved); the session's
        #   partial_text is a merge: the session's buffer rides in
        #   front of the provider's own (usually empty).
        # LLMKitAuthError / LLMKitRateLimitError / LLMKitNotSupportedError / LLMKitQuotaError
        #   pass through unwrapped --
        #   actionable errors the caller catches specifically.
        # LLMKitStreamTimeoutError: returned as the SAME object with the
        #   session's partial_text merged in front of the provider's own.
        # Everything else: wrapped in a NEW LLMKitStreamError with
        #   partial_text attached; the call site preserves the
        #   original as __cause__.
```

(The sync/async `_wrap()` generators keep only their mechanics --
yield vs async-for, `gen.close()` vs `await agen.aclose()` --
and call `note_chunk` / `wrap_error`.)

### Clean-exit usage recording

The session's third responsibility (after accumulation and the
error policy): usage is recorded ONLY on a clean exit -- the
generator exhausted without an exception -- when the LAST chunk
carries usage. `usage_to_record()` returns that last chunk's
`usage` dict, or `None` when the stream errored, was abandoned, or
ended without a usage-bearing chunk. A mid-stream failure
records NOTHING: stale or partial usage is never written to the
client's totals.

### Error handling in the provider loop

The provider itself does NOT catch streaming errors and convert
them — the client wrapper handles all error interception uniformly.
The provider's existing `except` handlers remain unchanged:

- **HTTP errors** (`httpx.HTTPError`) — provider converts to
  `LLMKitProviderError`, which the client wrapper intercepts and
  upgrades to `LLMKitStreamError` with `partial_text`.
- **Typed mid-stream errors** (Anthropic SSE error events) —
  provider converts to `LLMKitAuthError`/`LLMKitRateLimitError`/etc., which
  the client wrapper also intercepts.
- **JSON parse failures** — same as above.

The client wrapper catches **all** exceptions from the provider
iterator except types that pass through unchanged:
`LLMKitAuthError` (actionable — callers catch it specifically),
`LLMKitRateLimitError` (actionable), `LLMKitQuotaError` (actionable),
`LLMKitNotSupportedError` (actionable — capability error, not a
stream error), `LLMKitRequestError`, `LLMKitConfigurationError`,
and `LLMKitLifecycleError` (a caller-input or permanent fault
arrives typed at the call site, never as a stream error carrying
partial text).
`LLMKitStreamError` and `LLMKitStreamTimeoutError` are returned as the SAME
instance with the session's accumulated `partial_text` attached in
place (the provider's own `partial_text` is usually empty — it can't
track what the client already yielded). Returning the same object
preserves the original exception's identity, args, subclass
attributes, and traceback; the call site sees `wrapped is e` and
re-raises bare. Any other exception is
wrapped in a NEW `LLMKitStreamError` with the accumulated buffer, and the
call site preserves the original as `__cause__`.

The truncated marker itself is the provider's `final_chunk_fn` contract:
OpenAI flushes any in-flight tool calls (cut-off-tolerant, at the
template's `final_chunk_fn` seam) beside the marker so a caller
can act on committed calls; a truncation never yields a bare
partial tool-call chunk.

The `LLMKitAuthError`, `LLMKitRateLimitError`, and `LLMKitNotSupportedError`
are not wrapped in `LLMKitStreamError`. They pass through
unwrapped so callers can catch them specifically from a stream context
(e.g. ``except LLMKitAuthError`` to handle mid-stream auth failures).
`ValueError` and `TypeError` are not in the passthrough list.
The retry classifier is type/status-based only (spec 091); the one `ValueError`
that is retryable is `JSONDecodeError` (a truncated 200 body),
and it is retried at the first-chunk boundary, never mid-stream.
A plain `ValueError` surfacing mid-stream is not retried and
will be wrapped in `LLMKitStreamError`. `TypeError` is a programming
bug and will also be wrapped.

### Where it wires up

The wrapper is applied in `LLMClient.complete_stream()`:

```python
def complete_stream(self, messages, *, model=None, ...):
    provider, full_model = ...  # model resolution (spec 030)

    def _wrap() -> Iterator[StreamChunk]:
        session = _StreamSession(provider.provider_key, model_name)
        gen, first_chunk = _retry_first_chunk_sync(...)  # spec 091
        for chunk in gen:
            session.note_chunk(chunk)
            yield chunk
        # ... clean-exit usage recording; on error:
        #   raise session.wrap_error(e)

    yield from _wrap()
```

The `_wrap()` generator is a thin layer around the provider's
iterator. It yields chunks unchanged when no error occurs. It
only changes behavior when an error is raised (the policy lives
in `_StreamSession.wrap_error`).

## Exception hierarchy

`LLMKitStreamError` inherits from `LLMKitProviderError` so existing
`except LLMKitProviderError` handlers continue to work. Callers that
want to access `partial_text` can catch `LLMKitStreamError` directly:

```python
try:
    for chunk in client.complete_stream(messages, model="..."):
        ...
except LLMKitStreamError as e:
    print(f"Partial text: {e.partial_text}")
    print(f"Error: {e}")
except LLMKitProviderError as e:
    print(f"Other error: {e}")
```

`LLMKitStreamError` is NOT a subclass of `LLMKitRateLimitError` or
`LLMKitAuthError`; it wraps them. Callers that want to inspect the
root cause should catch `LLMKitStreamError` and inspect
`e.__cause__` or check the error message.

The `LLMKitAuthError`, `LLMKitRateLimitError`, and `LLMKitNotSupportedError`
pass through the stream wrapper **unwrapped**. Callers who need to
catch these specifically from a stream context can do so directly
(``except LLMKitAuthError``, ``except LLMKitRateLimitError``,
``except LLMKitNotSupportedError``). They will NOT be `LLMKitStreamError` instances
and will NOT carry `partial_text` — callers who need the partial text
for these error types should buffer it themselves.

## CLI behavior

The CLI already displays the error message from `LLMKitProviderError`.
With `LLMKitStreamError`, it can optionally show `partial_text`:

```
ERROR: stream read timeout after 60.0s: Connection reset by peer
Partial text: Hello, world. This is the text that was produced before the error.
```

The CLI should not change behavior unless explicitly configured to
show partial text.

## Testing

New tests verify that:

1. Streaming errors include `partial_text` in the exception
2. The partial text is the accumulated text before the error
3. Non-error streaming still works correctly (wrapper is transparent)
4. The exception hierarchy is preserved (`LLMKitStreamError` is subclass of `LLMKitProviderError`)
5. Wrapping does not interfere with retry logic (spec 091)
6. Wrapping does not interfere with async streaming (spec 092)

## Backwards compatibility

The change is fully backwards compatible:

- All existing `except LLMKitProviderError` handlers continue to work
- `LLMKitStreamError` is a subclass of `LLMKitProviderError`
- No API changes to provider `complete_stream()` method signatures
- No changes to `StreamChunk`
- The client wrapper is transparent when no error occurs

