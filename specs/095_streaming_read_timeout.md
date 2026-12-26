# 095 -- Streaming Read Timeout

The per-event read timeout is
live: every provider's streaming requests carry a per-request
``httpx.Timeout(connect=stream_connect_timeout, read=stream_timeout)``,
default ``900`` seconds. A stalled stream raises
``LLMKitStreamTimeoutError`` (a ``LLMKitStreamError`` subclass carrying
``partial_text`` per spec 096).

## Mechanism

httpx applies the **read timeout between chunks** at the socket
level, for both sync and async transports. Verified empirically: a stalled chunked SSE server with
``Timeout(30.0, read=1.0)`` delivers the first line, then raises
``httpx.ReadTimeout`` at exactly 1.0s on the stalled read. No
``SyncByteStream`` wrapper, no watchdog thread, no
``iter_lines(timeout=...)`` (that API does not exist).

The per-request timeout object (all six providers, sync + async):

```python
with self._transport.client().stream(
    "POST", url, ...,
    timeout=httpx.Timeout(None, connect=self.stream_connect_timeout,
                          read=self.stream_timeout),
) as resp:
    for raw_line in resp.iter_lines(): ...
```

The **total** timeout is ``None`` (unbounded) by design: a stream's lifetime is bounded by the read *gap*
(``stream_timeout``) and the connect window, never by the
non-streaming total. Unbounded total
+ bounded read gap is the shape every other HTTP client uses for
long-lived streams.

## Defaults

- ``stream_timeout = 900.0`` — the maximum read **gap** between two
  consecutive stream events. 900 is a safety-net default sized 50%
  above Anthropic's documented legitimate 5-10 minute tool-use
  pauses (a gap timeout must never fire on legitimate traffic;
  600 would sit exactly at the documented ceiling). Callers tune
  per provider: ``AnthropicProvider(stream_timeout=60.0)`` for
  interactive use, higher for long tool chains.
- ``stream_connect_timeout = 5.0`` — unchanged (connection
  establishment only).
- ``timeout = 300.0`` — total-request timeout for **non-streaming**
  calls only. Streaming calls pass ``total=None``; a stream
  that never stalls is never killed, and a stream that stalls is
  killed by the read gap, with the typed ``LLMKitStreamTimeoutError``.

## Error mapping
- **Mid-stream stall:** ``httpx.ReadTimeout`` →
  ``LLMKitStreamTimeoutError`` (new error, subclass of ``LLMKitStreamError``).
  Single-sourced for EVERY provider at the outer level of the
  shared streaming template
  (``llmkit.stream_template.stream_template`` /
  ``astream_template`` -- all six providers, Anthropic, OpenAI,
  vLLM, Ollama, Gemini, openai-responses, route their streaming
  pair through it; the
  template's outer ``except httpx.ReadTimeout`` calls
  ``lifecycle.read_timeout_error(e)``). No provider maps inline
  anymore. The client-level wrapper
  (``_StreamSession.wrap_error``, spec 096) attaches the
  accumulated ``partial_text`` before the caller sees it.
- **First-chunk timeout:** rides the normal spec-091 retry loop as
  a transport error; retried like any transient failure.
- **Mid-stream timeouts are NOT retried** (the spec 091
  first-chunk-only retry boundary stands).

### The outer-level mapping contract (stream_template)

Both wrap points in the template keep the SAME type + message
(the tier difference lives in WHERE they raise, not in WHAT
they raise). httpx sends the request on context entry, so the
context entry sits INSIDE the outer try: connect/TLS/DNS errors
during context entry map to
``LLMKitProviderError(provider, None, "transport error: ...")`` -- never
a raw httpx leak. Mid-stream transport failures (a connection
reset between chunks) propagate out of the pump into the same
outer ``except (httpx.HTTPError, ssl.SSLError)`` arm and map to
``LLMKitProviderError`` the same way. ``httpx.ReadTimeout`` from either
tier (the header read at context entry, or the between-chunk gap
mid-stream) maps to ``LLMKitStreamTimeoutError`` (the section above).
Three more outer arms complete the mapping: the ``LLMKitError``
hierarchy re-raises unchanged (the lifecycle still marks errored),
and any non-transport, non-LLMKit exception inside the provider's
hooks (a ``step_fn`` or payload-build bug) wraps in
``LLMKitProviderError("stream pump failed: ...")`` -- the
caller-facing streaming contract stays the ``LLMKitError``
hierarchy, never a raw leak. A ``TypeError`` inside the provider's
hooks is the delimited third arm: it re-raises BARE (the lifecycle
marks errored) -- a hook-shape bug is a programming face, not a
wire error; the deliberately-bare pass-through is the contract.

The template's cleanup contract: the pump generator is closed in
a ``finally`` -- every exit path (clean, errored, or
consumer-abandoned) closes the pump exactly once so the
underlying line iterator unwinds exactly once, with no
per-except-arm closes. The outermost ``finally`` is the truncated
marker: it delegates to the provider's ``final_chunk_fn`` closure
and yields whatever it returns (``None`` suppresses the marker on
the error path) -- this is the stall/cut path's guaranteed
cleanup seam.

## Retry interaction

``LLMKitStreamTimeoutError`` is a ``LLMKitStreamError`` → ``LLMKitProviderError``.
``_is_retryable`` is status/type-based (LLMKitRateLimitError,
JSONDecodeError, and LLMKitProviderError with status None/408/5xx are
retryable; everything else falls to non-retryable). Mid-stream
errors never reach the retry loop (the loop only wraps
first-chunk acquisition), so no interaction in practice.

## Testing

- The per-request timeout object's shape — ``Timeout(None,
  connect, read)`` (unbounded total, bounded connect + read gap),
  constructed exactly as the providers construct it.
- Every streaming call passes the streaming read timeout; no
  streaming (or ping) timeout carries the non-streaming total
  (``self.timeout``, 300s).
- Exactly the documented provider set wires the streaming timeout;
  the registry is not walked for the wiring — no flag, no
  entries.
## Streaming unification

The stream-template work introduced ``StreamLifecycle``
(``llmkit.stream_lifecycle``), a shared state object used by
the streaming methods of the providers (all six now share the
``stream_template`` skeleton; see spec 097). It owns the
truncated-chunk contract (``clean_exit``,
``errored``, ``stop_reason``, ``final_usage``) and the
``ReadTimeout`` → typed-error mapping.

This replaced duplicated, invariant-critical logic that was
copy-pasted across four streaming methods (Anthropic sync + async,
OpenAI sync + async). The SSE double-yield bug is now
unrepresentable: the parser is merged into a single code path and the lifecycle state is owned by one object per stream
(the template widened the unification to all providers and
both wire families).