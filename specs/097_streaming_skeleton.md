# 097 -- Streaming Skeleton

The shipped skeleton is
`llmkit.stream_template.stream_template` (sync)
/ `astream_template` (async, same module),
used by ALL SIX providers (Anthropic, OpenAI, vLLM, Ollama, Gemini,
openai-responses)
with per-provider callbacks carried in one frozen `StreamHooks`
value: `open_stream`, `http_error`, `events`,
`step_fn`, `stop_after`, `lifecycle`, `final_chunk_fn`. The
templates take `provider_key`, `method`, `messages`, `hooks`.
Shared builders `build_stream_timeout(connect, read)` and
`stream_http_error(provider, model, options)` replace the
per-provider copies. The shared `StreamLifecycle` rides in the hooks.
All six OpenAI-wire/native providers (Anthropic, OpenAI, vLLM,
Ollama, Gemini, openai-responses) use it. Streaming is not per-provider.

## The shipped template's contracts

The shipped `stream_template` locks in these behaviors:

- **The bounded error-body read.** On a 4xx, the body is read for
  the error message, but a FAILED read must not discard the
  known status code: `_bounded_error_read` (the shared template
  home) reads `iter_bytes()` under an error-body byte cap and
  rebuilds a headerless `httpx.Response` from the head it got;
  on a failed read it builds a bodyless placeholder. Either way
  the typed error is raised from the rebuilt response, the
  status code intact.
- **ReadTimeout maps at the OUTER level** (spec 095): a read
  timeout during the pump OR during context entry is a
  `LLMKitStreamTimeoutError` via `lifecycle.read_timeout_error`;
  mid-stream transport failures map to `LLMKitProviderError`.
- **Pump-close-in-finally.** The pump generator is closed
  in a `finally` on every exit path -- clean, errored, or
  consumer-abandoned -- so the underlying line iterator unwinds
  exactly once; no per-except-arm closes.
- **The truncated-marker finally delegates to `final_chunk_fn`.**
  The outermost `finally` calls the provider's closure and yields
  whatever it returns (`None` suppresses the marker -- the
  lifecycle's suppression contract on the error path).
- **Gate-before-empty-message ordering.** The template's
  preflight enforces the empty-list guard and full
  `validate_messages` for every provider's streaming pair, while
  provider-specific gates (e.g. Ollama's cloud structured-output
  gate) run in the provider's method body BEFORE the template is
  entered, preserving the pinned gate-beats-empty-message order.

## `stream_pump.pump` / `apump` (the second shared combinator)

Distinct from the template itself, `llmkit.stream_pump` supplies
the pump combinators: `pump(lines, step_fn, stop_after=...)` /
`apump(...)` drive a provider's step function over a sync/async
wire-event sequence, stopping after `stop_after()` (the
lifecycle's `clean_exit`) returns true. The template calls them
with `events(resp)` as the lines iterable and the provider's
`step_fn`; the pump owns the per-line step loop, the template
owns the HTTP context, error mapping, and cleanup.

