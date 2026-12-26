# 107 -- Module Architecture

This spec is the module map: one home per concern, so
contributors and readers find where each mechanism lives.

## Doctrine

- **Async is the source of truth; sync is a bridge**: every
  sync path runs the same async orchestration via
  `transport.run_sync` (the calling thread's cached Runner), injecting
  `transport.sync_post_coro` (a coroutine wrapper around the sync
  wire op). A sync caller NEVER allocates an `httpx.AsyncClient`.
- **Model catalog:** the client passes provider live rows
  through `resolve()` (spec 050) and composes model facts itself;
  no delegate composes model facts.
- **Share the pump, not the semantics** (streaming): loop
  mechanics are shared; provider quirks live in per-provider step
  helpers.
- **One home, no aliases:** a mechanism has one module home --
  no re-export shims, no dual sources of truth.

## Module map (one home per concern)

### `llmkit.transport` -- ProviderTransport

Owns the httpx Client/AsyncClient pair and the raw wire ops.

- `init_client(client=None)`: sync client created exactly once
  (validate-then-allocate; subclasses call `_init_client()` at the
  end of their `__init__`).
- `client()` / `async_client()`: accessors; async is LAZY
  (double-checked under a lock; sync-only usage never allocates).
- `post` / `get` / `apost`: wire ops wrapping `httpx.HTTPError` AND
  `ssl.SSLError` (the async path can leak a raw SSLError on a
  mid-read failure -- e.g. a bad-record-MAC alert) in `LLMKitProviderError`.
- `parse_json`: JSON decode + top-level-object guard.
- `run_sync` + `sync_post_coro`: the single sync->async bridge.
- `close` / `aclose`: each closes only its own client; WARNING logs
  on cleanup failures.

Providers hold it as `self._transport` (built by the ABC
`__init__`). Tests inject fakes at `_transport._client` /
`_transport._async_client`. The mock provider overrides the
TRANSPORT (`_MockProviderTransport.post/apost`), not the ABC.

### `llmkit.model_catalog` + `llmkit.model_info` -- the model-data accessors

`llmkit.model_catalog` is the era-loader home on the bundled-data
reader chain (`model_info -> model_catalog -> model_read ->
model_info_parse`): `ModelInfoLookup`, its one-era `_Loaded` record,
data-path confinement, the load policy
(absent/corrupt/refuse-degrade), and the stub-declared no-bundle
degrade probe; `llmkit.model_info` is the sealed public face that
re-exports the names. The `get_lookup` door is registry-shaped: an
unregistered provider key refuses typed (a typo'd key cannot read
as an empty catalog); direct `ModelInfoLookup` construction stays
the test-double face. The client owns the resolved-row cache and
composes model facts through the one ladder (spec 050). The provider
keeps only transport-level memoization of its live listing
(`_models_full_cache`) and the default `list_models` /
`list_models_full` bodies. Bundle-level reads that are not per-model
ladder fields (billing vocabulary, bundled id list, prefix checks) go
through the `model_info` door functions.

### `llmkit.orchestration` -- non-streaming op orchestration

`aop_complete(provider, ...)` / `aop_embed(provider, ...)`: the
validate -> pre-flight -> payload -> POST -> status -> parse
pipeline, async-shaped, written once. The ABC's `_aop_*` /
`_do_*` seams remain on `LLMProvider` (providers and the mock call
them on `self`) and delegate here, injecting the transport.

### `llmkit.stream_pump` -- framing + the pump

- SSE framing: `iter_sse_lines` / `aiter_sse_lines` yield frozen
  `SSEEvent` objects -- `kind` DATA/DONE, `event_type`, `data`;
  `[DONE]` is an observable terminator event.
- NDJSON framing: `iter_ndjson_lines` / `aiter_ndjson_lines`.
- `pump(iter, step, stop_after)` / `apump(...)`: the shared
  sync/async generator loops. Each provider supplies a step
  helper (`_step_gemini_sse_event`, `_step_ollama_stream_line`,
  `_openai_stream_step`, `_process_anthropic_stream_event`,
  `_responses_stream_step`) and a
  `stop_after` predicate (its clean-exit condition); the pump owns
  yield/close discipline. Terminal chunks carry `final=True`
  in all five stream households.

### `llmkit.stream_template` -- the streaming method skeleton

The sync/async streaming scaffolding every provider shares (HTTP context
entry, the 4xx body read, the pump drive, the ReadTimeout ->
LLMKitStreamTimeoutError mapping, transport-error wraps, pump close). Providers
supply preflight and one frozen `StreamHooks` value (open_stream, http_error, events, step_fn, stop_after, lifecycle, final_chunk_fn); shared builders `build_stream_timeout` and `stream_http_error` live beside it.

### `llmkit.client_engine` -- client op engines

The client-side orchestration, one home:

- Frozen op dataclasses: `_CompleteOp`, `_EmbedOp`,
  `_EmbedImagesOp`, `_TranscribeOp`, `_SpeakOp`, `_GenerateImageOp`
  (call state, no
  lambdas, no reflection).
- Engines: `_execute_complete_sync/_async` (retry loop +
  success-after-retry log + usage recorded exactly once after the
  loop), `_execute_embed_sync/_async` (uniform retry policy),
  `_execute_embed_images_sync/_async` and
  `_execute_transcribe_sync/_async` (deterministic local routes:
  resolve + delegate, no retry loop),
  `_execute_generate_image_sync/_async` (the gemini/network media
  door, one typed call), `_execute_complete_stream_sync/_async` (eager part at the call;
  first-chunk retry, spec-096 session policy, clean-exit-only
  usage recording; generator passthrough, no buffering).

`LLMClient` / `AsyncLLMClient` public methods are thin adapters:
build the op, hand it to the engine. The spec-092 public surface
and the sync/async twins are the public contract (the
record_usage split is at the public level; async engines are
typed `AsyncLLMClient` so the split has no type erasure).

### `llmkit.client` -- the client package and its seams

The assembly ships as the package root `__init__` (the public
`LLMClient` / `AsyncLLMClient` face); `base.py` holds `ClientMixin`
(the constructor, the `_resolve`/`_resolve_retry` internals, the
model-string splitter) plus the sync/async IO mixins. The
per-concern seams, composed by `ClientMixin`:

- `client/cache.py` -- the provider-cache seam: the get-or-build
  door (one public accessor); a cache build runs outside the
  client lock.
- `client/lifecycle.py` -- the lifecycle seam: the one
  provider-release policy, the displacement park,
  invalidate/swap, the sync close, and the live-async-client
  probe.
- `client/listing.py` -- the listing seam: provider listings and
  the connectivity ping.
- `client/metadata.py` -- the model-info seam: the ladder
  resolve-once door and the per-request row reader.
- `client/usage.py` -- the usage/pricing seam: the cost resolution
  and the record_usage shape gate.

### `llmkit.client_config` -- ClientConfig

The config dataclass + `validate()` + `from_env()` (spec 100).

### `llmkit.stream_session` -- stream-session state

`_StreamSession`: partial-text accumulation, the spec-096 error
policy, and the record-usage-only-on-clean-exit rule. Shared by
the sync and async stream wrappers -- the
generators keep only their mechanics (yield vs async-for,
`gen.close()` vs `agen.aclose()`, sync vs async usage recording).

### `llmkit.json_parse` / `llmkit.json_repair` -- the JSON salvage ladder

`json_repair` is the one central home for repairing broken model JSON
(strip fence, decode, salvage, repair rungs -- content-preserving,
every fired rung named; ambiguity refuses). `json_parse` is the
one-call front door over the ladder for consumers with a uniform
policy; failure raises `LLMKitJsonError` with the rungs/diagnosis.
Consumers that own their own policy compose from the granular
functions instead.

### `llmkit.learning` -- the calibration learner

In-memory, process-wide state for the token estimator's flywheel
(OFF by default, opt-in via `set_learning(True)`). Pure state +
arithmetic: pairs of (raw estimate, actual input tokens), windowed
ratio-of-sums scale, clamped, with a prior that fades as real pairs
arrive. `density.py` owns model-id resolution and the bundled prior
(spec 108).

### `llmkit.provider` -- the ABC seam (capabilities live in `llmkit.capabilities`)

Besides the `_do_*`/`_aop_*` seams and the `_http_error`/
`_map_http_error` hooks, the ABC declares:

- `ProviderCapabilities` -- what a provider declares it supports
  (one frozen object, not a flag per knob); the conservative base
  default is everything-off. `capabilities_of(provider)` reads the
  declaration; a bare object with none reads as the default. The
  client refuses a knob that was never declared. Construction
  validates every declared flag IS a bool (`__post_init__` walks
  fields() -- bool is an int subclass, so a truthy 1 or "true"
  refuses typed instead of riding every check as True) and new
  knobs inherit the gate automatically.
- `capabilities: ProviderCapabilities` class attribute. The
  exhaustive-capability marker is a field of the partial live row
  returned by the translate function (spec 050), NOT a
  ProviderCapabilities flag: a provider whose live capability
  representation is authoritative AND complete marks the row
  `exhaustive` and the ladder takes it as the whole story.

### `llmkit.security` / `llmkit.provider_errors` /
`llmkit.provider_models` / `llmkit.types_schema` -- the provider-contract split faces

- `security.py` -- one home for the credentialed-call transport
  law: the cleartext-http and scheme refusals applied where each
  provider's base_url resolution composes.
- `provider_errors.py` -- the HTTP-error concern of the provider
  contract: bounded body reads and the structured error
  extraction, as a mixin composing onto `LLMProvider`.
- `provider_models.py` -- the live-listing memoization and
  listing face of the provider contract: the cache trio and the
  listing helpers, as the same mixin shape.
- `types_schema.py` -- the format_schema face of the canonical
  types, one home beside the canonical response/tool vocabulary
  (`types.py` re-exports these names byte-stably).

### `llmkit.cli` + `llmkit.cli_helpers/` + `llmkit.cli_slash/` -- the CLI tier

- `cli.py` -- the entry point (`main()` and the dispatch table);
  `cli_client.py` the leaf module every handler shares (provider/model
  resolution, client builder, atexit cleanup stack, capability ritual);
  `cli_commands/` the subcommand handlers (`info`, `run`, `chat`);
  `cli_parser.py` the flag parser, `cli_state.py` the session state,
  `cli_bench.py` the bench command (handed the client builder, never
  imports `cli.py`; the byte-stable re-export seal over the
  `llmkit.bench` package split: planning, pricing, reports, runs).
- `cli_helpers/` -- per-slice CLI behavior modules (capability
  checks, `cli_call` error handling, `complete` payload/stream
  runners, `images`, `audio`, `model_parsing`, `output`, `repl`,
  `stream`).
- `cli_slash/` -- the chat-REPL slash-command dispatcher (facade
  `HANDLERS` table + per-domain handler submodules: `_help`,
  `_session`, `_config`, `_models`).

### `llmkit.providers.gemini` (package)

The Gemini provider class (spec 103) in `provider.py` with the provider-side
helpers (`_step_gemini_sse_event`, the single-text embed pair), and its pure
translation split into `convert.py` (request side: messages, tools, payload
builders), `parse.py` (response, usage, the SSE handler) and `models.py`
(`translate_gemini_entry`) -- the same per-package layout as the
anthropic/openai/ollama providers.

### Other homes

`model_info.py` + `model_catalog.py` + `model_info_parse.py` +
`model_read.py` (the bundled model-data accessors, their era loader,
and their reader -- the only modules permitted to read bundled rows),
`model_resolve.py` (`resolve()` and `ConsumerModelData`, the one
merge/composition site),
`request.py` (the frozen `CompletionRequest`, the one value object
the provider methods receive),
`output_cap.py` (the default output cap), `models.py` (the canonical `ModelInfo` metadata shape
providers translate into), `density.py` (token estimation, spec 108),
`stream_lifecycle.py` (the shared `StreamLifecycle` per-stream state:
clean-exit/truncation tracking, initial/final usage stash + merge,
the ReadTimeout mapping, `truncated_final_chunk`), `reasoning.py`
(normalized reasoning resolution, spec 110), `finish_reason.py`
(canonical finish-reason tables), `option_types.py` (option-type
validation), `schema_utils.py` (the shared schema walker),
`pricing.py`, `retry.py`, `provider_billing.py`, `messages.py`,
`types.py`, `constants.py`, `diagnostics.py` (logging), `errors.py`;
providers under `providers/` (packages for anthropic/openai/ollama/gemini/mock and onnx; `openai_responses` for the
Responses wire; `stub.py` for
the other test double).

## Shape notes

The absolute line counts drift with every landed feature and are
not load-bearing. What IS load-bearing is the stop-rule shape: the
remaining size of `provider.py` is the overridable seam set
(abstract public surface, `_do_*` templates,
`_http_error`/`_error_code_and_message` hooks); the remaining size
of `llmkit.client` is the spec-092 sync/async public twins (the
no-I/O core `ClientMixin` plus `SyncIOMixin` / `AsyncIOMixin` live
in `llmkit.client.base`) -- collapsing them is a public-API
decision.

## Invariants the tests pin

- Lazy async: sync-only usage never allocates an AsyncClient;
  close/aclose each close only their own client.
- Leak check: `provider_has_live_async_client` (`llmkit.client.base`)
  consumes the provider's `held_async_resources()` DECLARATION
  and makes the liveness judgment itself (a resource
  reporting `is_closed` False is a live httpx.AsyncClient shape).
  No private-shape sniffing: an object without the contract reads
  as nothing-to-leak (the conservative default).
- Exactly-once: `init_client` twice raises; `prov.close()` runs
  exactly once across close()/aclose() .
- Golden traces: 26 tests pin the four chat-wire providers'
  StreamChunk sequences; the parity pins target the shared
  step helpers (terminal-chunk logic lives ONCE per provider,
  both transports covered via pump/apump).