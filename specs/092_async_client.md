# 092 -- AsyncClient

The package provides an asynchronous `AsyncLLMClient` that mirrors `LLMClient`
for use in `async def` contexts. The async client is a **drop-in
async surface** — same methods, same options, same behavior — not a
new API.

## Architecture overview

One provider class per provider, with both sync and async method
sets on the same class. The raw wire ops (`transport.post` /
`transport.apost`) live on `llmkit.transport.ProviderTransport`
(providers reach it as
`self._transport`). Shared payload building, shared response parsing.
`ClientMixin` shared between `LLMClient` and `AsyncLLMClient` for
all shared state (usage, cache, config, lifecycle) -- the mixin
(client) owns the resolved-row cache and its single-flight state;
providers hold only transport-level memoization.

No separate `AsyncAnthropicProvider`, `AsyncOpenAIProvider`, or
`AsyncOllamaProvider` subclasses. No separate inheritance tree.
One provider class, two method sets, shared everything else.

## Provider class structure

Each provider class has both sync and async methods on the same
class. The sync methods are used by `LLMClient`; the async methods
are used by `AsyncLLMClient`.

```python
class AnthropicProvider(LLMProvider):
    def complete(self, model, messages, *, options=None, ...):
        # Sync path: bridges to the async orchestrator via the
        # transport's sync bridge (no AsyncClient allocated).
        return self._do_complete(model, messages, url=url, headers=...,
            build_payload=_build_payload, parse_response=_parse_response)

    async def acomplete(self, model, messages, *, options=None, ...):
        # Async path — same signature, awaits the same orchestrator
        # with the async transport.
        return await self._do_acomplete(model, messages, url=url,
            headers=..., build_payload=_build_payload,
            parse_response=_parse_response)

    def complete_stream(self, ...):
        # Sync streaming — sync SSE read (stream_pump-driven)
        ...

    async def acomplete_stream(self, ...):
        # Async streaming — async SSE read
        ...

    # (embed/aembed are NOT in this example: the ABC's default
    # raises LLMKitNotSupportedError on anthropic -- embeddings live
    # on ollama/openai only.)
```

The payload-building helpers (`_build_payload`, `_parse_response`,
`_messages_to_xxx`, `_format_schema_xxx`, `_tool_choice_to_xxx`,
etc.) are **shared between both methods**. They are pure Python —
no HTTP calls, no client references. The
engine passes the CLIENT-RESOLVED `ModelInfo` to the builder (spec
050); every request-time fact (output cap, reasoning, sampling,
structured-output gate) is read from that row, never from the
bundle. They live as module-level
functions in the provider module.

The async methods differ from sync only in the injected HTTP call:
`transport.sync_post_coro` via the sync bridge vs
`await transport.apost`. Everything else is identical (one async
orchestrator, llmkit.orchestration, is the source of truth).

### Provider transport

Transport ownership: the
httpx Client/AsyncClient pair and the raw wire ops live on
`llmkit.transport.ProviderTransport`, built by the ABC `__init__` as
`self._transport`. Providers never touch a raw client attribute;
Providers have no `_client` / `_async_client` attributes.

```python
# llmkit/transport.py
class ProviderTransport:
    def init_client(self, *, client=None) -> None:
        """Sync client, created exactly once (validate-then-allocate)."""

    def client(self) -> "httpx.Client": ...

    def async_client(self) -> "httpx.AsyncClient":
        """Lazy, double-checked under a lock; sync-only usage never
        allocates one."""

    def post(self, url, **kwargs) -> "httpx.Response":
        """Sync POST, wraps httpx.HTTPError in LLMKitProviderError."""

    async def apost(self, url, **kwargs) -> "httpx.Response":
        """Async POST, wraps httpx.HTTPError in LLMKitProviderError."""

    def get(self, url, **kwargs) -> "httpx.Response": ...

    def parse_json(self, resp) -> dict: ...

    def run_sync(self, coro) -> Any:
        """The sync bridge: the calling thread's cached asyncio.Runner
        (created once per thread, closed by close() -- and by the
        instance finalizer when a provider is abandoned); raises
        LLMKitConfigurationError if called from inside a running
        event loop."""

    async def sync_post_coro(self, url, **kwargs) -> "httpx.Response":
        """Coroutine wrapper around the sync post, injected into the
        async orchestrator by the sync bridge so no AsyncClient is
        allocated."""

    def close(self) -> None: ...   # sync client only
    async def aclose(self) -> None: ...  # async client only
```

The sync `complete()` template injects `transport.sync_post_coro`
via `transport.run_sync`; the async `acomplete()` template injects
`transport.apost` directly. The lazy-async doctrine is unchanged
(sync-only usage never allocates an `httpx.AsyncClient`).

### Provider config

Both sync and async providers share the same config parameters:

```python
class AnthropicProvider(LLMProvider):
    def __init__(self, *, api_key, base_url=None, timeout=300.0,
                 stream_timeout=900.0, stream_connect_timeout=5.0, **_unused):
        ...
        super().__init__(timeout=timeout, stream_timeout=stream_timeout,
                         stream_connect_timeout=stream_connect_timeout)
        # Validate-then-allocate: config first, then the
        # deferred transport init. Sync client eager, async lazy
        # (transport.async_client() on first async use).
        self._transport.init_client(
            client=httpx.Client(timeout=timeout, headers=self._headers())
        )
```

## Client mixin

All shared state and lifecycle lives in `ClientMixin` (`llmkit.client.base`), the no-I/O
core. The surface splits by I/O honesty: `SyncIOMixin(ClientMixin)` carries
the blocking spellings (`list_models`, `list_models_full`, `resolve_model_info`, `ping`)
and the threading-lock `record_usage`/`reset_usage`; `AsyncIOMixin(ClientMixin)` carries
the awaitable twins (`alist_models`, `alist_models_full`, `aping`, `aresolve_model_info`,
run in a worker thread) and the asyncio-lock coroutine `record_usage`/`reset_usage`, and
owns `_async_lock`. `LLMClient(SyncIOMixin)`, `AsyncLLMClient(AsyncIOMixin)`. The
blocking spellings are NOT on the async client (clean break, no type-ignores). The
shared bodies live on the core as private `_list_models`, `_list_models_full`,
`_resolve_model_info`, `_ping`. The core listing below is the shared state/lifecycle:

```python
class ClientMixin:
    """Shared state and lifecycle for LLMClient and AsyncLLMClient."""

    def __init__(
        self,
        config: ClientConfig | None = None,
        *,
        # Every kwarg defaults to the _UNSET sentinel:
        # passed overrides the config field; omitted keeps it.
        # DEFAULTS live on ClientConfig. There is no `validate`
        # kwarg -- ClientConfig.validate() runs unconditionally
        # (the fail-closed design won; no opt-out exists).
        default_provider: str | None = _UNSET,
        default_model: str | None = _UNSET,
        default_embed_model: str | None = _UNSET,
        default_speak_model: str | None = _UNSET,  # LLMKIT_SPEAK_MODEL env var
        provider_configs: dict | None = _UNSET,
        cost_tracking: bool | None = _UNSET,
        pricing: dict | None = _UNSET,
        default_retries: int | None = _UNSET,
        retry_budget: float | None = _UNSET,
        retry_backoff: float | None = _UNSET,
        # ... further constructor fields: default_transcribe_model,
        #     default_speak_model, max_stream_text (the aggregate
        #     streamed-text cap), enforce_transport_audit, model_data_files,
        #     max_audio_bytes, max_message_bytes, model_data_dir,
        #     confine_model_data
    ):
        cfg = merge(config, overrides)  # config never mutated
        self._default_provider = cfg.default_provider
        self._default_model = cfg.default_model
        self._default_embed_model = cfg.default_embed_model
        self._pricing = dict(cfg.pricing) if cfg.pricing is not None else None
        # The caller's pricing table is the EXPLICIT TOP
        # RUNG of resolve() (spec 050); compute_cost never reads it.
        self._providers: dict[str, LLMProvider] = {}
        self._closing = False
        self._lock = threading.Lock()
        # _async_lock lives on AsyncLLMClient only
        self.usage = TokenUsage()

    # The public methods do NOT call the provider directly: they
    # build frozen op dataclasses (_CompleteOp etc.) and delegate
    # to the client_engine._execute_* functions (retry loops,
    # resolution, usage recording, output-cap hand-off).

    def get_provider(self, key: str) -> LLMProvider:
        """Get or build a provider, cached on self._providers.

        Build outside the lock (double-check pattern); a discarded
        instance is closed if _closing becomes True during the build.
        """
        ...

    # list_models / list_models_full / ping / resolve_model_info / record_usage /
    # reset_usage: on SyncIOMixin (sync) or AsyncIOMixin (async twins), not the core.
    def invalidate_provider(self, key: str) -> None: ...
    def swap_provider(self, key: str, instance: LLMProvider) -> None: ...
    def close(self) -> None: ...
```

`ClientMixin` does not contain `complete()`, `complete_stream()`, or
`embed()` — those are provider-specific and live on each concrete
client class.

## LLMClient (sync)

```python
class LLMClient(SyncIOMixin):
    """Synchronous client. Wraps sync provider methods."""

    def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # spec 104
        stop: list[str] | None = None,       # spec 104
        retries: int | None = None,           # retry override
        retry_budget: float | None = None,    # retry override
        retry_backoff: float | None = None,   # retry override
        reasoning: str | dict | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None, # Ollama
    ) -> ChatResponse:
        # The method builds a frozen _CompleteOp and delegates to
        # client_engine._execute_complete (retry loop, resolution,
        # usage recording, output-cap hand-off).

    def complete_stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # spec 104
        stop: list[str] | None = None,       # spec 104
        retries: int | None = None,           # retry override
        retry_budget: float | None = None,    # retry override
        retry_backoff: float | None = None,   # retry override
        reasoning: str | dict | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None, # Ollama
    ) -> Iterator[StreamChunk]:
        # Frozen op + client_engine._execute_complete_stream
        # (first-chunk retry + the spec 096 session wrapper).

    def embed(self, texts: list[str], *, model: str | None = None,
              retries: int | None = None, retry_budget: float | None = None,
              retry_backoff: float | None = None,
              input_type: str | None = None) -> list[list[float]]:
        # Frozen _EmbedOp + client_engine._execute_embed

    def embed_images(self, images: list[bytes], *, model: str | None = None) -> list[list[float]]:
        # spec 106: local ONNX image embeddings

    def transcribe(self, audio: bytes | list[bytes], *, model: str | None = None,
                   language: str | None = None) -> TranscriptionResult | list[TranscriptionResult]:
        # spec 106 v2

    def speak(self, text: str, *, model: str | None = None,
              speed: float | None = None, volume: float | None = None,
              sentence_pause_s: float | None = None,
              comma_pause_s: float | None = None,
              voice: str | None = None) -> SynthesisResult:
        # provider-generic media door: gemini rides the network
        # (one typed call, the voice read from options/model),
        # onnx rides the local synthesis route (spec 106)

    def resolve_model_info(self, model_id: str, provider: str | None = None) -> ModelInfo | None:
        # The resolution ladder, resolve-once cached per instance.
        # The first call MAY fetch over the network
        # (the live rung); only a successful resolved row is cached -- a
        # row degraded by a transport failure is never cached and the
        # next call retries (spec 050).

    def generate_image(self, prompt: str, *, model: str | None = None) -> ChatResponse:
        # spec 117: the generate_image intent (provider-generic;
        # gemini rides the network; the mock scripts it)

    def agenerate_image(self, prompt: str, *, model: str | None = None) -> ChatResponse:
        # The async twin.

    def __enter__(self) -> "LLMClient": ...
    def __exit__(self, *exc) -> None: ...
```

## AsyncLLMClient (async)

```python
class AsyncLLMClient(AsyncIOMixin):
    """Asynchronous client. Wraps async provider methods."""

    async def acomplete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # spec 104
        stop: list[str] | None = None,       # spec 104
        retries: int | None = None,           # retry override
        retry_budget: float | None = None,    # retry override
        retry_backoff: float | None = None,   # retry override
        reasoning: str | dict | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None, # Ollama
    ) -> ChatResponse:
        # Frozen op + client_engine._execute_complete_async.

    def acomplete_stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # spec 104
        stop: list[str] | None = None,       # spec 104
        retries: int | None = None,           # retry override
        retry_budget: float | None = None,    # retry override
        retry_backoff: float | None = None,   # retry override
        reasoning: str | dict | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None, # Ollama
    ) -> AsyncIterator[StreamChunk]:
        # Plain (non-async) def returning an async generator;
        # client_engine._execute_complete_stream_async drives the
        # first-chunk retry + the spec 096 session wrapper.

    async def aembed(self, texts: list[str], *, model: str | None = None,
                     retries: int | None = None, retry_budget: float | None = None,
                     retry_backoff: float | None = None,
                     input_type: str | None = None) -> list[list[float]]:
        # Frozen _EmbedOp + the async embed executor.

    async def aembed_images(self, images: list[bytes], *, model: str | None = None) -> list[list[float]]:
        # spec 106: local ONNX image embeddings (no retry by design).

    async def aspeak(self, text: str, *, model: str | None = None,
                     speed: float | None = None,
                     volume: float | None = None,
                     sentence_pause_s: float | None = None,
                     comma_pause_s: float | None = None,
                     voice: str | None = None) -> "SynthesisResult":
        # Async speak twin (spec 276): deterministic local call,
        # worker-thread hop (the mixin law these twins share).

    async def atranscribe(
        self,
        audio: bytes | list[bytes],
        *,
        model: str | None = None,
        language: str | None = None,
    ) -> TranscriptionResult | list[TranscriptionResult]:
        # spec 106 v2: async transcribe twin; deterministic local
        # call, no retry loop.

    # Async twins of the network-capable methods the mixin shares with the sync client.
    # The inherited sync versions do blocking I/O on the calling thread, so inside a
    # coroutine use these; each runs the one sync implementation in a worker thread.
    # aresolve shares the client-owned resolved-row cache (spec 050) and
    # never caches a transport-degraded row. The async ENGINE does not call
    # aresolve: its request-time resolution runs the one sync resolver
    # (`client._row_for_request`) in a worker thread via asyncio.to_thread
    # (client_engine.py), so the event loop is never blocked. The same
    # worker-thread form serves these convenience twins.
    async def alist_models(self, provider: str | None = None) -> list[str]: ...
    async def alist_models_full(self, provider: str | None = None) -> list[ModelInfo]: ...
    async def aping(self, provider: str | None = None) -> PingResult: ...
    async def aresolve_model_info(self, model_id: str, provider: str | None = None) -> ModelInfo | None: ...

    async def __aenter__(self) -> "AsyncLLMClient": ...
    async def __aexit__(self, *exc) -> None: ...

    async def aclose(self) -> None:
        """Close all providers: sync + async clients.

        Closes the full provider lifecycle (sync httpx client via
        ``prov.close()`` and async httpx client via
        ``await prov.aclose()``) so ``async with AsyncLLMClient()``
        is the complete cleanup path. The sync ``prov.close()`` runs
        in a worker thread (``asyncio.to_thread``) so teardown does
        not stall the event loop. Displaced async providers (kept
        by ``swap_provider`` for the async close) are drained and
        cleared here. Lock order: ``_async_lock`` first, then
        ``_lock`` -- never reversed. The provider claim (dict
        snapshot + clear) is atomic under both locks; the sync close's
        blocking ``prov.close()`` runs outside the locks (the loop
        stays serving), while the async pass holds ``_async_lock``
        across its ``await prov.aclose()`` calls (an in-flight async
        teardown is the very race the lock serializes).

        ``close()`` (sync) refuses while any provider holds a live async client, so
        ``aclose()`` always owns the async teardown.
        """
```

The async ``__init__`` override lives on
``AsyncIOMixin``; it attaches ``_async_locks``, a
WeakKeyDictionary keyed by running event loop -- one asyncio.Lock
per loop (a single Lock shared by two concurrent loops fails the
second; the ``_async_lock`` property creates the calling loop's
lock on first use). ``AsyncLLMClient`` inherits it; the sync
client allocates no
cross-loop asyncio.Lock. ``close()`` is overridden: it raises
``LLMKitLifecycleError`` before changing any state while a
provider holds a live async client (a sync close cannot await
it); teardown from an event loop is ``await aclose()``.

``AsyncIOMixin.reset_usage()`` is a coroutine that acquires ``_async_lock``,
ensuring mutual exclusion with ``record_usage()`` (also ``_async_lock``). It is
not an override of a sync method: the sync versions live on ``SyncIOMixin``.

## Public surface

`AsyncLLMClient` is exported alongside `LLMClient`:

```python
from llmkit import (
    LLMClient,
    AsyncLLMClient,  # new
    # ... everything else unchanged ...
)
```

No new types. No new dataclasses. No new messages. The only new
export is `AsyncLLMClient`. The existing types (`Message`,
`ChatResponse`, `StreamChunk`, `Tool`, etc.) are shared between
sync and async — they are plain data classes, not tied to any
transport.

## Async streaming

`acomplete_stream()` returns an `AsyncIterator[StreamChunk]`.
The provider reads SSE events asynchronously:

```python
async def acomplete_stream(self, ...):
    # The provider builds its StreamLifecycle (spec 097's
    # skeleton owns it per stream) and delegates to the shared
    # stream_template (spec 097), which drives the provider's
    # step function through stream_pump.apump over the async
    # wire-event iterator:
    #   apump(lines, step, stop_after=lifecycle.clean_exit)
    # The lifecycle (llmkit.stream_lifecycle.StreamLifecycle)
    # carries stop_reason / final_usage / the truncated marker
    # contract / clean_exit tracking across the pump; the
    # StreamChunk semantics are unchanged (spec 096).
    ...
```

The `aiter_lines()` method is `httpx.AsyncResponse`'s async
alternative to `iter_lines()`.

Mid-stream errors follow the same contract as sync:
connection drops raise from the iterator, typed errors (`LLMKitAuthError`,
`LLMKitRateLimitError`, etc.) are detected from SSE error events and
raise immediately.

## Usage tracking

`TokenUsage` is a frozen dataclass. All accumulation goes through
the pure `accumulated()`
method, which returns a new instance. `record_usage()` atomically
replaces `client.usage` under the lock. An EMPTY usage mapping with a
caller-supplied cost still records the cost (the accumulator's
falsy-usage-with-cost law counts the tokens as zero and lands the
cost); only a `None` usage means silence.

- `LLMClient` uses `threading.Lock` (already exists)
- `AsyncLLMClient` uses `asyncio.Lock` for `record_usage()` (the
  `_async_lock` lives on `AsyncLLMClient` only; the sync client
  does not allocate it)

Both clients share the same `self.usage` via `ClientMixin`.

## Thread safety

The thread-safety contract (spec 020) applies to both
clients:

- `LLMClient`: concurrent sync calls are safe. `threading.Lock`
  guards provider cache writes and the `record_usage()` replace.
- `AsyncLLMClient`: concurrent async calls are safe. `threading.Lock`
  (inherited from `ClientMixin`) guards provider cache lookups
  (`get_provider` — fast, sync, no I/O). `asyncio.Lock` guards
  `aclose()` and `record_usage()` (async-safe operations).

The contract is the same — the locking primitive differs.

### Lock discipline

`ClientMixin` holds `threading.Lock` (`_lock`) guarding the provider
cache; `SyncIOMixin.record_usage()` uses it too. `AsyncIOMixin.__init__` attaches
its own `asyncio.Lock` (`_async_lock`) guarding async `record_usage()`
and `aclose()` (moved off the mixin — the sync client
never touches an asyncio.Lock). `get_provider()` has a lock-free fast path (cache hit);
the lock is held only on the miss/build path, and the build happens
outside the lock (double-check pattern). The cache hit itself serves
under the client lock (close()'s claim takes the same lock, so a hit
can never hand out an instance whose teardown is already running);
`close()` and `aclose()` both use snapshot → release → iterate
discipline (no lock held during provider cleanup). close() claims the
displaced registry in the same snapshot: a displaced entry whose
async side already went quiet releases its sync side in that pass,
while a live-async displaced entry still trips the close-time refusal
(aclose() owns those). aclose() ends with a straggler sweep: a
request in flight during the drain can lazily birth its provider's
async client after the async-close pass; the sweep re-acloses any
provider still declaring a live async client (idempotent aclose), so
a born-while-draining client never leaks.

A degraded resolution caches nothing by design (the resolve-once
law, spec 050): every call retries the live fetch.

**Why the lock split is correct, not a smell.** The
sync `threading.Lock` and the async `asyncio.Lock` are not a redundant
duplication to be unified — each client class uses exactly one lock, and
the MRO makes the other unreachable:

- `LLMClient` (sync) uses only `threading.Lock`. Concurrent *sync* calls
  are safe; it never allocates an `asyncio.Lock`.
- `AsyncLLMClient` (async) uses only `asyncio.Lock` for `record_usage()`/
  `reset_usage()`/`aclose()`. It does **not** inherit a sync `complete()`/
  `embed()`/`complete_stream()` — its public surface is `acomplete` /
  `aembed` / `acomplete_stream` + async `record_usage`/`reset_usage`.
  So a *sync* call that would take the `threading.Lock` **cannot happen**
  on an `AsyncLLMClient` (there is no sync method to trigger it); the
  only reachable `record_usage` is the asyncio.Lock one (verified via the
  MRO). The two locks never guard the same object from the same context,
  so there is no cross-lock race. (The MRO closes any apparent race.)

Unifying them into one lock would *regress* the async client: a
`threading.Lock` acquired under event-loop contention blocks the loop, which
is exactly what the `asyncio.Lock` exists to avoid. The split is the
correct per-context design, not a defect.

**The client's sync/async class split is intentional.** `LLMClient` and
`AsyncLLMClient` are distinct classes (both extend `ClientMixin`), not one
class with doubled methods. The provider unification (spec 102) made
the *provider* non-streaming path a single async source of truth + sync
bridge; the *client* keeps its two-class design because each class serves
a different concurrency context with the right lock and the right public
surface. Streaming pairs remain per-provider (see spec 102 for why).

**The single-mode rule.** The usage-accounting lock split exists BY
DESIGN: usage updates on the async client are guarded by the
`asyncio.Lock` (`_async_lock`), on the sync client by the
`threading.Lock` (`_lock`) -- one client instance, ONE mode. Mixing
sync and async calls on the same instance breaks mutual exclusion
for concurrent usage updates (the docstring states it plainly: use
one client instance from one mode).

**Shared-mixin state the constructor owns** (beyond the sketch
above): `_displaced_async` (swap-displaced providers with live
async clients, drained by `aclose()`; bounded by
`_DISPLACED_ASYNC_MAX` -- overflow evicts the oldest entry),
`_meta_warned` (the metadata-outage WARNING throttle: one warning
per (provider, model) pair until a fetch succeeds again),
`_resolve_inflight` +
`_resolved_model_info` (the client-owned resolve-once single-flight
cache for `resolve_model_info`, spec 050; a transport-degraded row
is never cached), `_consumer_data` (the per-instance
consumer model-data tables, spec 050), and `_max_audio_bytes` /
`_max_message_bytes` (the size caps, spec 070).

## Provider registry

The provider registry (`llmkit/providers/__init__.py`) is unchanged
for sync. The same `LLMProvider` subclasses are used — each carries
the full sync and async method sets, including all four
complete/stream variants and their hoisted pre-flight gates
(spec 105).

Provider access goes through the same shared `ClientMixin.get_provider(key)`
(there is no
AsyncLLMClient-specific accessor). It calls the same
`build_provider(type, **config)` function, which returns the same
class. The provider's `__init__` allocates the sync client eagerly
(via `transport.init_client`, validate-then-allocate) and the async
client lazily (`transport.async_client()` on first use), so the same
instance works for both clients.

## Error handling

Error handling is identical between sync and async:

- `_http_error()` is shared (same method on the provider class)
- `LLMKitQuotaError`, `LLMKitRateLimitError`, `LLMKitAuthError`, `LLMKitProviderError`
  are all shared types
- Billing detection (spec 090) works identically in both paths
- Mid-stream typed error events (Anthropic) are handled identically

The only difference is how errors reach the call: sync errors raise
from `provider.complete()`, async errors raise from
`await provider.acomplete()`.

## Async retry

Async retry is handled at the `AsyncLLMClient` level, mirroring
the sync retry design (spec 091). The retry wrapper wraps
`acomplete()` the same way `LLMClient.complete()` wraps the
sync path. The same retryable/non-retryable error classification
applies. The same backoff strategy, same logging behavior.

## Testing

Test infrastructure:

- Existing sync tests continue to work unchanged
- Async tests use `pytest-asyncio`
- Async test fixtures use `@pytest.mark.asyncio`
- Mocking strategy is identical — `MagicMock` wraps `httpx`
  methods; async tests mock `AsyncClient` methods

The async test suite is a 1:1 mirror of the sync suite, testing
the same behavior via async methods.

## What is NOT included

- **No new features.** Async is a transport surface only.
- **No async tool calling** beyond what sync already supports.
  (Sync already supports tool calling via `complete()`.)
- **No async CLI.** The CLI is sync-only.
- **No async token counting.** `exact_tokens` stays sync (the
  provider's count probe rides the sync transport). Embedding
  IS on the async surface (`aembed()`/`aembed_images()`, same
  endpoints, only the HTTP transport changes).

## Design rationale

### Why one provider class, not two?

Two provider classes (sync subclass + async subclass) would require
maintaining two parallel implementations. Any fix to the sync
path (e.g. billing detection, error handling, payload building)
would need to be duplicated. One class with two method sets
eliminates this risk — there is only one implementation, and both
clients share it.

### Why ClientMixin, not inheritance?

`ClientMixin` avoids diamond inheritance. `LLMClient` and
`AsyncLLMClient` share constructor, cache, usage, and lifecycle.
The mixin encapsulates these. Each concrete client adds only the
transport-specific method (`complete()` vs `acomplete()`).

### Why `acomplete` instead of overloading `complete`?

Python has no method overloading. A single `complete()` method
can't be both sync and async. Two method names (`complete` and
`acomplete`) make the distinction explicit at the call site:

```python
# Sync — always works
resp = client.complete(messages, model=".")

# Async — explicit about async
resp = await async_client.acomplete(messages, model=".")
```

This avoids the confusion of a sync method that sometimes returns
coroutines.
