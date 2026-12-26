# 060 -- Provider Registry & Seam

The provider seam is THE contract for adding a provider: what a
provider must implement, how it registers, how the client resolves
and caches instances, and where its model knowledge lives. This
spec documents the seam as it exists; [040](040_providers.md) holds
the per-provider details.

## The seam, end to end

```
LLMClient.complete("ollama/llava", ...)
    └── ClientMixin.get_provider(instance_key)      # single public accessor
          ├── cache hit  -> cached instance (lock-free read)
          └── miss -> build_provider(provider_type, **cfg)
                └── PROVIDER_REGISTRY[type]          # lazy-populated
                      └── <Name>Provider(LLMProvider)  # llmkit/providers/<name>/
```

## Adding a provider (the checklist)

1. **Package:** `src/llmkit/providers/<name>/` with
   `provider.py` holding `<Name>Provider(LLMProvider)`. Large
   providers split further (anthropic/openai/ollama carry
   `convert.py` for payload/response helpers + `sse.py`/
   `payload.py` for stream parsing; the package `__init__.py`
   re-exports ONLY the Provider class -- helpers are imported
   from their concrete modules, never from the package).
   Every provider with a live API is a package (gemini included:
   provider.py + convert.py + parse.py + models.py). The ABC lives in
   `llmkit.provider` (singular) — `providers/` contains only
   concrete classes.
2. **Register:** one line in `_REGISTRY_IMPORTS` in
   `llmkit/providers/__init__.py`:
   `"name": ("llmkit.providers.name", "NameProvider")`.
   Nothing else -- the registry is lazy: imports resolve
   on first `build_provider`/registry access, so `import llmkit`
   stays cheap and a broken optional provider cannot break the
   package import.
3. **Constructor contract (specs 094 + 095):** accept
   `api_key`/`base_url`-style config + `timeout=300.0`,
   `stream_timeout=900.0`, `stream_connect_timeout=5.0` forwarded
   to `super().__init__()`; raise `TypeError` on ANY unknown kwarg
   (fail-closed -- no silent `**kwargs` swallowing).
4. **Streaming requests carry the per-request read timeout**
   (spec 095):
   `httpx.Timeout(None, connect=self.stream_connect_timeout,
   read=self.stream_timeout)` (total `None` + explicit connect
   kwarg). Map `httpx.ReadTimeout` to `LLMKitStreamTimeoutError` via
   `StreamLifecycle.read_timeout_error()` -- for every provider,
   at the outer level of the shared `stream_template` (all six
   providers route their streaming through it; no provider maps
   inline anymore). Never let httpx exceptions leak.
5. **Data:** `src/llmkit/data/<name>_models.json` (optional but
   expected), schema 4 (spec 050): exact `models` rows carrying
   `context_window`/`pricing`/`capabilities` and the other row fields
   (behavioral flags such as reasoning and sampling are ordinary row
   fields), one ordered longest-prefix `families` list, the `defaults`
   block (capabilities only), plus an `error_taxonomy` block (spec 050) carrying the provider's billing structured-code allowlist and
   phrase list for 429 classification (spec 090). The bundled JSON
   file is the canonical home for all llmkit-bundled provider
   metadata. Model and provider knowledge is DATA -- hardcoded
   model-name lists or billing identifiers in provider code are a
   review finding. A provider never reads this data: it translates
   native payloads into partial live rows, and the client's one
   ladder (`resolve()`, spec 050) composes them with the bundled and
   consumer rows. A new provider only needs to name its data file. A
   new provider shipping no `error_taxonomy` gets fail-toward-retryable
   429 handling with zero configuration.
6. **Model metadata:** implement `list_models_full()` returning
   PARTIAL live rows (spec 050 -- `ModelInfo` shape, but the CLIENT
   composes them through `resolve()`; the provider never composes)
   and a `translate_<name>_entry()`
   when the provider has a live /models API (in `llmkit.models`
   for ollama/anthropic/openai; in `providers/gemini/models.py`
   for gemini).
7. **Tests:** provider test module + the named-instance /
   template-method suites in `test_sync_async_parity.py` apply
   automatically once registered.

## The registry contract

- `PROVIDER_REGISTRY` (public, read-only by convention):
  `dict[str, type[LLMProvider]]`, populated lazily on first
  access; `LLMKIT_EAGER_PROVIDERS=1` forces eager population at
  import (early broken-install detection).
- **Missing module** -> a `StubProvider` subclass bound to
  (key, reason); the router resolves the prefix and fails with a
  useful `NotImplementedError` at call time (the stub class is
  pre-bound with the reason at registry-population time so
  `list_providers()` can report it). **Broken install**
  (module exists, import fails) -> WARNING + stub; one broken
  optional dependency never takes down the remaining providers.
- `build_provider(key, **config)`: real providers constructed with
  `**config`; stubs take nothing (stub detection runs through the
  frozen `ProviderCapabilities` declaration: `capabilities_of(cls).stub`
  -- imported from `llmkit.capabilities`). Unknown key ->
  `LLMKitConfigurationError` listing the known set (never a silent
  default).
- `list_providers() -> list[dict]`: the registry-snapshot API. Returns a
  sorted list of `{"key": str, "is_stub": bool, "reason": str | None}`
  entries, triggering the lazy registry population on first use. It is
  what the CLI's `providers` command (and the REPL `/providers`)
  consume instead of reaching into `PROVIDER_REGISTRY` internals. The stub
  `reason` comes from the `_BoundStub._reason` class attribute the
  registry binds at population time, so the reason survives to the
  snapshot without any instance construction.
- **Lazy population is race-guarded**: the registry's populated fast
  path is lock-free, and first access takes `_registry_lock` and
  re-checks (double-checked locking) so two threads racing the first
  access cannot both run the import loop (double-imports, or two stub
  classes for the same broken provider). The half-populated registry is
  never published: the loop builds privately and updates
  `PROVIDER_REGISTRY` once, atomically.

## Named instances

`ClientConfig.provider_configs` keys are **instance names**, not
provider types. A `"type"` field is REQUIRED in every
`provider_configs` entry (a config present without one fails
loud with `LLMKitConfigurationError` -- the silent key-as-type
fallback was removed). Only a key with NO config entry at all
resolves as a provider type:

```python
ClientConfig(
    default_provider="ollama-primary",
    default_model="ollama-primary/llava",
    provider_configs={
        "ollama-primary": {"type": "ollama", "base_url": "http://a:11434"},
        "ollama-secondary": {"type": "ollama", "base_url": "http://b:11434"},
    },
)
```

Two providers of the same type with different `base_url`s is the
canonical use case. Model IDs become `instance/model`. Instances
are cached per instance-name; `build_provider` itself still takes
a TYPE name.

## The client-side accessor contract

`ClientMixin.get_provider(key)` is the single public accessor:

- **Lock-free fast path** for cache hits (GIL-safe reference
  snapshot). A cache hit during `close()` is a pre-existing
  provider -- handed out, harmless, closed by the client.
- **Slow path:** snapshot config under the lock, resolve `type`,
  build OUTSIDE the lock (construction is slow -- httpx client,
  key lookup, lazy registry), re-acquire, double-check, insert.
  Concurrent duplicate builds are benign; the loser is closed
  outside the lock (closing under the client lock could
  deadlock; close failures are logged at WARNING). A `close()`
  during the build is re-checked post-build -- a closing client
  discards the build with `LLMKitLifecycleError`.
- `_closing` blocks only NEW provider creation. Building a
  provider into a closing client raises `LLMKitLifecycleError`
  (the post-build re-check), and `swap_provider` raises it when
  `_closing` is already set.
- **The async displacement path:** on `AsyncLLMClient`, a provider
  displaced by `swap_provider` that still holds a live async
  httpx client is NOT sync-closed (a sync close cannot await it);
  it is appended to `_displaced_async` and `await aclose()` drains
  the list (sync `prov.close()` in a worker thread +
  `await prov.aclose()`), clearing it. The sync `close()` refusal
  while a live async client exists is what guarantees `aclose()`
  always owns the async teardown.

## Error taxonomy at the seam

Providers raise the typed hierarchy from `llmkit.errors` -- never
httpx/stdlib exceptions: `LLMKitAuthError` (401/403),
`LLMKitRateLimitError` (transient 429, incl. every 429 without a
confident billing signal), `LLMKitQuotaError` (billing exhaustion --
402, or a 429/403 matching the provider's JSON `error_taxonomy`
billing codes/phrases; spec 090),
`LLMKitNotSupportedError` (capability missing, e.g. Anthropic embed),
`LLMKitProviderError` (everything else). Within constructor-time
failures the types split by kind: registry/provider_key/
base-url-class problems raise `LLMKitConfigurationError`;
a missing API key raises `LLMKitConfigurationError`; an unknown kwarg raises
`TypeError` (spec 094). The billing
classification algorithm is shared (base class); the per-provider
signal data rides the model-data access layer (`billing_codes()` /
`billing_phrases()`, spec 050 -- the single-door contract pins that no
other module reads bundled rows). Capability refusals read the
CLIENT-RESOLVED row's fields.
