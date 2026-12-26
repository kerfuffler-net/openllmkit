# 100 -- ClientConfig Dataclass

`LLMClient` and `AsyncLLMClient` take a `ClientConfig` dataclass as a
single argument. Individual kwargs remain accepted for backward
compatibility and stay fully supported; `config=` is the recommended
form.

## Motivation

The current constructor:

```python
LLMClient(
    default_provider="ollama",
    default_model="ollama/llava",
    default_embed_model="ollama/nomic-embed-text",
    provider_configs={"anthropic": {"api_key": "..."}},
    cost_tracking=True,
    pricing={...},
    default_retries=3,
    retry_budget=30.0,
    retry_backoff=0.5,
)
```

10 keyword args, easy to get wrong, hard to read at call sites. The
`AsyncLLMClient` constructor has the same 10 kwargs and just forwards
them to `super().__init__()`.

## Design

### ClientConfig dataclass

```python
from dataclasses import dataclass, field

@dataclass
class ClientConfig:
    """Configuration for LLMClient and AsyncLLMClient.

    Pass to ``LLMClient(config=ClientConfig(...))`` or set individual
    fields. The library never silently defaults to mock (fail-closed).
    A client with no default provider/model is legal (per-call routing with
    ``model="provider/model"``); a call that names no model and finds no default
    raises ``LLMKitConfigurationError`` at call time. ``validate()`` checks
    the config's own values: the retry parameters (negative values
    rejected; ``None`` tolerated -- it means "use the default") and the
    size caps (``max_audio_bytes`` a positive int; ``max_message_bytes``
    a positive int or ``None``). There is no validation opt-out.
    """
    default_provider: str | None = None
    default_model: str | None = None
    default_embed_model: str | None = None
    default_transcribe_model: str | None = None
    default_speak_model: str | None = None
    provider_configs: dict[str, dict] = field(default_factory=dict)
    cost_tracking: bool = True
    pricing: dict | None = None
    default_retries: int = 3
    retry_budget: float = 30.0
    retry_backoff: float = 0.5
    # Consumer-provided model-data JSON files -- schema 4 (the
    # same schema as the bundled files; a schema-2 file fails
    # LOUD), strict-validated, gap-fill only. A list of paths lands
    # under the DEFAULT provider's key (default_provider must be
    # set) or a {provider: [paths]} mapping lands each list under
    # its own named provider's key. None = no consumer data.
    model_data_files: dict[str, list[str]] | list[str] | None = None
    # Per-item audio size cap for transcribe;
    # oversize audio is refused at the boundary
    # (LLMKitRequestTooLargeError, a content error.)
    max_audio_bytes: int = 52428800
    # Per-message byte cap. None = derived from the
    # model context window (4 bytes per token); an int overrides.
    max_message_bytes: int | None = None
    # Per-call aggregate streamed-text cap (chars).
    # None = unbounded; overflow refuses typed
    # (LLMKitStreamTextOverflowError carries the prefix).
    max_stream_text: int | None = 2000000
    # The client seam re-runs the transport guard over every BUILT
    # provider (both build doors). False opts out.
    enforce_transport_audit: bool = True
    # When set, every model_data_files path must
    # resolve (symlinks and ".." followed) inside this directory.
    model_data_dir: str | None = None
    # Containment by default: an absolute model_data_files path
    # refuses without model_data_dir. False opts out (reads as given).
    confine_model_data: bool = True

    # pricing must be a dict.
    @classmethod
    def from_env(cls) -> "ClientConfig":
        """Build a ClientConfig with defaults resolved from the
        ``LLMKIT_*`` env vars. Recommended entry point for
        env-driven defaults; the dataclass ``__init__`` is
        pure-explicit and never reads ``os.environ``.
        """
        ...

### Constructor signature

```python
_UNSET: Any = object()  # sentinel: 'kwarg omitted' (distinct from None)

class LLMClient(ClientMixin):
    def __init__(
        self,
        config: ClientConfig | None = None,
        *,
        # Individual kwargs for backward compat. Deprecated; may be
        # removed in v1.0. All kwargs default to _UNSET: a PASSED
        # kwarg (even None) overrides the config field; an OMITTED
        # kwarg keeps it.
        default_provider: str | None = _UNSET,
        default_model: str | None = _UNSET,
        default_embed_model: str | None = _UNSET,
        default_transcribe_model: str | None = _UNSET,
        default_speak_model: str | None = _UNSET,
        provider_configs: dict | None = _UNSET,
        cost_tracking: bool | None = _UNSET,
        pricing: dict | None = _UNSET,
        default_retries: int | None = _UNSET,
        retry_budget: float | None = _UNSET,
        retry_backoff: float | None = _UNSET,
        model_data_files: dict | list | None = _UNSET,
        max_audio_bytes: int | None = _UNSET,
        max_message_bytes: int | None = _UNSET,
        max_stream_text: int | None = _UNSET,
        model_data_dir: str | None = _UNSET,
        confine_model_data: bool | None = _UNSET,
        enforce_transport_audit: bool | None = _UNSET,
    ) -> None:
        # Merge: start from config (if provided), override with the
        # PASSED kwargs, then validate. The caller's config object is
        # never mutated (a shallow copy is made via dataclasses.replace).
        cfg = config if config is not None else ClientConfig()
        # ... merge logic ...
```

The merge logic: if `config` is provided, start from its fields. Then
for each individual kwarg, a PASSED value (even `None`) overrides the
config field; an omitted kwarg (`_UNSET`) keeps the config value.
`pricing=None` therefore CLEARS the field (an explicit "no pricing"),
not "keep the config's". This preserves the "individual kwargs win"
behavior that existing callers expect.

### AsyncLLMClient

Same pattern — accepts `config: ClientConfig | None` plus individual
kwargs: a thin `__init__` of its own delegates the full kwarg
surface to `ClientMixin.__init__` and attaches `_async_lock` on the
async client only — the sync client never allocates an
`asyncio.Lock`.

### Deprecation timeline

- Individual kwargs are fully supported and warning-free;
  `config=` is the recommended form.

### Env var fallbacks

The `ClientConfig.__init__` is pure-explicit and never reads env
vars. Two patterns for env-driven defaults:

1. **Recommended:** use ``ClientConfig.from_env()`` to
   construct the config explicitly:

   ```python
   cfg = ClientConfig.from_env()
   client = LLMClient(cfg)
   ```

   ``from_env()`` reads ``LLMKIT_PROVIDER`` / ``LLMKIT_MODEL`` /
   ``LLMKIT_EMBED_MODEL`` / ``LLMKIT_TRANSCRIBE_MODEL`` /
   ``LLMKIT_SPEAK_MODEL`` from the
   environment and returns a
   ``ClientConfig`` with the env values applied as defaults.
   Missing env vars are silently ``None`` (same as not passing the
   kwarg).

2. **Legacy:** ``ClientMixin.__init__`` has a
   post-validation fallback that resolves any remaining ``None``
   in ``cfg.default_*`` from the env vars after ``validate()``
   accepts them. This preserves the no-args ``LLMClient()`` +
   env-vars path (backward-compat safety
   net). An explicit config value is never overridden by the
   fallback.

The recommended path is #1: ``from_env()``. The fallback in #2
exists for legacy callers.

The fallback fills any default still missing (``None`` or empty --
the code's ``if not cfg.default_*`` reads falsy, not just ``None``)
after ``validate()`` accepts the config;
an explicit config value is never overridden. There is no validation opt-out: a client
with no defaults is legal, and the call-time check in ``_resolve`` is the fail-closed path.

Both env-read sites share ONE read point: the module-level helper
``_env_defaults()`` in ``client_config.py`` reads the five
``LLMKIT_*`` vars (provider, model, embed model, transcribe model,
speak model) --
each ``None`` when unset or empty), so ``from_env()`` and the
``ClientMixin`` post-validation fallback agree within a single
construction cycle.

## Public API

```python
from llmkit import ClientConfig, LLMClient, AsyncLLMClient
```

`ClientConfig` is exported from the top-level package.

## Test plan

The fail-closed defaults are pinned (`no implicit mock default; the
retry fields pinned through `retry_backoff`), the config/kwargs
merge behavior (kwargs override config, omitted keeps config), the
env-driven-construction faces, and the explicit-None-clears rows;
the async mirror faces live beside the sync ones. The dataclass
sketch above matches the shipped dataclass.
