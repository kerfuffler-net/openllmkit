"""The client core: ``ClientMixin`` composes the ``client/*`` seam
mixins (cache, lifecycle, listing, metadata, usage), owns the
constructor and the ``_resolve``/``_resolve_retry`` internals, and
keeps the model-string splitter plus the sync/async IO mixins; the
module import face is unchanged (``llmkit.client`` builds the two
clients on top of it).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import threading
import weakref
from typing import TYPE_CHECKING, Any

from llmkit.client_config import ClientConfig, _env_defaults
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.types import PingResult, TokenUsage
from llmkit.client.cache import CacheMixin
from llmkit.client.lifecycle import (
    LifecycleMixin,
    provider_has_live_async_client as provider_has_live_async_client,
    _DISPLACED_ASYNC_MAX as _DISPLACED_ASYNC_MAX,
)
from llmkit.client.listing import ListingMixin
from llmkit.client.metadata import MetadataMixin
from llmkit.client.usage import (
    UsageMixin,
    _validate_usage_shape as _validate_usage_shape,
)
from llmkit.constants import (
    AUDIO_GENERATION_CAPABILITY,
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    IMAGE_GENERATION_CAPABILITY,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
    LLMKIT_EMBED_MODEL,
    LLMKIT_MODEL,
    LLMKIT_SPEAK_MODEL,
    LLMKIT_TRANSCRIBE_MODEL,
)

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ConsumerModelData
    from llmkit.provider import LLMProvider


def split_model(model: str) -> tuple[str, str]:
    """Parse ``"provider/model-name"`` into ``(provider_key, model_name)``.

    Raises :class:`llmkit.errors.LLMKitRequestError` with a clear
    message if the format is wrong: a bad model string is per-call
    input, not configuration.
    No silent fallback -- a malformed model string is refused at
    the boundary rather than routed to a guessed provider.

    Note: ``partition('/')`` splits on the FIRST slash only, so
    ``"ollama/some-org/some-model"`` parses to
    ``("ollama", "some-org/some-model")``. The model name may
    contain slashes (e.g. organization-prefixed model IDs).
    """

    if not isinstance(model, str):
        raise LLMKitRequestError(
            f"model must be a string 'provider/model'; "
            f"got {type(model).__name__}"
        )
    if "/" not in model:
        raise LLMKitRequestError(
            f"Model {model!r} has no provider prefix; "
            f"expected 'provider/model' (e.g. 'ollama/llava', "
            f"'anthropic/claude-opus-4-20250514')"
        )
    provider_key, _, model_name = model.partition("/")
    if not provider_key or not model_name:
        raise LLMKitRequestError(
            f"Model {model!r} is malformed; expected 'provider/model' with both parts non-empty"
        )
    return provider_key, model_name


# Typed Any on purpose -- the sentinel's contract is
# 'a value outside the parameter's type' (omitted vs explicit None);
# overloads would add noise without changing behavior. The identity IS
# the API: the default-binding comparisons (``is _UNSET`` vs
# ``is not _UNSET``) tell an omitted argument from an explicit None,
# so the one module-level object is the only home (a caller's own
# sentinel would silently break the override contract).
_UNSET: Any = object()


# The capability -> env-var hint table, once, at module level. _resolve refuses a
# capability that is not a key here with a typed error (never a bare KeyError, never a silent
# completion call).
_CAPABILITY_ENV_HINT: dict[str, str] = {
    COMPLETE_CAPABILITY: LLMKIT_MODEL,
    EMBED_CAPABILITY: LLMKIT_EMBED_MODEL,
    TRANSCRIBE_CAPABILITY: LLMKIT_TRANSCRIBE_MODEL,
    SPEAK_CAPABILITY: LLMKIT_SPEAK_MODEL,
    IMAGE_GENERATION_CAPABILITY: LLMKIT_MODEL,
    AUDIO_GENERATION_CAPABILITY: LLMKIT_MODEL,
}

# The capability -> default-config-field map, keyed beside the
# capability table above (ONE dispatch home: adding a defaulted
# capability edits both tables together -- a capability missing here
# rides the general default field, never a silently missed chain
# branch).
_CAPABILITY_DEFAULT_FIELD: dict[str, str] = {
    EMBED_CAPABILITY: "_default_embed_model",
    TRANSCRIBE_CAPABILITY: "_default_transcribe_model",
    SPEAK_CAPABILITY: "_default_speak_model",
}


def _load_consumer_data(cfg: ClientConfig, default_provider: str | None) -> "dict[str, ConsumerModelData]":
    """Normalize the config's consumer model-data files ONCE, at construction.

    Per-INSTANCE by design (two clients, two datasets); a malformed file or a path outside
    ``model_data_dir`` raises here (fail loud, never a silently-half-loaded table).
    """
    result: "dict[str, ConsumerModelData]" = {}
    raw_files = getattr(cfg, "model_data_files", None)
    if raw_files:
        from llmkit.model_resolve import ConsumerModelData
        if isinstance(raw_files, dict):
            items: list[tuple[str, Any]] = list(raw_files.items())
        elif isinstance(raw_files, (list, tuple)):
            if default_provider is None:
                raise LLMKitConfigurationError(
                    "model_data_files as a list requires a "
                    "default_provider; pass the "
                    "{provider: [paths]} mapping form instead"
                )
            items = [(default_provider, list(raw_files))]
        else:
            raise LLMKitConfigurationError(
                f"model_data_files must be a list of paths or a "
                f"{{provider: [paths]}} mapping, got "
                f"{type(raw_files).__name__}"
            )
        for prov_key, paths in items:
            if not isinstance(paths, (list, tuple)) or not paths:
                raise LLMKitConfigurationError(
                    f"model_data_files[{prov_key!r}] must be a "
                    f"non-empty list of JSON paths"
                )
            from pathlib import Path as _P
            for _p in paths:
                # A path that is not str/Path would raise a raw
                # TypeError deep inside the resolver (Path(int));
                # configuration-shape failures refuse typed.
                if not isinstance(_p, (str, _P)):
                    raise LLMKitConfigurationError(
                        f"model_data_files[{prov_key!r}]: paths must be "
                        f"str or Path, got {type(_p).__name__} ({_p!r})"
                    )
            _mdd = getattr(cfg, "model_data_dir", None)
            if _mdd is not None and not isinstance(_mdd, (str, _P)):
                raise LLMKitConfigurationError(
                    f"model_data_dir must be str or Path, got "
                    f"{type(_mdd).__name__}"
                )
            if _mdd is None and getattr(cfg, "confine_model_data", True):
                # Containment by default: a config-supplied absolute
                # path reads an arbitrary file; it refuses typed unless
                # the caller opts out. Relative paths ride as given (the
                # caller's CWD-relative configuration); a declared
                # model_data_dir confines every path regardless.
                _absolute = [_p for _p in paths if _P(_p).is_absolute()]
                if _absolute:
                    raise LLMKitConfigurationError(
                        f"model_data_files[{prov_key!r}]: "
                        f"{str(_absolute[0])!r} is absolute; an absolute "
                        f"consumer path without model_data_dir reads an "
                        f"arbitrary file -- set model_data_dir to confine "
                        f"it, or pass confine_model_data=False to opt out"
                    )
            if _mdd is not None:
                try:
                    _root = _P(_mdd).resolve()
                    # A relative consumer path joins to the root
                    # BEFORE resolving; the resolved absolute paths
                    # are what ConsumerModelData receives, so the
                    # files open identically from any CWD.
                    _resolved = [
                        (_root / _p if not _P(_p).is_absolute() else _P(_p)).resolve()
                        for _p in paths
                    ]
                    _outside = [
                        _p for _p in _resolved
                        if not _p.is_relative_to(_root)
                    ]
                    paths = [str(_p) for _p in _resolved]
                except OSError as e:
                    raise LLMKitConfigurationError(
                        f"model_data_files[{prov_key!r}]: cannot resolve "
                        f"paths against model_data_dir={str(_mdd)!r}: {e}"
                    ) from e
                if _outside:
                    raise LLMKitConfigurationError(
                        f"model_data_files[{prov_key!r}]: {str(_outside[0])!r} "
                        f"resolves outside model_data_dir={str(_mdd)!r}"
                    )
            try:
                result[prov_key] = ConsumerModelData(
                    prov_key, *paths)
            except (OSError, ValueError) as e:
                raise LLMKitConfigurationError(
                    f"consumer model-data file for "
                    f"{prov_key!r} failed validation: {e}"
                ) from e
    return result


class ClientMixin(
    CacheMixin,
    LifecycleMixin,
    ListingMixin,
    MetadataMixin,
    UsageMixin,
):
    """Shared state and lifecycle for LLMClient and AsyncLLMClient.

    Encapsulates constructor, provider cache, usage
    tracking, config, and lifecycle. Does NOT contain
    ``complete()``, ``complete_stream()``, or ``embed()`` -- those
    are transport-specific and live on each concrete client.

    ``_is_async`` is the one place the shared lifecycle asks "am I the async
    client?"; AsyncLLMClient overrides it (no upward import of the subclass).
    """

    _is_async: bool = False

    def __init__(
        self,
        config: ClientConfig | None = None,
        *,
        # All kwargs default to _UNSET: passed (even None) overrides the
        # config field; omitted keeps it.
        default_provider: str | None = _UNSET,
        default_model: str | None = _UNSET,
        default_embed_model: str | None = _UNSET,
        default_transcribe_model: str | None = _UNSET,
        default_speak_model: str | None = _UNSET,
        provider_configs: dict[str, Any] | None = _UNSET,
        cost_tracking: bool | None = _UNSET,
        pricing: dict[str, Any] | None = _UNSET,
        default_retries: int | None = _UNSET,
        retry_budget: float | None = _UNSET,
        retry_backoff: float | None = _UNSET,
        model_data_files: dict[str, Any] | list[Any] | None = _UNSET,
        max_audio_bytes: int | None = _UNSET,
        max_message_bytes: int | None = _UNSET,
        max_stream_text: int | None = _UNSET,
        model_data_dir: str | None = _UNSET,
        confine_model_data: bool | None = _UNSET,
        enforce_transport_audit: bool | None = _UNSET,
    ) -> None:
        # Merge config + individual kwargs: a passed kwarg
        # (even None) overrides the config field; _UNSET keeps it
        # (pricing=None CLEARS the field). The caller's
        # config object is never mutated: cfg is replaced (shallow
        # copy) below, so shared ClientConfig instances stay
        # read-only to us.
        cfg = config if config is not None else ClientConfig()
        # One table instead of one branch per kwarg: every field passed (even None)
        # overrides; _UNSET is skipped. provider_configs=None means "empty".
        passed = {
            "default_provider": default_provider,
            "default_model": default_model,
            "default_embed_model": default_embed_model,
            "default_transcribe_model": default_transcribe_model,
            "default_speak_model": default_speak_model,
            "provider_configs": provider_configs,
            "cost_tracking": cost_tracking,
            "pricing": pricing,
            "default_retries": default_retries,
            "retry_budget": retry_budget,
            "retry_backoff": retry_backoff,
            # Consumer-provided model-data JSON files: same bundled-file schema (version-checked), strict-validated,
            # gap-fill only (never override a bundled exact row). A list belongs to the default
            # provider; a {provider_key: [paths]} mapping names its own.
            "model_data_files": model_data_files,
            "max_audio_bytes": max_audio_bytes,
            "max_message_bytes": max_message_bytes,
            "max_stream_text": max_stream_text,
            "model_data_dir": model_data_dir,
            "confine_model_data": confine_model_data,
            "enforce_transport_audit": enforce_transport_audit,
        }
        overrides: dict[str, Any] = {k: v for k, v in passed.items() if v is not _UNSET}
        if overrides.get("provider_configs", _UNSET) is None:
            overrides["provider_configs"] = {}
        elif "provider_configs" in overrides:
            # Same shape law the config's validate() enforces: a
            # non-dict container refuses here with the typed error
            # (dict() would crash with a bare TypeError first).
            if not isinstance(overrides["provider_configs"], dict):
                raise LLMKitConfigurationError(
                    f"provider_configs must be a dict, got "
                    f"{type(overrides['provider_configs']).__name__}"
                )
            overrides["provider_configs"] = dict(overrides["provider_configs"])
        if overrides:
            # Shallow copy keeps the caller's dict face; the
            # wholesale-replacement law is enforced at the reader
            # layer (the mixin never edits nested dicts in place),
            # and the client stores its own copy of the nested
            # dicts.
            cfg = dataclasses.replace(cfg, **overrides)
        else:
            # Copy unconditionally: the env-var fallback below may write
            # into cfg, and the caller's object must stay unmutated.
            cfg = dataclasses.replace(cfg)

        # A client with no default provider/model is legal (per-call routing);
        # a call that names no model and finds no default raises at call time
        # in _resolve. validate() checks the config's own values.
        cfg.validate()

        # Post-validation env-var fallback (ClientConfig is pure-explicit;
        # the env entry point is from_env()). Falsy -- not just None --
        # counts as missing: an empty string left default_provider=""
        # failing at call time otherwise.
        env_provider, env_model, env_embed, env_transcribe, env_speak = _env_defaults()
        if not cfg.default_provider:
            cfg.default_provider = env_provider
        if not cfg.default_model:
            cfg.default_model = env_model
        if not cfg.default_embed_model:
            cfg.default_embed_model = env_embed
        if not cfg.default_transcribe_model:
            cfg.default_transcribe_model = env_transcribe
        if not cfg.default_speak_model:
            cfg.default_speak_model = env_speak

        self._default_provider = cfg.default_provider
        self._default_model = cfg.default_model
        self._default_embed_model = cfg.default_embed_model
        self._default_transcribe_model = cfg.default_transcribe_model
        self._default_speak_model = cfg.default_speak_model
        self._max_audio_bytes = cfg.max_audio_bytes
        self._max_message_bytes = cfg.max_message_bytes
        self._max_stream_text = cfg.max_stream_text
        self._enforce_transport_audit = cfg.enforce_transport_audit
        # The inner per-provider dicts copy too: a shallow top-level
        # dict shares the caller's nested dicts, so a caller mutation
        # through cfg.provider_configs[key] would alias the client's
        # private state (the wholesale-replacement law keeps the
        # MIXIN from mutating, not the caller from aliasing us).
        self._provider_configs = {
            k: dict(v) if isinstance(v, dict) else v
            for k, v in (cfg.provider_configs or {}).items()
        }
        # Copy the pricing dict: values are immutable
        # (input, output) tuples, so a dict-level copy is sufficient --
        # a caller mutating cfg.pricing in place after construction
        # must not change this client's cost math.
        self._pricing = dict(cfg.pricing) if cfg.pricing is not None else None
        self._providers: dict[str, "LLMProvider"] = {}
        # Per-key single-flight locks for the provider build door
        # (the get-once law: concurrent cold-key callers pay ONE
        # build; the metadata seam's law -- the lock stays
        # registered).
        self._provider_singleflight: dict[str, threading.Lock] = {}
        self._closing = False
        # Providers displaced by swap_provider on an async client that still hold a live
        # async client; aclose() awaits their aclose() (a sync close() cannot release them).
        self._displaced_async: list["LLMProvider"] = []
        self.cost_tracking = cfg.cost_tracking
        self.usage = TokenUsage()
        self._lock = threading.Lock()
        # Per-key single-flight locks for resolve_model_info
        # (the resolve-once law: concurrent first calls pay ONE fetch)
        self._resolve_inflight: dict[tuple[str, str], threading.Lock] = {}
        # The metadata-fetch-degraded warning is throttled to once per
        # (provider, model) until a fetch succeeds again -- a long
        # outage must not produce one WARNING per request.
        self._meta_warned: set[tuple[str, str]] = set()
        # ``_lock`` (threading.Lock) guards the provider cache + usage.
        # The async client's ``_async_lock`` resolves to a per-loop
        # asyncio.Lock (AsyncIOMixin), so the sync client never
        # allocates one.
        # Normalize retry settings at the single storage point (a raw
        # None reaching the retry loops would TypeError on the first
        # FAILED attempt): retries=None -> 0 ("no retries"), budget=None
        # -> inf, backoff=None -> 0.5 (finite base wait). Per-call
        # None overrides resolve against these values ("use the
        # instance default", not "clear it again").
        self.default_retries = cfg.default_retries if cfg.default_retries is not None else 0
        self.default_retry_budget = cfg.retry_budget if cfg.retry_budget is not None else float("inf")
        self.default_retry_backoff = cfg.retry_backoff if cfg.retry_backoff is not None else 0.5
        # Consumer model data, normalized ONCE at construction. A list of paths
        # rides under the DEFAULT provider's key; a mapping is
        # keyed by provider already. The ConsumerModelData objects
        # are per-instance by design (two clients, two datasets);
        # malformed files raise HERE, at construction (fail loud,
        # never a silently-half-loaded consumer table).
        self._consumer_data: dict[str, "ConsumerModelData"] = {}
        self._consumer_data = _load_consumer_data(cfg, self._default_provider)
        # The resolve-once instance cache:
        # resolve() composes the live-API + JSON ladder at
        # CONSTRUCTION/boot, never per call -- the cache makes
        # the once-law structural. Keyed (provider, model_id);
        # a route swap resolving a new id pays one round trip,
        # the same id never re-pays.
        self._resolved_model_info: dict[tuple[str, str], "ModelInfo | None"] = {}
        self._log = logging.getLogger("llmkit.llmclient")

    # --- shared internals ------------------------------------------------

    def _resolve(
        self,
        model: str | None,
        *,
        capability: str,
    ) -> tuple["LLMProvider", str]:
        if capability not in _CAPABILITY_ENV_HINT:
            raise LLMKitConfigurationError(
                f"Unknown capability {capability!r}; known: {sorted(_CAPABILITY_ENV_HINT)}"
            )
        chosen = model
        if chosen is None:
            # ONE dispatch home: the capability -> default-field map
            # beside the capability table; a capability absent from
            # the map rides the general default model by design (the
            # map's comment owns the two-tables edit law).
            field_name = _CAPABILITY_DEFAULT_FIELD.get(capability)
            chosen = (
                getattr(self, field_name) if field_name is not None
                else self._default_model
            )
        if chosen is None:
            # LLMKitConfigurationError, not ValueError: this is a
            # configuration error (missing default model) and the
            # library has a dedicated type for it (used at
            # construction). A plain ValueError would leak
            # implementation detail and force callers to
            # special-case ValueError.
            env_hint = _CAPABILITY_ENV_HINT[capability]
            raise LLMKitConfigurationError(
                f"No model specified for {capability!r} and no "
                f"{env_hint} env var set"
            )
        provider_key, model_name = split_model(chosen)
        provider = self.get_provider(provider_key)
        return provider, model_name

    def _resolve_retry(
        self,
        retries: int | None,
        retry_budget: float | None,
        retry_backoff: float | None,
        provider: "LLMProvider",
        model_name: str,
    ) -> tuple[int, float, float, str]:
        """Resolve per-call retry params, falling back to the client
        defaults for each that is ``None``.

        The None-clears-default contract has a single source of truth
        so a new call path can't drift.
        Returns ``(max_retries, budget, backoff, full_model)``.
        """
        # Per-call overrides never pass through ClientConfig.validate()
        # (the construction gate the client defaults ride), so the RAW
        # arguments type at this door BEFORE the fallback: bool rides int
        # as 0/1 and is refused explicitly; a fractional retries count,
        # a negative knob, or a non-finite float (NaN/inf survive the
        # type and negative rungs -- NaN compares False to everything)
        # corrupts the retry loop silently. The defaults ride verbatim:
        # their law is the construction gate's (an unlimited-budget inf
        # default stays legal by that gate's own contract).
        for _name, _raw in (
            ("retries", retries),
            ("retry_budget", retry_budget),
            ("retry_backoff", retry_backoff),
        ):
            if _raw is None:
                continue
            if isinstance(_raw, bool) or not isinstance(_raw, (int, float)):
                raise LLMKitRequestError(
                    f"{_name} must be a number or None; got {_raw!r}"
                )
            if _name == "retries" and not isinstance(_raw, int):
                raise LLMKitRequestError(
                    f"retries must be a whole number; got {_raw!r}"
                )
            if isinstance(_raw, float) and not math.isfinite(_raw):
                raise LLMKitRequestError(
                    f"{_name} must be a finite number; got {_raw!r}"
                )
            if _raw < 0:
                raise LLMKitRequestError(
                    f"{_name} must be >= 0; got {_raw!r}"
                )
        max_retries = retries if retries is not None else self.default_retries
        budget = retry_budget if retry_budget is not None else self.default_retry_budget
        backoff = retry_backoff if retry_backoff is not None else self.default_retry_backoff
        full_model = f"{provider.provider_key}/{model_name}"
        return max_retries, budget, backoff, full_model


class SyncIOMixin(ClientMixin):
    """The blocking surface: the sync spellings of the network-capable
    calls and the threading-lock usage accounting. LLMClient only."""

    def list_models(self, provider: str | None = None) -> list[str]:
        return self._list_models(provider)

    def list_models_full(self, provider: str | None = None) -> list[ModelInfo]:
        return self._list_models_full(provider)

    def resolve_model_info(
        self, model_id: str, provider: str | None = None,
    ) -> "ModelInfo | None":
        """Resolve ONE model's metadata through THE LADDER (see ``_resolve_model_info``)."""
        return self._resolve_model_info(model_id, provider)

    def ping(self, provider: str | None = None) -> "PingResult":
        """Ping a provider (see ``_ping``)."""
        return self._ping(provider)

    def record_usage(
        self, model_name: str, usage: dict[str, Any] | None,
        cost: float | None = None, *, provider_key: str | None = None,
    ) -> None:
        """Record a call's usage and cost on ``self.usage``.

        Public, lock-safe entry point for external callers (e.g. a
        custom provider reporting usage to the client).

        Lock-scope contract: pricing is computed OUTSIDE the lock;
        the lock is held only around the frozen ``TokenUsage.accumulated``
        reference swap. Keep it that way -- no logging, I/O, or token
        math inside the ``with self._lock`` block. Cost is computed
        from the resolved row's pricing when not given (``provider_key``
        names the row's provider; default: the client's default provider);
        ``cost_tracking=False`` forces it to None. A caller-given cost
        must be a finite number (bool excluded): non-numeric garbage
        would crash the sum, and nan or inf would ride the totals
        forever -- the boundary refuses typed.

        The usage dict is verified numeric before anything reads it
        (a bad shape would crash inside the accumulation, half-way
        through the pricing work): one gate, one typed refusal,
        before any state moves.
        """
        if usage is None:
            return
        _validate_usage_shape(model_name, usage)
        # An EMPTY usage with a caller cost RIDES: the accumulator's
        # own law reads the counts as zero and lands the cost -- the
        # caller's cost is never discarded (an empty dict is a real
        # report shape, not a silence).
        cost = self._resolve_recorded_cost(model_name, usage, cost, provider_key)
        with self._lock:
            self.usage = self.usage.accumulated(model_name, usage, cost)

    def reset_usage(self) -> None:
        with self._lock:
            self.usage = TokenUsage()


class AsyncIOMixin(ClientMixin):
    """The awaitable surface: worker-thread twins of the network-capable
    calls and asyncio-lock usage accounting. The blocking spellings are NOT
    on this surface. AsyncLLMClient only."""

    _is_async = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Per-loop usage locks: one asyncio.Lock per running event
        # loop. The cross-loop face is why: a single Lock shared by two
        # concurrent loops fails the second (its waiters bind to the
        # first loop's waiter list). The guard makes first-creation
        # atomic across loops; the placeholder serves the no-loop read
        # (construction-time introspection) and is never awaited,
        # because nothing runs without a loop.
        self._async_locks: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Lock
        ] = weakref.WeakKeyDictionary()
        self._async_locks_guard = threading.Lock()
        self._async_lock_placeholder = asyncio.Lock()
        # The join-event start lives on the INSTANCE: the class
        # default is only the "no open event" read; lifecycle state
        # is per instance, never shared class state.
        self._aclose_done: "asyncio.Event | None" = None

    @property
    def _async_lock(self) -> asyncio.Lock:
        """The usage lock for the CALLING event loop. One Lock shared
        across concurrent loops fails the second; one Lock per loop
        keeps each loop's usage accounting mutually excluded without
        cross-loop coupling."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._async_lock_placeholder
        with self._async_locks_guard:
            lock = self._async_locks.get(loop)
            if lock is None:
                lock = self._async_locks[loop] = asyncio.Lock()
            return lock


    async def alist_models(self, provider: str | None = None) -> list[str]:
        """Async twin of ``list_models`` (runs it in a worker thread)."""
        return await asyncio.to_thread(self._list_models, provider)

    async def alist_models_full(self, provider: str | None = None) -> list[ModelInfo]:
        """Async twin of ``list_models_full`` (runs it in a worker thread)."""
        return await asyncio.to_thread(self._list_models_full, provider)

    async def aping(self, provider: str | None = None) -> "PingResult":
        """Async twin of ``ping`` (runs it in a worker thread)."""
        return await asyncio.to_thread(self._ping, provider)

    async def aresolve_model_info(
        self, model_id: str, provider: str | None = None,
    ) -> "ModelInfo | None":
        """Async twin of ``resolve_model_info`` (a live fetch may do network I/O)."""
        return await asyncio.to_thread(self._resolve_model_info, model_id, provider)

    async def record_usage(
        self, model_name: str, usage: dict[str, Any] | None,
        cost: float | None = None, *, provider_key: str | None = None,
    ) -> None:
        """Record a call's usage under the asyncio lock (priced outside it)."""
        if usage is None:
            return
        _validate_usage_shape(model_name, usage)
        # An EMPTY usage with a caller cost RIDES (see the sync twin).
        # The pricing walk rides a worker thread beside its twin: the
        # row read holds the client's sync threading.Lock, and holding
        # that from the event-loop thread would block every other
        # coroutine behind a close()/resolve_model_info() caller on
        # the same client. The walk price is the same; the
        # accumulator's consistency stays under the asyncio lock.
        cost = await asyncio.to_thread(
            self._resolve_recorded_cost, model_name, usage, cost, provider_key
        )
        async with self._async_lock:
            self.usage = self.usage.accumulated(model_name, usage, cost)

    async def reset_usage(self) -> None:
        """Reset usage under the asyncio lock (mutually excluded with record_usage)."""
        async with self._async_lock:
            self.usage = TokenUsage()


# The module's byte-stable import face: every consumer (src and
# tests) imports these names from here; the seams beneath compose.
__all__ = [
    "ClientMixin",
    "SyncIOMixin",
    "AsyncIOMixin",
    "split_model",
    "provider_has_live_async_client",
    "_load_consumer_data",
    "_UNSET",
    "_CAPABILITY_ENV_HINT",
    "_DISPLACED_ASYNC_MAX",
    "_validate_usage_shape",
]
