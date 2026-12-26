"""Ollama provider's models-API face: the full-listing walk (with its
per-model ``/api/show`` fan-out) and the single-model live fetch, as a
mixin ``OllamaProvider`` composes.

Reads the provider's per-instance state (the per-id show cache and
inflight locks are initialized by ``OllamaProvider.__init__``; the
listing cache, its build lock and the private-copy helpers ride the
``LLMProvider`` base; the tags helper (``_tags_models_field``) rides
``OllamaProvider``, supplying the mixin from higher in the MRO). The
wire path and the fetch-cache bound ride the face they bound; the
fan-out default stays with ``provider.py`` (the constructor's env
fallback reads it).
"""

from __future__ import annotations

import httpx
import threading
import time

from typing import TYPE_CHECKING, Any, Callable, cast

if TYPE_CHECKING:
    import logging
    from llmkit.capabilities import ProviderCapabilities
    from llmkit.model_info import ModelInfo

from llmkit.errors import (
    LLMKitError, LLMKitMalformedResponseError, LLMKitProviderError,
)

#: Ollama API endpoint paths for the listing walk's faces: the tags
#: fetch (shared with ``provider.py``'s ``list_models``, which
#: re-imports this name) and the per-model show fetch.
_API_TAGS_PATH = "/api/tags"
_API_SHOW_PATH = "/api/show"

#: Bound for the per-instance ``/api/show`` cache (oldest-first eviction).
_SHOW_INFO_CACHE_MAX_ENTRIES = 256

from llmkit.providers.concurrency import _idle_singleflight_sweep

#: Seconds a /api/show entry stays trusted: an older entry -- positive
#: or the 404 negative -- re-fetches on the next read (a model pulled
#: onto the server after a 404 resolves again).
_SHOW_INFO_TTL_S: float = 300.0

#: The cache-read sentinel: absent-or-expired (both faces store their
#: stored-at stamp, so a 404 negative serves within the TTL).
_SHOW_CACHE_MISS = object()


class OllamaModelsApiHost:
    """The type-only host face ``OllamaModelsApi`` composes onto.

    Bare annotations declare the sixteen members the mixin reads:
    identity (``provider_key``, ``base_url``), transport
    (``_transport``), the capability row (``capabilities``), the show
    fan-out width (``_show_concurrency``), the two locks (``_lock``,
    ``_listing_lock``), the per-instance show-cache state
    ``OllamaProvider.__init__`` allocates (``_show_info_cache``,
    ``_show_inflight``), the instance logger (``_log``), the tags
    helper (``_tags_models_field``), and the ``LLMProvider`` base
    callables (``_headers``, ``_http_error``, ``_private_cached_models``,
    ``_set_cached_models``, ``_private_info_copy``). A bare annotation
    creates no runtime class attribute, so nothing in the gap shadows
    the base's real implementations; the concrete class supplies every
    member. The callable rows erase parameter detail (``...``) by
    design: precise signatures would need runtime bodies, and bodies
    in the gap would shadow the base.
    """

    provider_key: str
    base_url: str
    _transport: Any
    capabilities: ProviderCapabilities
    _show_concurrency: int
    _lock: threading.Lock
    _listing_lock: threading.Lock
    _show_info_cache: dict[str, "tuple[float, ModelInfo | None]"]
    _show_inflight: dict[str, Any]
    _log: logging.Logger

    _tags_models_field: Callable[..., list[Any]]
    _headers: Callable[..., dict[str, str]]
    _http_error: Callable[..., LLMKitError]
    _private_cached_models: Callable[..., "list[ModelInfo] | None"]
    _set_cached_models: Callable[..., None]
    _private_info_copy: Callable[..., ModelInfo]


class OllamaModelsApi(OllamaModelsApiHost):

    def list_models_full(self) -> list["ModelInfo"]:
        """Return the full model metadata in canonical ModelInfo shape.

        Calls ``GET /api/tags`` to get the installed model names,
        then ``POST /api/show`` once per model to get the
        capabilities + context length. The Ollama-native response
        is translated into the library's canonical ``ModelInfo``
        via :func:`llmkit.models.translate_ollama_entry`; the raw
        response is preserved in ``ModelInfo.raw``.

        One HTTP round-trip per model on first call; cached on the
        instance. For accounts with N models that's N+1 calls. If
        you have a lot of models and call this often, consider
        reusing the provider instance.
        """
        from llmkit.models import translate_ollama_entry

        # Double-checked listing build on the dedicated build
        # lock. Without it, every concurrent first-caller
        # would do the N+1 HTTP round-trips (one /api/tags +
        # N /api/show); with it, only one build runs. It is
        # NOT ``self._lock``: the build holds it across the
        # whole network fan-out, and a stalled listing must
        # not block the per-request machinery. Cache
        # reads/writes stay on ``_cache_lock`` (the base's own
        # cache lock, declared and taken in llmkit/provider.py)
        # inside the helpers.
        cached = self._private_cached_models()
        if cached is not None:
            return cached
        with self._listing_lock:
            cached = self._private_cached_models()
            if cached is not None:
                return cached
            # Step 1: list[Any] model names.
            tags_url = f"{self.base_url}{_API_TAGS_PATH}"
            try:
                tags_resp = self._transport.get(
                    tags_url, headers=self._headers(),
                )
            except (httpx.HTTPError, OSError) as e:
                # The list_models/_fetch_show precedent (defense-in-depth
                # below the transport's own typed conversion).
                raise LLMKitProviderError(
                    self.provider_key, None,
                    f"ollama transport failed: {e}",
                ) from e
            names = []
            try:
                if tags_resp.status_code >= 400:
                    raise self._http_error(tags_resp)
                tags_data = self._transport.parse_json(tags_resp)
            except (httpx.HTTPError, OSError) as e:
                # The same wrap: the parse_json face rides the typed
                # contract, never a raw transport escape.
                raise LLMKitProviderError(
                    self.provider_key, None,
                    f"ollama transport failed: {e}",
                ) from e
            # The one shape validation, shared with list_models
            # (a null 'models' field would crash the loop with a raw
            # TypeError instead of a typed LLMKitProviderError).
            tags_models = self._tags_models_field(tags_data)
            omitted = False
            for m in tags_models:
                if not isinstance(m, dict):
                    # The shipped _tags_models_field raises typed on a
                    # non-object row; this walk-level skip is the
                    # resilience face for host variants whose guard is
                    # laxer and hands such rows through.
                    self._log.warning(
                        "ollama /api/tags entry is %s, not an object; "
                        "entry omitted from the list", type(m).__name__)
                    omitted = True
                    continue
                name = m.get("name") if isinstance(m.get("name"), str) else (
                    m.get("model") if isinstance(m.get("model"), str) else ""
                )
                if name:
                    names.append(name)
                else:
                    self._log.warning(
                        "ollama /api/tags row without a name/model string; "
                        "entry omitted from the list")
                    omitted = True
            # Step 2: for each model, hit /api/show in parallel
            # (worker count configurable via show_concurrency /
            # OLLAMA_SHOW_CONCURRENCY).
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _fetch_show(name: str) -> ModelInfo | None:
                """Fetch /api/show for one model. Returns ModelInfo or None on error."""
                show_url = f"{self.base_url}{_API_SHOW_PATH}"
                try:
                    show_resp = self._transport.post(
                        show_url, json={"name": name},
                        headers=self._headers(),
                    )
                except (LLMKitProviderError, httpx.HTTPError, OSError) as e:
                    # One model's transport fetch failing (the typed
                    # provider error, the transport family) omits that
                    # model and logs -- the listing itself must never
                    # die through as_completed on a single bad endpoint.
                    # Programming errors (TypeError and friends) RAISE:
                    # a regression can never masquerade as 'fewer
                    # models'.
                    self._log.warning(
                        "ollama /api/show failed for %r: %s; "
                        "model omitted from the list", name, e)
                    return None
                if show_resp.status_code >= 400:
                    self._log.warning("ollama /api/show for %r returned HTTP %s; model omitted from the list", name, show_resp.status_code)
                    return None
                try:
                    payload = self._transport.parse_json(show_resp)
                except LLMKitProviderError as e:
                    # Decode failures are HONEST here: a JSONDecodeError
                    # no longer masquerades as a translate failure (the
                    # raw path's .json() face is gone -- one parse path).
                    self._log.warning(
                        "ollama /api/show for %r returned an unreadable "
                        "body: %s; model omitted from the list", name, e)
                    return None
                payload.setdefault("model", name)
                try:
                    return translate_ollama_entry(
                        payload,
                        provider_key=self.provider_key,
                        exhaustive=self.capabilities.api_capabilities_exhaustive,
                    )
                except (
                    ValueError, KeyError, TypeError,
                    LLMKitMalformedResponseError,
                ) as e:
                    # Translate refusals (the entry parser's typed
                    # family: value/shape faces + the malformed
                    # envelope) ride the omission arm: the row
                    # warns and drops.
                    self._log.warning(
                        "skipping ollama model %r: "
                        "translate_ollama_entry failed: %s",
                        name, e,
                    )
                    return None

            infos: list[ModelInfo] = []
            with ThreadPoolExecutor(max_workers=self._show_concurrency) as pool:
                futures = {
                    pool.submit(_fetch_show, name): name
                    for name in names
                }
                for future in as_completed(futures):
                    # A future failure is a programming error by
                    # construction: the transport/typed faces are
                    # caught INSIDE _fetch_show (logged, that model
                    # omitted). Let it kill the listing loud -- a
                    # regression can never masquerade as 'fewer
                    # models'.
                    result = future.result()
                    if result is not None:
                        infos.append(result)
                    else:
                        omitted = True
            # Sort by name for stable ordering.
            infos.sort(key=lambda m: m.id)
            # A degraded listing (any model omitted with its warning:
            # the /api/show arms, or a tags row dropped at the walk)
            # returns honest but never seeds the cache: the next call
            # re-fetches, so an ollama hiccup costs one listing call,
            # not a shortened list for the cache lifetime (the
            # metadata seam's degraded-rows-never-cached law).
            if not omitted:
                self._set_cached_models(infos)
            # The cache keeps its own instances; every caller
            # hands out private copies of the just-built rows
            # (the private-copy law).
            return [self._private_info_copy(m) for m in infos]

    def _cached_show(self, model_id: str) -> Any:
        """The TTL-aware cache read: the module's ``_SHOW_CACHE_MISS``
        sentinel means absent-or-expired; a hit returns a private
        copy (the 404 negative serves ``None`` within the TTL -- it
        is a stored entry, not an absence)."""
        with self._lock:
            entry = self._show_info_cache.get(model_id)
        if entry is None:
            return _SHOW_CACHE_MISS
        stored_at, info = entry
        if time.monotonic() - stored_at <= _SHOW_INFO_TTL_S:
            return None if info is None else self._private_info_copy(info)
        # Expired: drop it so the bounded oldest-first eviction keeps
        # its meaning (an expired entry never keeps a hot slot).
        with self._lock:
            if self._show_info_cache.get(model_id) is entry:
                self._show_info_cache.pop(model_id, None)
        return _SHOW_CACHE_MISS

    def fetch_model_info(self, model_id: str) -> "ModelInfo | None":
        """Live metadata for ONE model via ``POST /api/show`` (the
        resolution ladder's live step).

        THE LIVE STEP'S TARGETED SHAPE: one round trip for the
        requested id only -- never the /api/tags N+1 fan-out
        ``list_models_full()`` pays. Failure honesty (the ladder's
        law): 404 -> ``None`` (an honest negative: not on the
        server, continue to JSON); any transport/HTTP error
        RAISES (the ladder catches, logs, degrades to JSON-only
        -- "couldn't check" never masquerades as "not there").
        Instance-cached per id under the entry TTL (a route swap
        must not re-pay within the window; an abandoned id's row
        re-fetches once the TTL passes).
        """
        cached = self._cached_show(model_id)
        if cached is not _SHOW_CACHE_MISS:
            return cast("ModelInfo | None", cached)
        with self._lock:
            flight = self._show_inflight.setdefault(
                model_id, threading.Lock())
        with flight:
            cached = self._cached_show(model_id)
            if cached is not _SHOW_CACHE_MISS:
                return cast("ModelInfo | None", cached)
            # No pop in the holder's finally: the per-id flight
            # lock stays registered (the metadata seam's law) --
            # queued callers serialize behind the holder and
            # re-check the cache; popping a HELD lock here would
            # let a latecomer spin a second lock while a waiter
            # still holds the first (a duplicate /api/show).
            _idle_singleflight_sweep(self._show_inflight, self._lock)
            return self._fetch_show_uncached(model_id)

    def _fetch_show_uncached(self, model_id: str) -> "ModelInfo | None":
        """One /api/show round trip + translate + bounded cache store."""
        from llmkit.models import translate_ollama_entry  # lazy: same seam as list_models_full
        show_url = f"{self.base_url}{_API_SHOW_PATH}"
        try:
            show_resp = self._transport.post(
                show_url, json={"name": model_id},
                headers=self._headers(),
            )
        except (httpx.HTTPError, OSError) as e:
            raise LLMKitProviderError(self.provider_key,
                                      None, f"/api/show failed: {e}") from e
        if show_resp.status_code == 404:
            self._remember_show(model_id, None)   # honest negative: cached like a hit
            return None
        if show_resp.status_code >= 400:
            raise self._http_error(show_resp)
        # A 200 with a malformed or non-object body is a provider
        # fault, typed at the one parse path (the transport's
        # parse_json -- the same face every endpoint rides), so
        # resolve() degrades to the bundled data instead of a raw
        # JSONDecodeError wedging the ladder.
        payload = self._transport.parse_json(show_resp)
        payload.setdefault("model", model_id)
        try:
            info = translate_ollama_entry(
                payload,
                provider_key=self.provider_key,
                exhaustive=self.capabilities.api_capabilities_exhaustive,
            )
        except (ValueError, KeyError, TypeError) as e:
            # An entry the translator refuses is a provider-side data
            # fault: typed so resolve() degrades to the bundled rungs
            # instead of a raw ValueError wedging the ladder -- the
            # same tuple the /api/tags listing path catches.
            raise LLMKitProviderError(
                self.provider_key, None,
                f"/api/show translate failed: {e}",
            ) from e
        self._remember_show(model_id, info)
        # The cache keeps its own instance; the caller gets a
        # private copy (the private-copy law).
        return self._private_info_copy(info)

    def _remember_show(self, model_id: str, info: "ModelInfo | None") -> None:
        """Cache a /api/show answer (a model's info, or None for a 404)
        with its stored-at stamp; bounded, oldest first, TTL-read."""
        with self._lock:
            self._show_info_cache[model_id] = (time.monotonic(), info)
            while len(self._show_info_cache) > _SHOW_INFO_CACHE_MAX_ENTRIES:
                self._show_info_cache.pop(next(iter(self._show_info_cache)))
