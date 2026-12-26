"""Anthropic provider's models-API face: the model listing walk and the
single-model live fetch, as a mixin ``AnthropicProvider`` composes.

Reads the provider's per-instance state (the per-id fetch cache and
inflight locks are initialized by ``AnthropicProvider.__init__``; the
listing cache and its build lock + the private-copy helpers ride the
``LLMProvider`` base). The two constants bound the listing walk and the
fetch cache (moved with the face they bound).
"""

from __future__ import annotations

import urllib.parse

from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    import threading
    from llmkit.model_info import ModelInfo

from llmkit.errors import (
    LLMKitError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.models import translate_anthropic_entry

# Maximum entries in the per-id model-info fetch cache (the live
# single-model retrieve). Bounded with the same oldest-first
# eviction idiom as _MODEL_CAPS_MAX.
_FETCH_INFO_CACHE_MAX: int = 256

from llmkit.providers.concurrency import _idle_singleflight_sweep


# The listing walk's page bound: the real catalog grows page by
# page, not without end -- a hostile server that never clears
# has_more must not spin the walk forever (the bounded-read culture
# at every other door).
_MAX_LISTING_PAGES = 100


class AnthropicModelsApiHost:
    """The type-only host face ``AnthropicModelsApi`` composes onto.

    Bare annotations declare the twelve members the mixin reads:
    identity (``provider_key``, ``base_url``), transport
    (``_transport``), the two locks (``_lock``, ``_listing_lock``),
    the per-instance fetch-cache state ``AnthropicProvider.__init__``
    allocates (``_fetch_info_cache``, ``_fetch_inflight``), and the
    five ``LLMProvider`` base or provider-module callables
    (``_headers``, ``_http_error``, ``_private_cached_models``,
    ``_set_cached_models``, ``_private_info_copy``). A bare
    annotation creates no runtime class attribute, so nothing in the
    gap shadows the base's real implementations; the concrete class
    supplies every member. The callable rows erase parameter detail
    (``...``) by design: precise signatures would need runtime
    bodies, and bodies in the gap would shadow the base.
    """

    provider_key: str
    base_url: str
    _transport: Any
    _lock: threading.Lock
    _listing_lock: threading.Lock
    _fetch_info_cache: dict[str, "ModelInfo | None"]
    _fetch_inflight: dict[str, Any]

    _headers: Callable[..., dict[str, str]]
    _http_error: Callable[..., LLMKitError]
    _private_cached_models: Callable[..., list[ModelInfo] | None]
    _set_cached_models: Callable[..., None]
    _private_info_copy: Callable[..., ModelInfo]


class AnthropicModelsApi(AnthropicModelsApiHost):
    """The Anthropic models-API mixin: the listing walk
    (``list_models_full``) and the single-model live fetch
    (``fetch_model_info``). Composed by ``AnthropicProvider``
    ahead of ``LLMProvider`` so these overrides win over the
    base's loud-default stubs.
    """


    def list_models_full(self) -> list["ModelInfo"]:
        """Return the full model metadata in canonical ModelInfo shape.

        Walks ``GET /v1/models`` across its pages once per provider
        instance (the API pages at its default size; the walk chases
        the ``has_more``/last-id cursor). The payload is cached on
        the instance; the first call does the round-trips,
        subsequent calls return the cached list.

        Returns a list of :class:`llmkit.models.ModelInfo` -- the
        library's provider-agnostic shape. The Anthropic-native
        payload is translated via
        :func:`llmkit.models.translate_anthropic_entry` and the
        original entry is preserved in ``ModelInfo.raw`` for
        callers that need provider-specific fields.

        The legacy sampling parameters (``temperature``, ``top_p``,
        ``top_k``) are not in the canonical shape; they're
        implicitly supported on legacy models and rejected on
        4.7+/5.x models. We track those rejections in
        ``_model_caps`` (see ``_supports_sampling``).
        """
        # Double-checked listing build on the dedicated
        # build lock. The first call walks the paged
        # fetch; subsequent calls return the cached list. Under
        # concurrency, only one thread builds; the rest
        # observe the populated cache. The lock is NOT
        # ``self._lock``: the build holds it across the
        # whole network round trip, and a stalled listing
        # must not block the per-request machinery. Cache
        # reads/writes stay on ``_cache_lock`` inside the
        # helpers.
        cached = self._private_cached_models()
        if cached is not None:
            return cached
        with self._listing_lock:
            cached = self._private_cached_models()
            if cached is not None:
                return cached
            # Paginate: the API pages at its default page size and
            # the next page rides ``after=<last id>``; a single-page
            # read would silently truncate the catalog past the page
            # size. ``has_more`` false (or absent) ends the walk; a
            # truthy ``has_more`` with an empty page or a cursorless
            # last entry also ends it (no page to chase).
            entries_raw: list[Any] = []
            page_after: str | None = None
            _pages = 0
            while True:
                _pages += 1
                if _pages > _MAX_LISTING_PAGES:
                    raise LLMKitProviderError(
                        self.provider_key, None,
                        f"model listing exceeded {_MAX_LISTING_PAGES} pages "
                        "(has_more never cleared)",
                    )
                url = f"{self.base_url}/v1/models"
                if page_after is not None:
                    url = (f"{self.base_url}/v1/models"
                           f"?after={urllib.parse.quote(page_after, safe='')}")
                headers = self._headers(content_type=False)
                resp = self._transport.get(url, headers=headers)
                if resp.status_code >= 400:
                    raise self._http_error(resp, context={})
                data = self._transport.parse_json(resp)
                # A present-but-null listing container is the same
                # read-as-empty face the family's parsers use (or []
                # on the container row): list(None) would crash.
                container = data.get("data")
                if container is not None and not isinstance(container, list):
                    # parse_json guarantees the BODY is an object,
                    # not each field: a truthy non-list container row
                    # would crash list() below.
                    raise LLMKitProviderError(
                        self.provider_key, resp.status_code,
                        f"listing container is {type(container).__name__}, "
                        "not a list (malformed payload)",
                    )
                page_entries = list(container or [])
                entries_raw.extend(page_entries)
                if not data.get("has_more") or not page_entries:
                    break
                _last = page_entries[-1]
                _last_id = _last.get("id") if isinstance(_last, dict) else None
                if not isinstance(_last_id, str) or not _last_id:
                    # A truthy has_more with a cursorless or non-string
                    # last id has no page to chase: the walk ends, and
                    # a hostile cursor never rides the unescaped URL.
                    break
                page_after = _last_id
            # Translate each Anthropic-native entry into the canonical
            # ModelInfo shape. The raw entry is preserved in
            # ModelInfo.raw for provider-specific features.
            infos = [translate_anthropic_entry(e, provider_key=self.provider_key)
                     for e in entries_raw]
            self._set_cached_models(infos)
            # The cache keeps its own instances; every caller
            # hands out private copies of the just-built rows
            # (the private-copy law).
            return [self._private_info_copy(m) for m in infos]

    def fetch_model_info(self, model_id: str) -> "ModelInfo | None":
        """Live metadata for ONE model via ``GET /v1/models/{id}``
        (the resolution ladder's live step for this provider).

        One round trip for the requested id only. The server resolves
        aliases (``claude-haiku-4-5`` -> ``claude-haiku-4-5-20251001``),
        so the returned row carries the dated id. Failure honesty (the
        ladder's law): 404 -> ``None`` (an honest negative: not on the
        server, the ladder continues to JSON); any other HTTP error or
        a transport failure RAISES (the ladder catches, logs, degrades
        to JSON-only -- "couldn't check" never masquerades as "not
        there"). Instance-cached per requested id
        (bounded, single-flight); a 404's ``None`` is NOT memoized
        -- a later call re-checks (the spec-111 law). Concurrent
        first calls pay ONE round trip.
        """
        import threading as _threading
        with self._lock:
            hit = self._fetch_info_cache.get(model_id)
            if hit is not None:
                # The private-copy law: the caller gets its
                # own rows; the cache never leaks its
                # instances.
                return self._private_info_copy(hit)
            flight = self._fetch_inflight.setdefault(
                model_id, _threading.Lock())
        with flight:
            with self._lock:
                hit = self._fetch_info_cache.get(model_id)
                if hit is not None:
                    return self._private_info_copy(hit)
            # No pop in the holder's finally: the per-id flight
            # lock stays registered (the metadata seam's law) --
            # queued callers serialize behind the holder and
            # re-check the cache; popping a HELD lock here would
            # let a latecomer spin a second lock while a waiter
            # still holds the first (a duplicate /v1/models/{id}
            # fetch).
            _idle_singleflight_sweep(self._fetch_inflight, self._lock)
            return self._fetch_model_info_uncached(model_id)

    def _fetch_model_info_uncached(self, model_id: str) -> "ModelInfo | None":
        """One GET + translate + bounded cache store (see fetch_model_info)."""
        if not model_id:
            # An empty id would degrade to the collection URL (the
            # quote of "" is ""): the ladder's honest negative is
            # cheaper than a listing-route round trip. But an empty
            # id is CALLER ERROR, never that negative: None means
            # not-on-the-server (the 404 face, never memoized) --
            # caller error refuses typed instead.
            raise LLMKitRequestError(
                f"{self.provider_key}: model id is empty; nothing to fetch."
            )

        # The id is interpolated into the URL path: quoted like the
        # gemini fetch (safe='' -- identity for legal model ids,
        # refuse-shaped for path characters).
        url = f"{self.base_url}/v1/models/{urllib.parse.quote(model_id, safe='')}"
        headers = self._headers(content_type=False)
        resp = self._transport.get(url, headers=headers)
        if resp.status_code == 404:
            # An honest negative, NOT memoized (the spec-111
            # law): a later call re-checks. The ladder continues
            # to JSON on the None either way.
            return None
        if resp.status_code >= 400:
            raise self._http_error(resp, context={})
        entry = self._transport.parse_json(resp)
        info = translate_anthropic_entry(entry, provider_key=self.provider_key)
        with self._lock:
            self._fetch_info_cache[model_id] = info
            # bounded, oldest-first eviction
            while len(self._fetch_info_cache) > _FETCH_INFO_CACHE_MAX:
                self._fetch_info_cache.pop(next(iter(self._fetch_info_cache)))
        # The cache keeps its own instance; the caller gets a
        # private copy (the private-copy law).
        return self._private_info_copy(info)
