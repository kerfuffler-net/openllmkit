"""The model-info seam: THE LADDER resolve-once door and the
per-request row reader.

Reads client state declared on the mixin (``ClientMixin`` in base owns
the assignments); the provider build door lives on the cache seam,
called through the ``ClientMixin`` self type."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from llmkit.errors import LLMKitConfigurationError

if TYPE_CHECKING:
    from typing import Callable

    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ConsumerModelData
    from llmkit.provider import LLMProvider


# During a metadata outage, resolved rows are not re-cached and the
# failed fetch re-attempts are SPACED by this many served stand-in
# calls between live attempts (attempt-count based, no clock -- the
# same face reads deterministically in tests and in prod).
_META_RESOLVE_BACKOFF_ATTEMPTS = 2


class MetadataMixin:
    """The model-info resolution seam."""

    _lock: threading.Lock
    _resolved_model_info: "dict[tuple[str, str], ModelInfo | None]"
    _resolve_inflight: "dict[tuple[str, str], threading.Lock]"
    _last_known_row: "dict[tuple[str, str], ModelInfo | None]"
    _standin_serves: dict[tuple[str, str], int]
    _meta_warned: set[tuple[str, str]]
    _default_provider: "str | None"
    _consumer_data: "dict[str, ConsumerModelData]"
    _log: "logging.Logger"
    # The client composition (``ClientMixin`` in base) supplies the
    # build door and the cache state; typed here for this seam's
    # readers.
    get_provider: "Callable[..., LLMProvider]"
    _providers: "dict[str, LLMProvider]"

    def _resolve_model_info(
        self, model_id: str, provider: str | None = None,
    ) -> "ModelInfo | None":
        """Resolve ONE model's metadata through THE LADDER:
        provider live API (when supported) -> bundled
        JSON exact -> consumer JSON exact -> bundled family ->
        consumer family -> honest None. Provenance-stamped
        (``ModelInfo.source``; live rows carry ``fetched_at``).

        RESOLVE-ONCE: the (provider, id) pair
        caches on the client instance -- the CONSUMER calls this at
        construction/boot (an application's boot sequence, the CLI
        startup); the library's own ``__init__`` never pays a
        network round trip. After a first successful call, every
        call with the same pair is a cache hit, never a re-fetch.

        During a metadata outage the cache law is untouched:
        failed attempts are counted, and the degraded face may
        serve the last composed row for a few calls instead of
        refetching per request (attempt-based stand-down).

        ``provider`` defaults to ``self._default_provider``; the
        id may carry a ``provider/`` prefix, resolved by the same
        splitting ``_resolve`` uses.
        """
        prov_key = provider
        model_key = model_id
        if "/" in model_id and (provider is None
                                or model_id.split("/", 1)[0] == provider):
            # A prefixed id ("ollama/qwen3.8:27b") names its own
            # provider; strip it for the table lookups.
            maybe_prov, maybe_model = model_id.split("/", 1)
            prov_key, model_key = maybe_prov, maybe_model
        if prov_key is None:
            prov_key = self._default_provider
        if prov_key is None:
            raise LLMKitConfigurationError(
                "no provider given and no default configured"
            )
        cache_key = (prov_key, model_key)
        with self._lock:
            if cache_key in self._resolved_model_info:
                return self._resolved_model_info[cache_key]
            flight = self._resolve_inflight.setdefault(
                cache_key, threading.Lock())
        with flight:
            with self._lock:
                if cache_key in self._resolved_model_info:
                    return self._resolved_model_info[cache_key]
            # During an outage the stand-down rides BEFORE the live
            # attempt: a prior success serves its last-known row for
            # a few calls between spaced live refetches, so the fetch
            # never fires per request. The resolved-row cache law is
            # untouched (successful, non-degraded results only).
            with self._lock:
                _last = self._last_known_row.get(cache_key)
                _served = self._standin_serves.get(cache_key, 0)
                _standdown = (
                    _last is not None
                    and _served < _META_RESOLVE_BACKOFF_ATTEMPTS
                )
                if _standdown:
                    self._standin_serves[cache_key] = _served + 1
                    self._resolve_inflight.pop(cache_key, None)
            if _standdown:
                return _last
            # The degraded out-list rides the ladder call: a
            # hook-failure degrade stays cache-less so the next
            # call retries the fetch (failure honesty, spec 050).
            degraded: list[bool] = []
            try:
                prov = self.get_provider(prov_key)
                # The write-back below rides THIS captured identity:
                # the fetch goes through this instance, so a
                # concurrent invalidate/swap that drops it mid-fetch
                # must withhold the cache write (a stale row can
                # never survive its own invalidation).
                target = prov
                from llmkit.capabilities import capabilities_of

                fetch_hook = None
                if capabilities_of(prov).supports_model_info_fetch:
                    fetch_hook = prov.fetch_model_info
                from llmkit.model_resolve import resolve as _ladder_resolve
                info = _ladder_resolve(
                    prov_key, model_key,
                    fetch_hook=fetch_hook,
                    consumer=self._consumer_data.get(prov_key),
                    degraded=degraded,
                )
            except BaseException:
                # a failed resolve must not leave its single-flight lock behind
                with self._lock:
                    self._resolve_inflight.pop(cache_key, None)
                raise
            with self._lock:
                if not degraded and target is self._providers.get(prov_key):
                    self._resolved_model_info[cache_key] = info
                    self._last_known_row[cache_key] = info
                elif degraded:
                    # The live attempt happened (degraded): the serve
                    # window re-arms for the next spaced attempt.
                    self._standin_serves[cache_key] = 0
                self._resolve_inflight.pop(cache_key, None)
            return info

    def _row_for_request(self, provider_key: str, model_name: str) -> "ModelInfo | None":
        """The resolved row a request reads (output cap, message cap): the cached
        ladder answer, fetched on first use. A typed metadata failure NEVER fails
        a completion: the request proceeds on the bundle-composed row (no live
        data), which is NOT cached, so the next call retries the fetch."""
        try:
            row = self._resolve_model_info(model_name, provider_key)
            with self._lock:
                self._meta_warned.discard((provider_key, model_name))
            return row
        except Exception as e:
            # ANY fetch failure degrades the same way the typed lane
            # does: the provider hook may raise transport or decode
            # errors the typed hierarchy does not own, and the request
            # still proceeds on the bundle-composed row (the warning
            # log keeps the visibility identical). The warning is
            # throttled to once per (provider, model) -- a long outage
            # must not emit one WARNING per request.
            with self._lock:
                if (provider_key, model_name) not in self._meta_warned:
                    self._meta_warned.add((provider_key, model_name))
                    self._log.warning(
                        "model metadata fetch failed for %s/%s (%s: %s); using bundled data, will retry",
                        provider_key, model_name, type(e).__name__, e)
            from llmkit.model_resolve import compose as _compose
            return _compose(provider_key, model_name, None,
                            consumer=self._consumer_data.get(provider_key))
