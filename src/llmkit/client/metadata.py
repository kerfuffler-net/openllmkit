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
from llmkit.model_info_parse import private_info_copy

if TYPE_CHECKING:
    from typing import Callable

    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ConsumerModelData
    from llmkit.provider import LLMProvider


class MetadataMixin:
    """The model-info resolution seam."""

    _lock: threading.Lock
    _resolved_model_info: "dict[tuple[str, str], ModelInfo | None]"
    # Single-flight locks are LONG-LIVED per (provider, model) pair:
    # never popped while HELD (a pop hands queued waiters an orphaned
    # lock the dict can no longer reach; a later pop-by-key can delete
    # a newer thread's entry). The holder's completion re-check serves
    # every queued caller; a failed attempt hands the attempt to the
    # next waiter. The map stays bounded: idle entries sweep once it
    # tops its page (the sweep pops only unlocked locks; a racer swept
    # between registration and acquire rides its own lock object to
    # completion and re-checks the cache). The warned set is bounded
    # the same size: topping the cap resets the one-per-pair throttle.
    _resolve_inflight: "dict[tuple[str, str], threading.Lock]"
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

        A failed or degraded resolve caches nothing: every call for
        that pair re-attempts the live fetch while no successful row
        answers (failure honesty); ``_row_for_request`` composes the
        bundled fallback row and throttles its WARNING per pair.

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
                # The private-copy law at this boundary: a caller's
                # mutation can never poison the cached row (the
                # request-path gates read exactly this object
                # downstream). A cached None (a legal not-degraded
                # miss) rides through uncopied.
                cached = self._resolved_model_info[cache_key]
                return None if cached is None else private_info_copy(cached)
            flight = self._resolve_inflight.setdefault(
                cache_key, threading.Lock())
        with flight:
            with self._lock:
                if cache_key in self._resolved_model_info:
                    cached = self._resolved_model_info[cache_key]
                    # The private-copy law at this boundary: a
                    # caller's mutation can never poison the cached
                    # row (the request-path gates read exactly this
                    # object downstream). A cached None (a legal
                    # not-degraded miss) rides through uncopied.
                    return None if cached is None else (
                        private_info_copy(cached))
                # The lock is long-lived per key: queued callers
                # serialize behind the holder and re-check here, so a
                # finished fetch serves its cached row to everyone
                # waiting, and a failed attempt hands the attempt to
                # the next waiter.
            # The flight map stays bounded: idle entries sweep once
            # the page tops. The sweep rides the holder's side (this
            # flight lock is held): the holder's own entry and every
            # waiter's are held right now, so only idle leftovers
            # drop -- a HELD lock is never popped (the race the
            # never-pop law removed stays dead).
            from llmkit.providers.concurrency import _idle_singleflight_sweep
            _idle_singleflight_sweep(self._resolve_inflight, self._lock)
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
            from llmkit.model_resolve import resolve_outcome as _ladder_resolve
            # The ladder returns a ResolveOutcome: a hook-failure
            # degrade (outcome.degraded) stays cache-less so the next
            # call retries the fetch.
            outcome = _ladder_resolve(
                prov_key, model_key,
                fetch_hook=fetch_hook,
                consumer=self._consumer_data.get(prov_key),
            )
            with self._lock:
                if (not outcome.degraded
                        and target is self._providers.get(prov_key)):
                    cached_row = (None if outcome.info is None
                                  else private_info_copy(outcome.info))
                    self._resolved_model_info[cache_key] = cached_row
                    # The store face hands a copy too: the cache and
                    # the first caller never share one instance (the
                    # store-then-return arm of the private-copy law).
                    return (None if cached_row is None
                            else private_info_copy(cached_row))
            # The withheld-write arm (a degraded outcome, or the
            # provider identity changed mid-fetch) rides the same
            # private-copy law: no cache write, still a private
            # face (nothing the caller mutates can poison a ladder
            # or bundle row).
            return None if outcome.info is None else (
                private_info_copy(outcome.info))
    def _row_for_request(self, provider_key: str, model_name: str) -> "ModelInfo | None":
        """The resolved row a request reads (output cap, message cap): the cached
        ladder answer, fetched on first use. A transient metadata failure never
        fails a completion: the request proceeds on the bundle-composed row (no
        live data), which is NOT cached, so the next call retries the fetch. A
        non-transient failure (config, bug-shaped) logs an ERROR with its stack;
        if the bundled data itself is unreadable, that error surfaces."""
        try:
            row = self._resolve_model_info(model_name, provider_key)
            with self._lock:
                self._meta_warned.discard((provider_key, model_name))
            return row
        except Exception as e:
            # The completion-never-fails law holds for the transient
            # face: the request proceeds on the bundle-composed row.
            # The FACES differ: a transport/decode failure (the
            # ladder's net) is an outage -- a throttled WARNING,
            # retried next call. Config failures and bug-shaped errors
            # (the ladder propagated them) are deterministic: an ERROR
            # with its stack, every occurrence, never an outage
            # promise.
            from llmkit.model_resolve import (
                _TRANSPORT_DECODE_NET, compose as _compose,
            )
            from llmkit.providers.concurrency import SINGLEFLIGHT_MAP_MAX
            if isinstance(e, _TRANSPORT_DECODE_NET):
                with self._lock:
                    if len(self._meta_warned) >= SINGLEFLIGHT_MAP_MAX:
                        # The warned set tops its cap: reset the
                        # one-per-pair throttle (the next failure of
                        # any pair warns once again).
                        self._meta_warned.clear()
                    if (provider_key, model_name) not in self._meta_warned:
                        self._meta_warned.add((provider_key, model_name))
                        self._log.warning(
                            "model metadata fetch failed for %s/%s (%s: %s); using bundled data, will retry",
                            provider_key, model_name, type(e).__name__, e)
            else:
                self._log.error(
                    "model metadata fetch for %s/%s raised a "
                    "non-transient failure (%s: %s)",
                    provider_key, model_name, type(e).__name__, e,
                    exc_info=True,
                )
            # The fallback composes the STRIPPED id: a prefixed name
            # resolves its rows by the bare id (the same split the
            # ladder rides).
            model_key = model_name
            if "/" in model_name and model_name.split("/", 1)[0] == provider_key:
                model_key = model_name.split("/", 1)[1]
            return _compose(provider_key, model_key, None,
                            consumer=self._consumer_data.get(provider_key))
