"""The lifecycle seam: the one provider-release policy, the
displacement park, invalidate/swap, and the sync close, plus the
live-async-client probe (this module's helper).

Reads client state declared on the mixin (``ClientMixin`` in base owns
the assignments)."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from llmkit.errors import LLMKitLifecycleError

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo
    from llmkit.provider import LLMProvider


def provider_has_live_async_client(provider: Any) -> bool:
    """True if a provider DECLARES holding a live (created,
    not-yet-aclosed) async resource that a *sync* close would leak.

    The provider declares -- one contract method,
    ``held_async_resources()`` returning a list -- and this
    predicate consumes the declaration, making the liveness
    judgment itself (a resource reporting ``is_closed`` False is a
    live httpx.AsyncClient shape). An object that does not
    implement the contract -- or whose declaration is not a
    list/tuple -- reads as nothing-to-leak, the conservative
    default (:func:`capabilities_of` doctrine).
    """
    held = getattr(provider, "held_async_resources", None)
    if not callable(held):
        return False
    try:
        resources = held()
    except Exception:
        # A provider's broken declaration cannot steer lifecycle
        # decisions: it reads as "no declared async resources" (the
        # predicate's conservative not-callable face), so teardown
        # and the release warnings proceed on the close result alone.
        return False
    if not isinstance(resources, (list, tuple)):
        return False
    for res in resources:
        if getattr(res, "is_closed", None) is False:
            return True
    return False


# One displaced-registry bound for both displacement doorways:
# a buggy loop displacing providers forever cannot grow the
# registry without bound.
_DISPLACED_ASYNC_MAX = 32


class LifecycleMixin:
    """The provider-release lifecycle seam."""

    _lock: threading.Lock
    _providers: "dict[str, LLMProvider]"
    _closing: bool
    _displaced_async: "list[LLMProvider]"
    _is_async: bool
    _log: "logging.Logger"
    _enforce_transport_audit: bool
    _resolved_model_info: "dict[tuple[str, str], ModelInfo | None]"

    def _release_provider(
        self, prov: "LLMProvider", key: str, tag: str, *,
        skip_shared: bool,
    ) -> None:
        """The ONE policy for releasing a provider instance, OUTSIDE
        the client lock: when ``skip_shared`` the caller already proved
        the instance is still served by another cache key -- log and
        skip (the surviving key owns the lifecycle); otherwise a
        best-effort sync close with failures logged at WARNING, then a
        WARNING when a sync-client release leaves live async resources
        open (AsyncLLMClient / aclose() owns those). Every release
        face -- the build paths' discards, invalidate_provider's and
        swap_provider's teardowns, and the eviction release -- calls
        this, so the policy cannot drift between them."""
        if skip_shared:
            self._log.info(
                "%s(%r): instance shared by another cache key; skipping "
                "the close (the surviving key owns the lifecycle)",
                tag, key,
            )
            return
        try:
            prov.close()
        except Exception:
            self._log.warning(
                "%s: error closing provider %r", tag, key, exc_info=True,
            )
        if not self._is_async and provider_has_live_async_client(prov):
            self._log.warning(
                "%s(%r): %s holds live async resources "
                "(httpx.AsyncClient) but this is a sync client; its "
                "async resources will NOT be cleaned up -- use "
                "AsyncLLMClient / aclose() for async providers.",
                tag, key, type(prov).__name__,
            )

    def _evict_displaced(self, prov: "LLMProvider") -> None:
        """A cap-evicted displaced provider RELEASES through the ONE
        release policy, plus the eviction-specific WARNING when a live
        async client remains: the entry has left the registry, so
        aclose() will never drain it, and a sync close cannot release
        the async side."""
        self._release_provider(
            prov, prov.provider_key, "evict_displaced", skip_shared=False,
        )
        if provider_has_live_async_client(prov):
            self._log.warning(
                "evicted displaced provider %s still holds live async "
                "resources; a sync close cannot release them -- the "
                "async side is left to the process, aclose-drain your "
                "displacements before they reach the cap",
                prov.provider_key,
            )

    def _displace(
        self, old: "LLMProvider | None", shared: bool,
    ) -> tuple[bool, list["LLMProvider"], list["LLMProvider"]]:
        """The displacement decision both doorways share, called
        UNDER the client lock: when ``old`` holds a live async client
        and no other cache key serves it, the instance parks for
        aclose() to drain instead of taking the caller's sync close
        (a sync close would leak the live async client; aclose closes
        a displaced instance outright, so displacement must not take
        an instance another cache key still serves). Parking evicts
        the oldest displaced entries to keep the registry within its
        bound. Returns ``(displaced, evicted, stale)``: evicted
        entries release through :meth:`_evict_displaced` OUTSIDE the
        lock; stale entries (a victim the cache still serves) are
        de-registered under this lock and logged outside it. ``displaced``
        False means the caller keeps ``old`` for its own close path.
        """
        displaced = (
            old is not None
            and self._is_async
            and provider_has_live_async_client(old)
            and not shared
        )
        evicted: list["LLMProvider"] = []
        stale: list["LLMProvider"] = []
        # ``old is not None`` is implied by ``displaced`` (its first
        # conjunct); naming it here gives the type-checker the
        # narrowing for the append below.
        if old is not None and displaced:
            # The append lives INSIDE the caller's same lock block:
            # one critical section for the cache write and the
            # displaced append. A concurrent aclose() either sees the
            # displaced entry (drains it) or the client is already
            # _closing (both doorways refuse while closing above) --
            # no gap between two sections for the displaced
            # provider's live httpx.AsyncClient to leak through. The
            # shared-instance gate keeps the drain from closing an
            # instance another key still serves; the shared guard in
            # the doorway owns its sync-close path.
            while len(self._displaced_async) >= _DISPLACED_ASYNC_MAX:
                # Collect only; the release runs OUTSIDE the lock (a
                # provider's close() may re-enter the client --
                # closing under the lock deadlocks). A victim the
                # cache still serves is a stale park entry:
                # de-register it, never close it behind the cache's
                # back.
                victim = self._displaced_async.pop(0)
                if any(p is victim for p in self._providers.values()):
                    stale.append(victim)
                    continue
                evicted.append(victim)
            self._displaced_async.append(old)
        return displaced, evicted, stale

    def _drain_displacement(
        self,
        evicted: list["LLMProvider"],
        stale: list["LLMProvider"],
    ) -> None:
        """The OUTSIDE-the-lock half of :meth:`_displace`: evicted
        entries release through the ONE release policy (a provider's
        close() may re-enter the client -- closing under the lock
        deadlocks); stale entries were already de-registered under
        the lock -- the cache owns them -- and are logged here."""
        for _ev in evicted:
            self._evict_displaced(_ev)
        for _st in stale:
            self._log.info(
                "stale displaced entry %s is served by the provider "
                "cache; dropping the park registration (the cache "
                "owns it)",
                _st.provider_key,
            )

    def _clear_resolved_state(self, provider_key: str) -> None:
        """Drop the resolved-metadata face for ONE provider: the
        resolved-row cache keyed over the store. A rebuilt or
        swapped-in provider must never inherit the old instance's
        rows."""
        dead: set[tuple[str, str]] = {
            k for k in self._resolved_model_info if k[0] == provider_key}
        for k in dead:
            self._resolved_model_info.pop(k, None)

    def invalidate_provider(self, key: str) -> None:
        """Pop a cached provider and close the discarded instance.

        The close runs OUTSIDE the lock (closing under
        the client lock could deadlock) and, like :meth:`swap_provider`,
        refuses while the client is closing
        (:class:`LLMKitLifecycleError`), emits the async-live-client
        warning when the discarded instance holds a live async client
        and this is a sync client (an invalidated async provider would
        leak its httpx.AsyncClient), and skips the close when another
        cache key still serves the SAME instance -- displacement for
        aclose() to drain also requires no other key to serve it.
        """
        with self._lock:
            if self._closing:
                raise LLMKitLifecycleError(
                    "client is closing; cannot invalidate a provider"
                )
            old = self._providers.pop(key, None)
            # A rebuilt provider must not serve stale resolved
            # metadata: drop the resolved-row cache for this
            # provider (re-resolve is lazy on the next call).
            self._clear_resolved_state(key)
            if old is None:
                shared = False
            else:
                shared = any(p is old for p in self._providers.values())
            displaced, evicted, stale = self._displace(old, shared)
            if displaced:
                old = None
        self._drain_displacement(evicted, stale)
        if old is None:
            return
        # The shared decision rides the SAME single critical section as
        # the pop and the displacement -- recomputing it after the lock
        # would open a TOCTOU where a concurrent swap of the surviving
        # key displaces the instance and this thread still closes it
        # (double close: once here, once through the drain).
        self._release_provider(
            old, key, "invalidate_provider", skip_shared=shared,
        )

    def swap_provider(self, key: str, instance: "LLMProvider") -> None:
        """Replace (or insert) a provider instance in the cache.

        A displaced instance is closed OUTSIDE the lock (same
        idiom as the discarded-build path in :meth:`get_provider`):
        the old provider must not leak. Displacement shares
        :meth:`invalidate_provider`'s shared-instance gate: a live-
        async instance still served by another cache key -- or by
        this same key under a re-swap -- is not displaced; the
        shared-instance guard owns the close side. The close
        failure is logged, not raised -- swapping is a replacement, not
        a teardown, and a stale close() failure must not block the new
        instance from taking effect.

        The swap door runs the same transport audit as the build door
        (default-on; the client knob opts out); a refused swap reports
        the transport refusal before the closing check.

        If the swapped-in instance holds live async resources
        (detected via :func:`provider_has_live_async_client`) and
        this is a sync client,
        log a WARNING: the sync ``close()`` cannot ``await
        prov.aclose()`` -- use :class:`AsyncLLMClient`. The gate is
        the single live-state predicate (subclass declarations
        behave per LSP). No warning on the
        mere presence of an inherited coroutine ``aclose`` (a
        documented no-op for sync-only usage) -- that would be noise.
        """
        if self._enforce_transport_audit:
            # The same seam audit as the build door: a swapped-in
            # instance bypasses no law.
            from llmkit.security import audit_provider_transport

            audit_provider_transport(instance)
        with self._lock:
            if self._closing:
                raise LLMKitLifecycleError(
                    "client is closing; cannot swap in a provider"
                )
            old = self._providers.get(key)
            self._providers[key] = instance
            # Same invalidation as invalidate_provider: the new
            # instance must not serve stale resolved metadata.
            self._clear_resolved_state(key)
            # The caller swapped IN an instance that itself sat
            # displaced: the park is stale, the cache write above
            # owns the lifecycle again.
            self._displaced_async = [
                e for e in self._displaced_async if e is not instance]
            if old is None:
                shared = False
            else:
                # A self-swap finds the just-inserted instance itself:
                # shared True -- one instance, one lifecycle, no
                # displacement and no close either way.
                shared = any(p is old for p in self._providers.values())
            displaced, evicted, stale = self._displace(old, shared)
            if displaced:
                old = None
        self._drain_displacement(evicted, stale)
        if old is not None and old is not instance:
            # A re-swap of the SAME instance must not close it:
            # identity, not equality -- one instance, one lifecycle.
            # The shared decision rode the SAME single critical section
            # as the cache write -- recomputing it after the lock would
            # open a double-close TOCTOU against a concurrent
            # displacement of the surviving key. The surviving key owns
            # the lifecycle.
            self._release_provider(
                old, key, "swap_provider", skip_shared=shared,
            )
        if (
            not self._is_async
            and provider_has_live_async_client(instance)
        ):
            self._log.warning(
                "swap_provider(%r): %s holds live async resources "
                "(httpx.AsyncClient) but this is a sync client; its async "
                "resources will NOT be cleaned up by sync close(). "
                "Use AsyncLLMClient / aclose() for async providers.",
                key,
                type(instance).__name__,
            )

    def close(self) -> None:
        """Close all providers (sync path).

        ``_closing`` makes get_provider() refuse new providers for the
        lifetime of the client (never reopened). Snapshot -> release ->
        iterate: ``prov.close()`` calls run OUTSIDE the lock (same
        pattern as :meth:`aclose`), so a provider whose close()
        re-entered the client cannot deadlock it. Only the sync
        ``prov.close()`` is called here -- awaiting ``aclose()`` from a
        sync method is a fundamental Python constraint. Every
        release rides the ONE release policy (the WARNING on a close
        failure, the live-async warning) and the identity-dedupe
        below, so the close path cannot drift from the doorways.
        """
        with self._lock:
            self._closing = True
            providers = list(self._providers.values())
            providers += self._displaced_async
            self._displaced_async.clear()
            self._providers.clear()
        # One close per live instance, no matter under how many keys
        # it was registered: a re-registered instance is released
        # exactly once (identity, not equality -- the one-lifecycle
        # rule the doorways guard), and a broken key cannot abort
        # the sweep (the release policy owns its exception).
        _released: set[int] = set()
        for prov in providers:
            if id(prov) in _released:
                continue
            try:
                key = prov.provider_key
            except Exception:
                # One more face the policy owns: a provider whose
                # provider_key is unusable cannot abort the sweep --
                # the unlabelable instance releases under a constant.
                key = "<provider with an unusable provider_key>"
            self._release_provider(prov, key, "close", skip_shared=False)
            _released.add(id(prov))