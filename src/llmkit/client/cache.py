"""The provider-cache seam: the get-or-build door (one public accessor).

Reads client state declared on the mixin (``ClientMixin`` in base owns
the assignments); a cache build runs OUTSIDE the client lock and the
release policy stays on the lifecycle seam."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from llmkit.errors import LLMKitConfigurationError, LLMKitLifecycleError
from llmkit.providers import PROVIDER_REGISTRY, build_provider

if TYPE_CHECKING:
    from typing import Callable

    from llmkit.provider import LLMProvider


class CacheMixin:
    """The get-or-build provider cache seam."""

    _lock: threading.Lock
    _providers: "dict[str, LLMProvider]"
    _provider_configs: dict[str, Any]
    _enforce_transport_audit: bool
    _closing: bool
    # The client composition (``ClientMixin`` in base) supplies the
    # release policy; typed here so this seam's readers type-check.
    _release_provider: "Callable[..., None]"

    def get_provider(self, key: str) -> "LLMProvider":
        """Get or build a provider by key (single public accessor).

        **Locked read.** The common case (cache hit) serves under the
        client lock: close() takes the same lock for its claim
        (snapshot -> clear), so a hit can never hand out an instance
        whose teardown is already running. It is the same lock the
        build path uses, where the double-check prevents N concurrent
        first-time callers from each building an instance.
        ``close()`` sets ``_closing`` under the lock; the slow path
        re-checks it before building, so a closed client never opens a
        new provider. The build path also runs the transport audit
        (default-on; ``ClientConfig.enforce_transport_audit=False``
        opts out). If the client is closing, a refused build reports
        the transport refusal rather than the lifecycle error -- the
        audit precedes the closing check.

        A cached provider served while closing is still a cache *hit*,
        not a create -- refusing it would be misleading ("cannot
        create new providers"). It is already open; the hand-off is
        race-free under this lock, and the close loop that claims the
        dict owns its teardown immediately after. Only the build path
        refuses to create new providers.
        """
        # The cached provider serves under the lock: close()'s claim
        # (snapshot -> clear) takes the same lock, so a hit can never
        # hand out an instance whose teardown is already running.
        # Still no _closing check on a hit -- a pre-existing provider
        # served while closing is a hit, not a creation.
        with self._lock:
            prov = self._providers.get(key)
            if prov is not None:
                return prov

        # Slow path: miss (or closing). No config means "the registered
        # type named by the instance key, with defaults". An explicit
        # config MUST carry a "type" field (fail closed). Copied, not
        # popped -- provider_configs must survive rebuilds (close()
        # clears the instance cache; a rebuild re-reads it).
        raw_cfg = self._provider_configs.get(key)
        # ABSENT means defaults; an explicit empty dict
        # is a PRESENT config and must carry a type field like any
        # other (fail closed).
        if raw_cfg is None:
            provider_type = key
            cfg = {}
        elif not isinstance(raw_cfg, dict):
            raise LLMKitConfigurationError(
                f"provider_configs[{key!r}] must be a dict, got "
                f"{type(raw_cfg).__name__}"
            )
        elif "type" not in raw_cfg:
            raise LLMKitConfigurationError(
                f"provider_configs[{key!r}] is missing the required "
                f"'type' field (e.g. {{'type': 'ollama', ...}})"
            )
        else:
            provider_type = raw_cfg["type"]
            cfg = {k: v for k, v in raw_cfg.items() if k != "type"}
        # The build door types the value beside the presence check it
        # already owns: a post-construction mutation of the stored
        # config (the construction copy shares the inner dicts) must
        # refuse typed, not die on unhashable registry membership.
        # None is refused with the same face: it passes validation
        # and would reach the registry as a "type" that is not a
        # type.
        if not isinstance(provider_type, str):
            raise LLMKitConfigurationError(
                f"provider_configs[{key!r}]['type'] must be a string "
                f"provider type; got "
                f"{type(provider_type).__name__}"
            )
        if provider_type not in PROVIDER_REGISTRY:
            # Lazy registry -- populate before the membership
            # check (build_provider would do it, but we want the full
            # set for the error message).
            from llmkit.providers import _populate_registry
            _populate_registry()
            if provider_type not in PROVIDER_REGISTRY:
                raise LLMKitConfigurationError(
                    f"Unknown provider type {provider_type!r} for instance {key!r}; known: "
                    f"{sorted(PROVIDER_REGISTRY)}"
                )
        # Build OUTSIDE the lock (construction is slow; holding the
        # client lock across it would serialize every operation).
        # The post-build decision, the insert, and the close check
        # share ONE lock acquisition: the loser's release below can
        # never race a close snapshot that also owns the instance --
        # it was never registered.
        instance = build_provider(provider_type, **cfg)
        if self._enforce_transport_audit:
            # The seam audit re-runs the transport law over the BUILT
            # provider: the constructors' guard cannot be bypassed by
            # any build path. The client knob is the explicit opt-out.
            from llmkit.security import audit_provider_transport

            try:
                audit_provider_transport(instance)
            except LLMKitConfigurationError:
                self._release_provider(
                    instance, key, "get_provider (transport-refused)",
                    skip_shared=False,
                )
                raise
        decided: "LLMProvider | None" = None
        discard: str | None = None
        with self._lock:
            cached = self._providers.get(key)
            if cached is not None:
                decided = cached
                discard = "race"
            elif self._closing:
                discard = "closing"
            else:
                # Registered: the cache (and a follow-up close claim)
                # owns the instance from here.
                self._providers[key] = instance
                decided = instance
        if discard == "race":
            # Lost the race to a cache fill. The release runs OUTSIDE
            # the lock, and it cannot double-close: the deciding read
            # shared the SAME lock acquisition as the would-be insert,
            # so the loser was never in any close snapshot.
            self._release_provider(
                instance, key, "get_provider (race loser)",
                skip_shared=False,
            )
        elif discard == "closing":
            # Close claimed the deciding acquisition before our insert;
            # the built instance was never registered, so its release
            # outside the lock cannot double-close.
            self._release_provider(
                instance, key, "get_provider (client closing)",
                skip_shared=False,
            )
            raise LLMKitLifecycleError(
                "client is closing; cannot create new providers"
            )
        assert decided is not None
        return decided
