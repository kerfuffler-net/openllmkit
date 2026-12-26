"""The listing seam: provider listings and the connectivity ping.

Reads client state declared on the mixin (``ClientMixin`` in base owns
the assignments); the provider build door lives on the cache seam,
called through the ``ClientMixin`` self type."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from llmkit.errors import LLMKitConfigurationError
from llmkit.types import PingResult

if TYPE_CHECKING:
    import threading
    from typing import Callable

    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ConsumerModelData
    from llmkit.provider import LLMProvider


# ping()'s missing-provider message -- one home; the two raise
# sites (no providers configured / providers configured but none
# given) share the prefix, the second appends the key list.
_PING_NO_PROVIDER = (
    "ping() requires a provider; "
    "pass provider= or set default_provider"
)


class ListingMixin:
    """The listing + ping seam."""

    _default_provider: "str | None"
    _consumer_data: "dict[str, ConsumerModelData]"
    # The client composition (``ClientMixin`` in base) supplies the
    # build door and the lock-guarded cache state; typed here for
    # this seam's readers.
    get_provider: "Callable[..., LLMProvider]"
    _lock: "threading.Lock"
    _providers: "dict[str, LLMProvider]"

    def _listing_provider(self, provider: str | None) -> str:
        """The provider a listing call targets: the explicit argument,
        else the client default; a missing default is a usage error
        with one shared message (list_models and list_models_full
        are the same shape -- one guard, two thin listings)."""
        if provider is None:
            if self._default_provider is None:
                raise LLMKitConfigurationError(
                    "no provider given and no default configured. "
                    "Pass provider= explicitly, set "
                    "ClientConfig(default_provider=...) on the client, "
                    "or build the config with ClientConfig.from_env() "
                    "to honour the LLMKIT_PROVIDER env var"
                )
            return self._default_provider
        return provider

    def _list_models(self, provider: str | None = None) -> list[str]:
        prov = self.get_provider(self._listing_provider(provider))
        return prov.list_models()

    def _list_models_full(self, provider: str | None = None) -> list[ModelInfo]:
        """The live listing composed through the resolution ladder:
        every live row rides ``llmkit.model_resolve.compose`` with
        this client's per-provider consumer data; a live row returns
        as-is when the ladder returns None (no consumer row)."""
        from llmkit.model_resolve import compose

        prov_key = self._listing_provider(provider)
        prov = self.get_provider(prov_key)
        consumer = self._consumer_data.get(prov_key)
        out: list[ModelInfo] = []
        for live in prov.list_models_full():
            row = compose(prov_key, live.id, live, consumer=consumer)
            out.append(live if row is None else row)
        return out

    def _ping(self, provider: str | None = None) -> "PingResult":
        """Ping a provider to check connectivity and list models.

        ``provider`` is the provider key (e.g. "ollama"). If not
        given, falls back to ``self._default_provider``. If both
        are unset, raises :class:`LLMKitConfigurationError` (no falling
        through to ``next(iter(self._providers))``, which is non-deterministic
        dict order).

        The explicit ``provider`` argument takes precedence over
        ``self._default_provider``.
        """
        # Resolution order: explicit arg > default.
        if provider is None and self._default_provider is not None:
            provider = self._default_provider
        if provider is None:
            # Snapshot under the lock and raise outside it --
            # the f-string must not iterate the dict while a
            # concurrent close()/swap_provider() can mutate it.
            with self._lock:
                if not self._providers:
                    raise LLMKitConfigurationError(_PING_NO_PROVIDER)
                provider_keys = sorted(self._providers.keys())
            raise LLMKitConfigurationError(
                _PING_NO_PROVIDER
                + f" (providers built this session: {provider_keys})"
            )
        t0 = time.time()
        try:
            prov = self.get_provider(provider)
            models = prov.list_models()
            latency_ms = (time.time() - t0) * 1000.0
            return PingResult(
                ok=True,
                latency_ms=latency_ms,
                model_count=len(models),
            )
        except Exception as e:
            latency_ms = (time.time() - t0) * 1000.0
            return PingResult(
                ok=False,
                latency_ms=latency_ms,
                error=type(e).__name__,
                error_obj=e,
            )
