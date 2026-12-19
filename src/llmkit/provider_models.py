"""Provider model cache and listing face of the provider contract.

The mixin composes onto ``LLMProvider`` (``llmkit.provider``): the
transport-level live-listing memoization (the cache trio and the
per-row private-copy law), the listing defaults, and the live
single-model fetch declaration. Concrete providers override the
listing and fetch faces; the cache trio is shared infrastructure.

The per-provider ``models_api`` mixins (anthropic/ollama) compose
ahead of the base so their overrides win; those Host faces' callable
annotations (``_private_cached_models``, ``_set_cached_models``,
``_private_info_copy``) resolve through this composition.
"""

from __future__ import annotations

from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    import threading

    from llmkit.model_info import ModelInfo

from llmkit.errors import LLMKitNotSupportedError
from llmkit.model_info_parse import private_info_copy


class ProviderModelListingHost:
    """The type-only annotation face ``ProviderModelListing`` composes onto."""

    provider_key: str
    _cache_lock: threading.Lock
    _models_full_cache: "list[ModelInfo] | None"
    _not_supported: Callable[..., LLMKitNotSupportedError]


class ProviderModelListing(ProviderModelListingHost):
    """The provider-contract model cache/listing mixin (composed by ``LLMProvider``)."""

    # -------------------------------------------------------------------
    # Model cache
    # -------------------------------------------------------------------

    def _get_cached_models(self) -> "list[ModelInfo] | None":
        """Return a fresh list of the cache's own rows; the rows
        stay the cache's own objects, and caller faces go through
        ``_private_cached_models`` (the per-row private-copy law)."""
        with self._cache_lock:
            cached = self._models_full_cache
        return None if cached is None else list(cached)

    def _private_cached_models(self) -> "list[ModelInfo] | None":
        """The per-row private-copy law for the listings faces:
        every cached ModelInfo is handed out exactly once per
        caller -- the returned rows share NOTHING mutable with the
        cache or with other callers. ``None`` rides through (no
        cache yet)."""
        cached = self._get_cached_models()
        if cached is None:
            return None
        return [self._private_info_copy(m) for m in cached]

    def _set_cached_models(self, models: "list[ModelInfo]") -> None:
        """Store models in the cache (under self._cache_lock)."""
        with self._cache_lock:
            self._models_full_cache = list(models)

    @staticmethod
    def _private_info_copy(info: "ModelInfo") -> "ModelInfo":
        """The private-copy law for every live cache: a row handed
        to a caller is a private copy sharing NOTHING mutable with
        the cache it came from -- the shared home in
        model_info_parse builds the copy."""
        return private_info_copy(info)

    # -------------------------------------------------------------------
    # Model listing
    # -------------------------------------------------------------------

    def list_models(self) -> list[str]:
        """List model IDs, sorted and deduplicated (default: from
        ``list_models_full()``; providers with a lightweight ID-only
        API can override for a cheaper call)."""
        from llmkit.errors import LLMKitNotSupportedError
        from llmkit.model_info import bundled_model_ids

        try:
            full = self.list_models_full()
        except LLMKitNotSupportedError:
            return bundled_model_ids(self.provider_key)
        return sorted({m.id for m in full if m.id})

    def list_models_full(self) -> "list[ModelInfo]":
        """List models in the canonical ModelInfo shape (default:
        LLMKitNotSupportedError; providers with a capabilities API override).
        Consumers read this provider-agnostic shape and never branch
        on provider."""
        raise self._not_supported(
            "list_models_full",
            hint=(
                "this provider does not expose a capabilities API; "
                "list_models() returns model IDs without metadata"
            ),
        )

    # -------------------------------------------------------------------
    # Live model-info fetch (the resolution ladder)
    # -------------------------------------------------------------------

    def fetch_model_info(self, model_id: str) -> "ModelInfo | None":
        """Fetch ONE model's live metadata, or ``None`` (not on the
        server).

        Default: not supported (the declaration's
        ``supports_model_info_fetch`` is off -- never call this on
        such a provider; the ladder's live step is conditional on
        the declaration object).
        Implementations MUST distinguish their failures:

        - model absent from the server -> return ``None`` (an
          honest negative answer, the ladder continues to JSON);
        - transport/API failure -> RAISE the provider error (the
          ladder catches it, logs a WARNING, and degrades to
          JSON-only -- "couldn't check" never masquerades as
          "not there").

        The returned row carries ``source="live"`` +
        ``fetched_at`` (the ladder stamps them). Implementations
        cache per model id on the instance: ``resolve()`` runs at
        construction/boot, never per call, but a second resolve
        (e.g. a route swap) must not re-pay the round trip.
        """
        raise self._not_supported(
            "live model-info fetch",
            hint="live model-info fetch is not declared; the resolution ladder never calls this",
        )
