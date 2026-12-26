"""Provider registry.

Adding a provider is two lines here + a module under
``llmkit/providers/``.

Providers are imported **lazily**: the first registry lookup
(``build_provider`` / ``PROVIDER_REGISTRY`` access) populates the
registry, not package import. This keeps ``import llmkit`` cheap and
means a broken optional provider doesn't take down the whole package
until it's actually used. Set ``LLMKIT_EAGER_PROVIDERS=1`` to import
every provider up-front (early broken-install detection).

A broken optional dependency (module exists, import fails) gets a
:class:`StubProvider` with the import error as its reason; the
remaining providers continue to populate, and a WARNING is logged so
operators know something is broken.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from typing import TYPE_CHECKING, Any

from llmkit.errors import LLMKitConfigurationError

if TYPE_CHECKING:
    from llmkit.provider import LLMProvider

# Value of LLMKIT_EAGER_PROVIDERS that selects eager population.
_EAGER_PROVIDERS_FLAG = "1"


# Provider module map. Imported (lazily) on first registry access.
# A missing module becomes a stub; a module that exists but fails to
# import is stubbed with a logged WARNING (see _populate_registry).
_REGISTRY_IMPORTS: dict[str, tuple[str, str]] = {
    "ollama": ("llmkit.providers.ollama", "OllamaProvider"),
    "anthropic": ("llmkit.providers.anthropic", "AnthropicProvider"),
    "openai": ("llmkit.providers.openai", "OpenAIProvider"),
    "openai-responses": ("llmkit.providers.openai_responses", "OpenAIResponsesProvider"),
    "vllm": ("llmkit.providers.vllm", "VllmProvider"),
    "mock": ("llmkit.providers.mock", "MockLLMProvider"),
    "gemini": ("llmkit.providers.gemini", "GeminiProvider"),
    "onnx": ("llmkit.providers.onnx", "OnnxProvider"),
}


# Public registry view for inspection / tests. Mutable by design: tests
# clear and re-populate it through the empty-registry sentinel;
# production code treats it as read-only. Populated lazily on first
# build_provider() / registry access.
PROVIDER_REGISTRY: dict[str, type["LLMProvider"]] = {}

# Guards the lazy registry population: two threads racing the first
# access must not both run the import loop (double-imports, and two
# stub classes for the same broken provider). Double-checked so the
# populated fast path stays lock-free. Reentrant: a provider module
# touching the model-data door mid-population cannot self-deadlock.
_registry_lock = threading.RLock()


def _populate_registry() -> None:
    """Populate PROVIDER_REGISTRY (idempotent; no-op if already done).

    Lazy by default: the first registry access triggers this;
    ``LLMKIT_EAGER_PROVIDERS=1`` populates at module load (early
    broken-install detection). Either way the full provider set is
    imported so ``sorted(PROVIDER_REGISTRY)`` is stable.

    Implemented providers are imported and added with their real class.
    A missing module gets a :class:`StubProvider` so the router
    resolves the prefix and fails with a useful ``NotImplementedError``
    at call time. Broken installs (module exists, import fails) are
    stubbed with a logged WARNING so the remaining providers can still
    register.
    """
    if PROVIDER_REGISTRY:
        return
    with _registry_lock:
        if PROVIDER_REGISTRY:
            return

        # Build privately and publish once: the lock-free fast path above must never
        # see a half-populated registry.
        _built: dict[str, type["LLMProvider"]] = {}
        for key, (mod_name, cls_name) in _REGISTRY_IMPORTS.items():
            # Check if the module exists first. If it exists but import
            # fails (broken install), re-raise so the error is visible.
            # If it doesn't exist, create a stub.
            spec = importlib.util.find_spec(mod_name)
            if spec is None:
                _built[key] = _make_stub_class(
                    key, reason=f"module {mod_name} not found"
                )
                continue
            try:
                mod = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name)
            except Exception as e:  # any import-time failure: warn + stub, registry keeps loading
                # Module exists but is broken (import failure, syntax
                # error, missing expected class, or a module-scope
                # failure -- a version probe, a missing optional
                # binary, a config error). Log a warning and create a
                # stub so the remaining providers can still register. A
                # single broken optional dependency should not take down
                # the entire provider registry; anything a provider
                # module can raise at import time lands here.
                _log = logging.getLogger("llmkit.providers")
                _log.warning(
                    "provider %r import failed (broken install?): %s; "
                    "remaining providers continue to register.",
                    key, e,
                )
                _built[key] = _make_stub_class(
                    key, reason=f"import failed: {e}",
                )
                continue
            else:
                _built[key] = cls
        PROVIDER_REGISTRY.update(_built)


def _make_stub_class(key: str, reason: str) -> type["LLMProvider"]:
    """Build a StubProvider subclass pre-bound to (key, reason).

    Keeps ``PROVIDER_REGISTRY`` uniform: every value is a class with
    a constructor taking ``**config`` (real providers) or nothing
    (stubs).
    """

    from llmkit.providers.stub import StubProvider

    class _BoundStub(StubProvider):
        def __init__(self, **config: Any) -> None:
            super().__init__(key=key, reason=reason)

    _BoundStub.__name__ = f"StubProvider[{key}]"
    # Class-level reason so list_providers() (which reads the class,
    # not an instance) can report why this entry is a stub. A
    # directly-constructed stub writes instance shadows only -- the
    # class slot is the registry's, never a constructor's.
    _BoundStub._reason = reason
    return _BoundStub


def build_provider(key: str, **config: Any) -> "LLMProvider":
    """Construct a provider instance by key.

    For known, implemented providers this calls the class constructor
    with ``**config``. For known-but-unimplemented providers (a registry entry
    whose module is missing, or exists but failed to import)
    this returns a stub that raises :class:`NotImplementedError`
    on every call.

    Triggers the lazy registry population on first use if the
    registry is still empty.
    """

    if not PROVIDER_REGISTRY:
        _populate_registry()
    cls = PROVIDER_REGISTRY.get(key)
    if cls is None:
        raise LLMKitConfigurationError(
            f"Unknown provider {key!r}; known: {sorted(PROVIDER_REGISTRY)}"
        )
    # Stubs accept no config; real providers do.
    from llmkit.capabilities import capabilities_of

    if capabilities_of(cls).stub:
        return cls()
    return cls(**config)


def list_providers() -> list[dict[str, Any]]:
    """Registry snapshot for inspection and tooling.

    Returns a sorted list of ``{"key": str, "is_stub": bool,
    "reason": str | None}`` entries. Triggers the lazy registry
    population on first use. The CLI's ``providers`` command (and
    the REPL ``/providers``) consume this instead of reaching into
    ``PROVIDER_REGISTRY`` -- consumers get a stable, structured view
    without depending on registry internals.
    """
    from llmkit.capabilities import capabilities_of

    if not PROVIDER_REGISTRY:
        _populate_registry()
    entries: list[dict[str, Any]] = []
    for key in sorted(PROVIDER_REGISTRY):
        cls = PROVIDER_REGISTRY[key]
        is_stub = capabilities_of(cls).stub
        reason = getattr(cls, "_reason", None) if is_stub else None
        entries.append({"key": key, "is_stub": is_stub, "reason": reason})
    return entries


# Lazy by default. Populate eagerly only when the env var is set
# (early broken-install detection); otherwise the first
# build_provider()/registry access triggers _populate_registry().
if os.getenv("LLMKIT_EAGER_PROVIDERS") == _EAGER_PROVIDERS_FLAG:
    _populate_registry()


__all__ = [
    "PROVIDER_REGISTRY",
    "build_provider",
    "list_providers",
    "LLMKitConfigurationError",
]
