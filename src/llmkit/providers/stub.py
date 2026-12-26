"""Stub provider for registry entries that exist but are not yet
implemented. Stubs are auto-created for missing modules and broken
imports (spec 060).

Every call raises :class:`llmkit.errors.LLMKitUnavailableError` naming
the provider and the reason it is stubbed (missing module / broken
import). Raised as both an ``LLMKitError`` (the documented
catch-the-base contract) and a ``NotImplementedError`` ("not
implemented yet", the pin face).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, AsyncGenerator, Generator, NoReturn
from llmkit.errors import LLMKitUnavailableError
from llmkit.provider import LLMProvider
from llmkit.capabilities import ProviderCapabilities
from llmkit.types import ChatResponse

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo
    from llmkit.types import StreamChunk


class StubProvider(LLMProvider):
    """Placeholder that fails fast with a helpful message.

    Used so the router can resolve any registered-but-unimplemented
    provider key to a known entry (no ``ValueError("Unknown
    provider")``) and then fail with a useful error at call time,
    not at import time.
    """

    capabilities = ProviderCapabilities(stub=True)

    # The stub-reason fact has two reading faces with one law: the
    # class attribute is the registry-level fact the registry
    # (list_providers) reads pre-instantiation via
    # ``getattr(cls, "_reason")`` -- _BoundStub (providers/__init__.py)
    # pre-binds its reason on the subclass's class slot at build time,
    # the ONE class-slot writer in the codebase. Direct construction
    # writes an instance shadow so >1 directly-constructed stub
    # coexists without clobbering each other (or the registry's
    # pre-bound fact) -- instance shadows and the registry read
    # cannot race.
    # The plain annotation is load-bearing: __init__ writes the
    # instance shadow, and a ClassVar annotation would refuse it.
    _reason: str = ""
    def __init__(self, key: str, reason: str = "") -> None:
        # Assign provider_key BEFORE super().__init__(): the base
        # constructor requires a non-empty key (it raises
        # LLMKitConfigurationError otherwise), so the stub must
        # establish its key first.
        self.provider_key = key
        # Call super().__init__() so the stub has _transport, _lock,
        # and _log like every other provider. The stub never makes HTTP
        # calls, but having the infrastructure prevents AttributeError if
        # any code path touches these attributes.
        super().__init__()
        # The instance shadow only: registry readers read the pre-bound
        # class fact; a parallel build must not race the shared slot.
        self._reason = reason

    def _unavailable(self, method: str) -> NoReturn:
        suffix = f" ({self._reason})" if self._reason else ""
        raise LLMKitUnavailableError(
            f"Provider {self.provider_key!r} is registered but not yet "
            f"implemented in this version of llmkit; {method}() is "
            f"unavailable{suffix}"
        )

    def complete(self, *args: Any, **kwargs: Any) -> ChatResponse:
        self._unavailable("complete")

    def complete_stream(self, *args: Any, **kwargs: Any) -> Generator["StreamChunk", None, None]:
        # Generator body (base-ABC law: pre-stream errors surface on
        # the first next(), never at the call) -- the unreachable
        # yield defers the NotImplementedError to iteration, matching
        # the async twin. Still NotImplementedError vs the base's
        # LLMKitNotSupportedError: "not implemented yet", not
        # "capability absent".
        self._unavailable("complete_stream")
        yield

    def embed(self, *args: Any, **kwargs: Any) -> list[list[float]]:
        self._unavailable("embed")

    def list_models(self) -> list[str]:
        self._unavailable("list_models")

    def list_models_full(self) -> list["ModelInfo"]:
        # Same rationale as complete_stream.
        self._unavailable("list_models_full")

    # Async surface: without these, async calls hit the ABC defaults
    # and raise LLMKitNotSupportedError ("doesn't support"), flipping the
    # error taxonomy between sync and async for the same provider.
    # These match the sync overrides exactly.
    async def acomplete(self, *args: Any, **kwargs: Any) -> ChatResponse:
        self._unavailable("acomplete")

    async def acomplete_stream(self, *args: Any, **kwargs: Any) -> "AsyncGenerator[StreamChunk, None]":
        # Unreachable yield makes this an async generator (ABC
        # pattern) so the override matches the base signature.
        self._unavailable("acomplete_stream")
        yield

    async def aembed(self, *args: Any, **kwargs: Any) -> list[list[float]]:
        self._unavailable("aembed")

    def embed_images(self, *args: Any, **kwargs: Any) -> list[list[float]]:
        self._unavailable("embed_images")

    async def aembed_images(self, *args: Any, **kwargs: Any) -> list[list[float]]:
        self._unavailable("aembed_images")

    def transcribe(self, *args: Any, **kwargs: Any) -> Any:
        self._unavailable("transcribe")

    async def atranscribe(self, *args: Any, **kwargs: Any) -> Any:
        self._unavailable("atranscribe")

    def speak(self, *args: Any, **kwargs: Any) -> Any:
        self._unavailable("speak")

    async def aspeak(self, *args: Any, **kwargs: Any) -> Any:
        self._unavailable("aspeak")

    # The unavailable face covers the calls the mixin surface can
    # reach: fetch_model_info (the resolution ladder's live hook) is a
    # mixin face with no typed default on a stub. Opt-in capability
    # tiers (exact_tokens, generate_image) ride the ABC defaults on
    # purpose: NotSupported = capability absent (the stub doctrine vs
    # Unavailable = not-implemented-yet), pinned by their own test
    # homes.

    def fetch_model_info(self, model_id: str) -> "ModelInfo | None":
        self._unavailable("fetch_model_info")
