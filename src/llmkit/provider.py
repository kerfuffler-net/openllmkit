"""Provider abstract base class and canonical response type.

The ABC composes its shared machinery from companion homes: error
mapping (``llmkit.provider_errors``) and the model cache/listing
face (``llmkit.provider_models``). The overridable template seams
and the contract faces stay here -- this module remains the one
home the concrete providers name when they subclass ``LLMProvider``.
"""
from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, AsyncGenerator, Callable, Generator, NoReturn, TYPE_CHECKING, TypeVar

from llmkit import orchestration
from llmkit.diagnostics import logger
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)
from llmkit.capabilities import ProviderCapabilities
from llmkit.constants import (
    AUDIO_GENERATION_CAPABILITY,
    EMBED_CAPABILITY,
    EMBED_IMAGES_CAPABILITY,
    IMAGE_GENERATION_CAPABILITY,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
)
from llmkit.provider_errors import ProviderErrorMapping
from llmkit.provider_models import ProviderModelListing
import llmkit.provider_errors as _provider_errors
from llmkit.security import _refuse_cleartext
from llmkit.transport import DEFAULT_TIMEOUT_S, ProviderTransport

# The error-body byte cap's import face: the alias's one home is
# provider_errors (beside the bounded parse it serves); the module
# attribute binds here so every historical importer stays byte-stable.
_RESPONSE_BODY_MAX_BYTES = _provider_errors._RESPONSE_BODY_MAX_BYTES

# The response types live in llmkit.types and the billing-detection algorithm in
# llmkit.provider_billing; this module imports only what the base class itself uses.
from llmkit.types import (
    ChatResponse,
    ResponseSchema,
    StreamChunk,
    SynthesisResult,
    Tool,
    ToolChoice,
    TranscriptionResult,
)

if TYPE_CHECKING:
    import httpx
    from llmkit.messages import Message
    from llmkit.model_info import ModelInfo
    from llmkit.request import CompletionRequest

# Return-type parameter for the non-streaming template methods
# (_do_complete / _do_acomplete / _do_embed / _do_aembed). Binds the
# declared return type of the provider's parse_response callback so a
# provider that returns the wrong type is visible to mypy (a
# ``cast("object", ...)`` type-ignore would erase the return type
# entirely).
T = TypeVar("T")

# Capability + hint constants shared by the sync and async LLMKitNotSupportedError
# default bodies (one source: the async twins read the same strings; where
# the original async capability differed, it is the sync string with the
# "async " prefix).
_EMBED_IMAGES_HINT = "use a provider that supports image embeddings"
_TRANSCRIBE_HINT = "use a provider that supports transcription"
_SPEAK_HINT = "use a provider that supports speech synthesis"
_IMAGE_HINT = "use a provider whose models declare the image_output capability"
_AUDIO_HINT = "use a provider whose models declare the audio_output capability"
# The capability names ride llmkit.constants' capability vocabulary
# (imported above); the hint paragraphs are error-facing copy local
# to this ABC.

def _apply_include_reasoning(
    resp: "ChatResponse",
    include_reasoning: bool | None,
) -> "ChatResponse":
    """The canonical post-processing strip, ONE home for every
    provider's complete/acomplete pair: ``include_reasoning is
    False`` asks for the reasoning text to be withheld from the
    final surface -- a response that nonetheless carries reasoning
    text (a provider default, a row default) has it stripped.

    Returns a NEW response (``dataclasses.replace``) with the
    reasoning face removed -- the caller must rebind; shared
    references keep their own reasoning text untouched.
    """
    if include_reasoning is False and resp.reasoning is not None:
        return replace(resp, reasoning=None)
    return resp


class LLMProvider(
    ProviderErrorMapping,
    ProviderModelListing,
    ABC,
):
    """Contract every concrete provider implements.
    Core capability: ``complete``. Optional capabilities (providers not
    implementing one raise
    :class:`llmkit.errors.LLMKitNotSupportedError` from the abstract
    method override): ``embed``, ``embed_images``, ``complete_stream``,
    ``exact_tokens``, ``speak``, ``transcribe``, ``generate_image``,
    ``generate_audio`` --
    each with its async twin (``exact_tokens`` is the one exception:
    every shipped mechanism is a sync call, so there is no
    ``aexact_tokens``). Model listing (``list_models``, ``list_models_full``,
    ``fetch_model_info``) rides every concrete provider.

    Shared infrastructure lives on composed objects: each concrete
    provider calls ``super().__init__(...)`` as the first line of its
    own ``__init__``, then does provider-specific config (API key
    resolution, base URL, etc.) and finally calls the deferred
    ``_init_client()`` (validate-then-allocate). The base provides:

    - ``self._transport`` (:class:`llmkit.transport.ProviderTransport`)
      -- owns the httpx Client/AsyncClient pair and the raw wire ops
      (see that module).
    - ``self._models_full_cache`` -- transport-level memoization of
      the live listing (the client owns the resolved-row cache).
    - ``self._cache_lock`` (``threading.Lock``) -- guards the live
      listing cache (``self._models_full_cache``).
    - ``self._listing_lock`` (``threading.Lock``) -- serializes the
      listing BUILD (held across the network round trips); cache
      reads and writes stay on ``_cache_lock``.
    - ``self._log`` -- child logger from ``llmkit.diagnostics``.
    - Error mapping: ``_http_error`` (overridable for provider
      specifics like OpenAI's LLMKitQuotaError).
    - ``close``/``aclose``: delegate to the transport (each closes
      only its own client).
    """

    provider_key: str = ""  # set by subclasses, e.g. "ollama"

    #: What this provider declares it supports (one frozen object, not a flag per knob).
    #: The base default is conservative: everything off. A provider overrides it with its own
    #: ``ProviderCapabilities(...)``. A bare object with no declaration reads as this default
    #: (see :func:`capabilities_of`); the client refuses a knob that was never declared.
    capabilities: ProviderCapabilities = ProviderCapabilities()

    def __init__(self, *, timeout: float = DEFAULT_TIMEOUT_S, stream_timeout: float = 900.0,
                 stream_connect_timeout: float = 5.0) -> None:
        """Shared init for all providers.

        Creates the transport + catalog objects, the lock, and the
        child logger. Each provider's ``__init__`` should call
        ``super().__init__(timeout=timeout, stream_timeout=
        stream_timeout, stream_connect_timeout=
        stream_connect_timeout)`` as its first line, then do
        provider-specific config and finally the deferred
        ``_init_client()``.

        Args:
            timeout: total request timeout in seconds (connection +
                response). Default 300.
            stream_timeout: per-event read gap timeout for streaming
                in seconds. Default 900: a safety
                net sized above Anthropic's documented 5-10 minute
                legitimate tool-use pauses. A stalled stream raises
                ``LLMKitStreamTimeoutError`` (the partial_text rules
                apply); first-chunk timeouts ride the normal retry
                loop, mid-stream timeouts are not retried.
            stream_connect_timeout: connection-establishment timeout
                for streaming in seconds. Default 5.0.

        Every knob accepts ``None`` = unset (a designed face: the
        transport default applies) and refuses zero, negative,
        non-finite, or bool with ``LLMKitConfigurationError``.
        """
        # provider_key is required. An empty key silently routes
        # logs to ``llmkit.unknown`` and makes error messages
        # unreadable. Concrete providers set the class attribute
        # ``provider_key`` before calling super().__init__(); a
        # provider that doesn't is a bug, so fail loudly here.
        if not self.provider_key:
            raise LLMKitConfigurationError(
                f"{type(self).__name__} must set a non-empty "
                "provider_key class attribute (e.g. 'ollama'). "
                "An empty provider_key silently mis-routes logs and "
                "error messages."
            )

        # Timeout knobs face the wire: typed here (a malformed value is a
        # confusing transport error deep in a request); None = unset.
        for _knob, _value in (("timeout", timeout), ("stream_timeout", stream_timeout),
                              ("stream_connect_timeout", stream_connect_timeout)):
            if _value is None:
                continue
            if isinstance(_value, bool) or not isinstance(_value, (int, float)) \
                    or not math.isfinite(_value) or _value <= 0:
                raise LLMKitConfigurationError(f"{_knob} must be positive finite seconds (or None), got {_value!r}")

        # Validate before allocating: the base class allocates
        # nothing; the subclass validates its config in its own
        # __init__ body (API key lookup, base URL, etc.) and only
        # then calls the deferred ``_init_client()`` to create the
        # transport -- allocating first and validating later would
        # leak the already-open connection pool on a validation
        # failure. (The async client stays lazy: created only on
        # first use.)
        self.timeout = timeout
        self.stream_timeout = stream_timeout
        self.stream_connect_timeout = stream_connect_timeout
        self._lock = threading.Lock()
        # The generic shared lock: subclass state the narrow locks do
        # not own (in-flight maps, capability caches, model-info fetch
        # single-flight) reads and writes under it. The two narrow
        # locks below own their own duties; never hold two at once
        # (a nested acquisition risks a lock-order inversion).
        self._log = logger.getChild(self.provider_key)
        # The transport owns the httpx Client/AsyncClient pair and the
        # raw wire ops. It holds a back-reference
        # to this provider for provider_key, logging, and the timeout
        # knobs at client-creation time.
        self._transport = ProviderTransport(self)
        # Transport-level memoization of the live listing.
        self._models_full_cache: "list[ModelInfo] | None" = None
        self._cache_lock = threading.Lock()
        # The listing BUILD lock: the build's double-check holds it
        # across the whole network listing -- an HTTP stall there
        # must not block other machinery on ``self._lock`` (the
        # cache-read helper internally takes ``_cache_lock``, so
        # neither of those can ride the build).
        self._listing_lock = threading.Lock()

    def _init_client(self, *, client: "httpx.Client | None" = None) -> None:
        """Create (or adopt) the sync HTTP client.

        Thin delegation to :meth:`llmkit.transport.ProviderTransport.
        init_client`: the subclass calls this at the end of its
        ``__init__`` (validate-then-allocate). Kept as a
        provider method so subclass call sites read as provider behavior;
        the exactly-once enforcement lives on the transport.

        The credentialed-call transport law applies here, at the
        allocation seam: every wire provider's ``__init__`` ends past
        its ``base_url``/``api_key`` resolution and opens no connection
        before this face, so no provider can forget the refusal; the
        guard's logic stays one-homed in :mod:`llmkit.security`, and
        the client seam's audit re-derives the same verdict for
        instances swapped past the constructors.
        """
        # The checked contract: a wire provider resolves ``base_url``
        # before this face. A credential is a non-empty string api_key;
        # a credentialed provider whose endpoint is not on the
        # recognized base_url is refused typed: the guard cannot verify
        # a credentialed call whose endpoint it cannot read. A provider
        # whose api_key is absent or not a string carries no recognized
        # credential and passes.
        api_key = getattr(self, "api_key", None)
        base_url = getattr(self, "base_url", None)
        if isinstance(base_url, str) and base_url:
            _refuse_cleartext(
                base_url,
                api_key,
                allow_insecure_http=getattr(self, "allow_insecure_http", False),
            )
        elif isinstance(api_key, str) and api_key:
            raise LLMKitConfigurationError(
                f"{type(self).__name__}: carries an api_key but no "
                "recognized base_url; the transport guard cannot verify "
                "a credentialed endpoint that is not on the recognized "
                "attribute. Resolve base_url before _init_client."
            )
        self._transport.init_client(client=client)

    @abstractmethod
    def complete(self, request: "CompletionRequest") -> ChatResponse:
        """Run a chat completion against the provider.

        ``tools``: optional :class:`Tool` list; calls come back in
        ``ChatResponse.tool_calls``. Streaming with tools is
        provider-by-provider: ``complete_stream`` carries the support
        set (anthropic/openai/ollama; the base default refuses tools
        while streaming). ``format_schema``:
        :class:`ResponseSchema` (canonical) or dict (legacy
        magic-key form, deprecated). ``seed``/``stop``:
        deterministic sampling / stop sequences. ``tool_choice``:
        :class:`ToolChoice` instance, "auto"/"none"/"required", or a
        provider-native dict sent verbatim.
        """

    def _not_supported(self, capability: str, hint: str = "") -> LLMKitNotSupportedError:
        """Build this provider's :class:`LLMKitNotSupportedError` (one shared
        home for the default bodies' raises: ``embed``, ``embed_images``,
        ``transcribe`` and their async twins read one message shape
        instead of hand-writing the constructor at each site)."""
        return LLMKitNotSupportedError(
            provider=self.provider_key,
            capability=capability,
            hint=hint,
        )

    def _reject_unknown_kwargs(self, unused: dict[str, Any]) -> None:
        """The kwargs-validation law's ONE home (spec 094): an unknown
        constructor kwarg is a typo or an obsolete param -- it fails at
        construction with TypeError, never at first call. Providers call
        this from their ``__init__`` with the ``**_unused`` dict bound in
        the signature. The message (class name + sorted keys) is
        byte-stable across providers, so per-provider pins hold.

        Raises:
            TypeError: with the offending kwarg names, sorted.
        """
        if unused:
            raise TypeError(
                f"{self.__class__.__name__} got unexpected keyword argument(s): "
                f"{', '.join(sorted(unused))}"
            )

    def _refuse_streaming(
        self,
        *,
        options: dict[str, Any] | None,
        tools: list[Tool] | None,
        capability: str,
        complete_name: str,
    ) -> NoReturn:
        """The streaming refusal shared by ``complete_stream`` and
        ``acomplete_stream`` (the sync/async default pair, one home).

        Always raises: with tools (options-borne or explicit) the
        refusal names the non-streaming fallback; without tools the
        plain not-supported refusal fires. The pair differs only in
        the ``capability`` ("streaming" vs "async streaming") and the
        ``complete_name`` fallback ("complete()" vs "acomplete()").
        Called from inside the generator bodies, so
        the raise stays lazy (first ``next()`` / ``__anext__``).
        """
        if options is not None and not isinstance(options, dict):
            # A malformed options value is per-call input
            # validation (the caller's own request face), not a
            # provider capability gap: isinstance (not truthiness)
            # reads the non-dict face, and the raise stays
            # LLMKitRequestError (the caller-input taxonomy).
            raise LLMKitRequestError(
                f"{capability}: options must be a dict or None; got "
                f"{type(options).__name__}"
            )
        if (options and "tools" in options) or tools:
            raise self._not_supported(
                f"{capability} with tools",
                (
                    f"this provider does not implement {capability} "
                    f"with tools; try {complete_name} for tool calls, or "
                    "switch to anthropic/<model> or openai/<model>"
                ),
            )
        raise self._not_supported(capability)

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Stream a chat completion. Default: not supported.

        Providers with a streaming endpoint override this. This
        method is a generator: nothing runs before the first
        ``next()``, so pre-stream errors (validation, auth, quota,
        4xx/5xx, network) surface on the first iteration, never
        earlier at the call site -- and validation
        runs before the payload build inside the generator,
        so bad input raises the typed request error before any
        conversion can crash. Mid-stream errors raise from the
        iterator. Streaming with tools: anthropic/openai/ollama
        support it; the base default raises ``LLMKitNotSupportedError``
        for tools.
        """
        options = request.options
        tools = request.tools
        self._refuse_streaming(
            options=options,
            tools=tools,
            capability="streaming",
            complete_name="complete()",
        )
        # The trailing yield keeps the Generator annotation honest:
        # the raise fires lazily on first next() (async mirrors it).
        yield  # pragma: no cover -- unreachable; makes this a generator

    def embed(
        self, model: str, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        """Get embedding vectors for a batch of texts.

        Default implementation raises :class:`LLMKitNotSupportedError`.
        Providers that support embeddings override.
        """
        raise self._not_supported(
            EMBED_CAPABILITY,
            "use a provider that supports embeddings (ollama, openai)",
        )

    def embed_images(
        self, model: str, images: list[bytes]
    ) -> list[list[float]]:
        """Embed raw image bytes into unit-normalized vectors.

        Default implementation raises :class:`LLMKitNotSupportedError`.
        Providers that support LOCAL image embeddings override.
        """
        raise self._not_supported(
            EMBED_IMAGES_CAPABILITY, _EMBED_IMAGES_HINT
        )

    async def aembed_images(
        self, model: str, images: list[bytes]
    ) -> list[list[float]]:
        """Async twin of :meth:`embed_images`. Default raises :class:`LLMKitNotSupportedError`."""
        raise self._not_supported(
            EMBED_IMAGES_CAPABILITY, _EMBED_IMAGES_HINT
        )

    def exact_tokens(self, text: str, model: str | None = None) -> int:
        """Exact token count for ``text`` under the provider's tokenizer.

        The OPT-IN exact tier: implemented ONLY where a
        real mechanism exists -- a local tokenizer (OpenAI via
        tiktoken), a provider endpoint (Anthropic's count_tokens
        API, vLLM's POST /tokenize route), or a loaded server
        model (Ollama). ``model`` names the
        specific model id where the mechanism needs it. The default
        raises :class:`LLMKitNotSupportedError`; there is no silent
        approximate path. For the universal offline estimate use
        :func:`llmkit.density.estimate_tokens`.
        """
        raise self._not_supported(
            "exact_tokens",
            hint=(
                "this provider exposes no token-counting mechanism; "
                "use llmkit.density.estimate_tokens for an offline estimate"
            ),
        )

    def transcribe(
        self, model: str, audio: "bytes | list[bytes]", *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Transcribe audio bytes to text. Default: not supported.

        Providers that support LOCAL transcription override.
        ``options`` is provider-defined; the onnx surface
        accepts ``language``.
        """
        raise self._not_supported(
            TRANSCRIBE_CAPABILITY, _TRANSCRIBE_HINT
        )

    async def atranscribe(
        self, model: str, audio: "bytes | list[bytes]", *,
        options: dict[str, Any] | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Async transcription. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError (same doctrine as aembed).
        """
        raise self._not_supported(
            f"async {TRANSCRIBE_CAPABILITY}", _TRANSCRIBE_HINT
        )

    def speak(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> "SynthesisResult":
        """Synthesize text to WAV audio bytes. Default: not supported.

        Providers that support LOCAL speech synthesis override.
        ``options`` is provider-defined; the onnx surface
        accepts ``speed``, ``volume``, ``sentence_pause_s``,
        ``comma_pause_s``.
        """
        raise self._not_supported(
            SPEAK_CAPABILITY, _SPEAK_HINT
        )

    def generate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> "ChatResponse":
        """Generate an image and return it as the completion's media.

        The wire is a completion: the answer carries media blocks on
        ``ChatResponse.media`` beside any prose the model wrote.
        Default: not supported -- the model row must declare
        ``image_output`` (the engine gate refuses before any wire
        call). Providers with generation-capable models override.
        ``input`` present means the edit face: the engine hands the
        resolved image bytes and their sniffed media type (a
        provider never re-sniffs); ``None``/``None`` is the pure
        generation face.
        """
        raise self._not_supported(
            IMAGE_GENERATION_CAPABILITY, _IMAGE_HINT
        )

    async def agenerate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> "ChatResponse":
        """Async image generation. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError (same doctrine as aembed).
        The ``input``/``input_mime`` pair is the edit face (the sync
        twin's law); ``None``/``None`` is the generation face.
        """
        raise self._not_supported(
            f"async {IMAGE_GENERATION_CAPABILITY}", _IMAGE_HINT
        )

    async def aspeak(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> "SynthesisResult":
        """Async speech synthesis. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError (same doctrine as aembed).
        Providers that support LOCAL speech synthesis override.
        """
        raise self._not_supported(
            f"async {SPEAK_CAPABILITY}", _SPEAK_HINT
        )

    def generate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> "ChatResponse":
        """Generate music/audio and return it as the completion's media.

        The music-generation door (the audio_output capability): the
        wire is a completion whose response carries one media block
        on ``ChatResponse.media``. Distinct task, distinct door from
        voice synthesis (``speak``/``SynthesisResult``). Default: not
        supported -- the model row must declare ``audio_output`` (the
        engine gate refuses before any wire call). Providers with
        music-capable models override.
        """
        raise self._not_supported(
            AUDIO_GENERATION_CAPABILITY, _AUDIO_HINT
        )

    async def agenerate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> "ChatResponse":
        """Async audio generation. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError (same doctrine as aembed).
        """
        raise self._not_supported(
            f"async {AUDIO_GENERATION_CAPABILITY}", _AUDIO_HINT
        )

    # -------------------------------------------------------------------
    # Async methods
    # -------------------------------------------------------------------
    #
    # Declared on the ABC so calling it on a sync-only provider raises
    # the typed not-supported error instead of AttributeError. The
    # default implementations raise LLMKitNotSupportedError, matching the
    # complete_stream/embed pattern. Providers that support async
    # override these.

    async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
        """Async chat completion. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError. Providers that support
        async override this.
        """
        raise self._not_supported("async complete")

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async streaming completion. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError. This default is an ASYNC
        generator (the trailing ``yield`` makes it one): the raises
        fire on first ``__anext__``, exactly like the sync default --
        a plain coroutine would hand the client's ``__anext__``/
        ``aclose`` path a coroutine object instead of an async
        generator.
        """
        options = request.options
        tools = request.tools
        self._refuse_streaming(
            options=options,
            tools=tools,
            capability="async streaming",
            complete_name="acomplete()",
        )
        yield  # pragma: no cover -- unreachable; makes this an async generator

    async def aembed(
        self, model: str, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        """Async embeddings. Default: not supported.

        Declared on the ABC so ``AsyncLLMClient`` can call it on any
        provider without an AttributeError. Providers that support
        async embeddings override this.
        """
        raise self._not_supported("async embeddings")

    # -------------------------------------------------------------------
    # Transport delegation
    #
    # The raw wire ops, JSON parsing, the sync bridge, and client
    # lifecycle live on llmkit.transport.ProviderTransport (one home,
    # no shims). The ABC keeps only a thin ``_init_client`` hook so
    # subclass constructors read as provider behavior; everything
    # else calls ``self._transport.*`` directly at each call site.
    # -------------------------------------------------------------------

    # -------------------------------------------------------------------
    # Non-streaming template methods. The orchestration lives
    # in llmkit.orchestration (one home); these are the overridable
    # seams that inject the transport: async callers pass
    # ``transport.apost``, sync callers bridge via
    # ``transport.run_sync`` + ``transport.sync_post_coro`` (never
    # allocating an AsyncClient -- never allocate an AsyncClient
    # just to bridge a sync call).
    # -------------------------------------------------------------------

    async def _aop_complete(
        self,
        model: str,
        messages: list["Message"],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        post: Callable[..., Any],
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        reasoning: str | dict[str, Any] | None = None,
        output_cap: int | None = None,
        model_info: "ModelInfo | None" = None,
        pre_flight: Callable[..., Any] | None = None,
    ) -> T:
        """Single (async) source of truth for a non-streaming completion.

        ``post`` is an async callable taking ``(url, **kwargs)`` and returning
        an ``httpx.Response`` -- ``transport.apost`` for async callers, or a
        coroutine wrapper around ``transport.post`` for the sync bridge. ``T``
        binds the return type of ``parse_response`` so a wrong-typed provider
        parse is visible to mypy.
        """
        return await orchestration.aop_complete(
            self, model, messages,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            post=post,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
            pre_flight=pre_flight,
        )

    def _do_complete(
        self,
        model: str,
        messages: list["Message"],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        reasoning: str | dict[str, Any] | None = None,
        output_cap: int | None = None,
        model_info: "ModelInfo | None" = None,
        pre_flight: Callable[..., Any] | None = None,
    ) -> T:
        """Sync completion: bridges to the single async orchestrator.

        Runs ``_aop_complete`` via the transport's ``run_sync`` bridge (the
        calling thread's cached Runner), injecting the sync ``post``
        transport (so no async httpx client is allocated).
        """
        return self._transport.run_sync(
            self._aop_complete(
                model, messages,
                url=url,
                headers=headers,
                build_payload=build_payload,
                parse_response=parse_response,
                post=self._transport.sync_post_coro,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                reasoning=reasoning,
                output_cap=output_cap,
                model_info=model_info,
                pre_flight=pre_flight,
            ),
        )

    async def _do_acomplete(
        self,
        model: str,
        messages: list["Message"],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        reasoning: str | dict[str, Any] | None = None,
        output_cap: int | None = None,
        model_info: "ModelInfo | None" = None,
        pre_flight: Callable[..., Any] | None = None,
    ) -> T:
        """Async completion: awaits the single orchestrator with ``_apost``."""
        return await self._aop_complete(
            model, messages,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            post=self._transport.apost,
            options=options,
            format_schema=format_schema,
            tools=tools,
            tool_choice=tool_choice,
            seed=seed,
            stop=stop,
            reasoning=reasoning,
            output_cap=output_cap,
            model_info=model_info,
            pre_flight=pre_flight,
        )

    async def _aop_embed(
        self,
        model: str,
        texts: list[str],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        post: Callable[..., Any],
        input_type: str | None = None,
    ) -> T:
        """Single (async) source of truth for a non-streaming embed.

        ``post`` is an async callable ``(url, **kwargs) -> httpx.Response``
        (``transport.apost`` async, a ``transport.post`` wrapper for the sync bridge).

        ``input_type`` forwards: the orchestrator's no-template-rider
        refusal is the one caller-facing guard, so a value dropped at
        this seam would resurrect the silent drop the law forbids.
        """
        return await orchestration.aop_embed(
            self, model, texts,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            post=post,
            input_type=input_type,
        )

    # Public provider seams: the orchestrator reaches the provider's
    # typed error builder and JSON parse as API, not another class's
    # private members (the ABC owns the reach contract).
    def http_error(
        self, resp: Any, *, context: dict[str, Any] | None = None
    ) -> "LLMKitError":
        """The provider's typed HTTP-error builder (the public seam)."""
        return self._http_error(resp, context=context)

    def parse_json(self, resp: Any) -> dict[str, Any]:
        """Parse one response body as JSON (the public seam)."""
        return self._transport.parse_json(resp)


    def _do_embed(
        self,
        model: str,
        texts: list[str],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        input_type: str | None = None,
    ) -> T:
        """Sync embed: bridges to the single async orchestrator via the
        ``_run_sync`` bridge, injecting the sync ``transport.post``.

        ``input_type`` threads through: the orchestrator refuses a
        caller-supplied value under the no-template-rider law (no
        template payload supplier threads it), so the capability's
        advertised hint surfaces instead of a silent drop.
        """
        return self._transport.run_sync(
            self._aop_embed(
                model, texts,
                url=url,
                headers=headers,
                build_payload=build_payload,
                parse_response=parse_response,
                post=self._transport.sync_post_coro,
                input_type=input_type,
            ),
        )

    async def _do_aembed(
        self,
        model: str,
        texts: list[str],
        *,
        url: str,
        headers: dict[str, Any],
        build_payload: Callable[..., Any],
        parse_response: Callable[..., T],
        input_type: str | None = None,
    ) -> T:
        """Async embed: awaits the single orchestrator with ``_apost``.

        ``input_type`` threads through -- the sync twin's docstring
        states the no-template-rider law; it covers this face too.
        """
        return await self._aop_embed(
            model, texts,
            url=url,
            headers=headers,
            build_payload=build_payload,
            parse_response=parse_response,
            post=self._transport.apost,
            input_type=input_type,
        )

    # -------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------

    def held_async_resources(self) -> list["httpx.AsyncClient"]:
        """The provider's async-resource DECLARATION:
        the async resources this provider currently holds that a
        SYNC ``close()`` cannot release. The base implementation
        reports the transport's async client when one has been
        created -- a NON-ALLOCATING read (sync-only usage never
        created one, so it declares an empty list). A provider that
        owns additional async resources overrides this; the client's
        leak check consumes ONLY this declaration (no private-shape
        sniffing).
        """
        ac = self._transport.held_async_client()
        return [ac] if ac is not None else []

    def close(self) -> None:
        """Close the sync HTTP client (delegates to the transport; each
        of close/aclose closes only its own client)."""
        self._transport.close()

    async def aclose(self) -> None:
        """Close the async HTTP client if one was created (delegates to
        the transport; no-op for sync-only usage)."""
        await self._transport.aclose()
