"""LLMClient and AsyncLLMClient: the public faces over
``provider/model`` strings, assembled on ``llmkit.client.base``.

Per-operation methods are thin adapters: build the frozen op, hand it
to ``llmkit.client_engine`` (the one orchestration home -- validate,
resolve, retry/backoff, the provider call, usage recording; the
engines' retry policy is ``llmkit.retry`` and the configuration
surface is ``llmkit.client_config``, imported by ``base``). State and
lifecycle (the provider cache, the model-info ladder, record_usage's
intentional sync/async split, swap/invalidate/close) live in the base
module's mixins, composed here (SyncIOMixin, AsyncIOMixin over the
shared ``ClientMixin``). ``AsyncLLMClient`` additionally carries its
lifecycle teardown in this module: ``close`` refuses a live async
client, ``aclose`` joins it; the sync and async teardown spellings are
deliberately kept distinct.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, AsyncIterator, Iterator, Any

from llmkit.client_engine import (
    _CompleteOp,
    _EmbedImagesOp,
    _EmbedOp,
    _TranscribeOp,
    _execute_complete_async,
    _execute_complete_stream_async,
    _execute_complete_stream_sync,
    _execute_complete_sync,
    _execute_embed_async,
    _execute_embed_images_async,
    _execute_embed_images_sync,
    _execute_embed_sync,
    _execute_speak_async,
    _execute_speak_sync,
    _execute_transcribe_async,
    _execute_transcribe_sync,
    _SpeakOp,
)
from llmkit.errors import LLMKitLifecycleError
from llmkit.types import ChatResponse, StreamChunk
from llmkit.client.base import AsyncIOMixin, SyncIOMixin, provider_has_live_async_client, split_model

if TYPE_CHECKING:
    from llmkit.messages import Message
    from llmkit.provider import LLMProvider
    from llmkit.types import (
        ResponseSchema, Tool, ToolChoice, SynthesisResult,
        TranscriptionResult,
    )


class LLMClient(SyncIOMixin):
    """Synchronous client. Routes calls to the right provider.

    Construct one per process and reuse. Provider instances are lazily
    built on first use and cached on the client.

    Thread safety:

    - ``complete()``, ``complete_stream()``, ``embed()``,
      ``list_models()``, ``list_models_full()``, ``ping()`` are
      safe to call concurrently from multiple threads on the
      same ``LLMClient`` instance.
    - ``embed_images()``, ``transcribe()``, and ``speak()`` resolve
      through the same client machinery as ``embed()``; the local
      routes are deterministic, retry-free, and usage-free, and
      add no client-side lock beyond that machinery -- the
      execution's own concurrency face is the onnx provider's.

    Example::

        client = LLMClient()  # uses env vars
        resp = client.complete(
            [Message(Role.USER, "Hello")],
            model="anthropic/claude-opus-4-20250514",
        )
        print(resp.text)
    """

    def complete(
        self,
        messages: list["Message"],
        *,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        reasoning: str | dict[str, Any] | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,
    ) -> ChatResponse:
        """Run a single chat completion with retry/backoff.

        ``model`` is a ``"provider/model"`` string (``None`` = client
        default); ``tools/tool_choice/seed/stop`` pass through to the
        provider; ``retries/retry_budget/retry_backoff`` override the
        client defaults per call. Usage (and cost, when cost tracking
        is on) is recorded on the client. Non-retryable
        errors (auth, quota, 4xx, value/type) propagate immediately;
        retryable ones after the budget/count is exhausted.
        """
        return _execute_complete_sync(
            self,
            _CompleteOp(
                model=model,
                messages=messages,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
                reasoning=reasoning,
                include_reasoning=include_reasoning,
                structured_output=structured_output,
            ),
        )

    def complete_stream(
        self,
        messages: list["Message"],
        *,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        reasoning: str | dict[str, Any] | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream a chat completion; yields incremental text deltas.

        Full design is in the repository docs. Usage is recorded
        after the stream completes; pre-stream errors raise from the
        call, mid-stream errors from the iterator (most wrap
        in ``LLMKitStreamError`` with ``partial_text``; Auth/RateLimit/
        NotSupported/Quota pass through unwrapped). The retry kwargs
        mirror complete()'s per-call overrides.
        """
        return _execute_complete_stream_sync(
            self,
            _CompleteOp(
                model=model,
                messages=messages,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
                reasoning=reasoning,
                include_reasoning=include_reasoning,
                structured_output=structured_output,
            ),
        )

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        input_type: str | None = None,
    ) -> list[list[float]]:
        """Embed ``texts`` into vector lists.

        ``input_type`` (``None`` | ``"query"`` | ``"document"``) selects the
        asymmetric prefix a model declares (nomic, e5, bge). ``None`` is the
        bare default. A provider that does not support it raises
        :class:`LLMKitNotSupportedError`; an unknown value raises ``LLMKitRequestError``.

        ``model=None`` uses the client's default embed model
        (``LLMKIT_EMBED_MODEL`` / ``ClientConfig.default_embed_model``).
        ``retries`` / ``retry_budget`` / ``retry_backoff`` are
        per-call overrides of the client defaults. Returns one vector
        per input text, in order. Providers without embed support
        (e.g. Anthropic) raise :class:`LLMKitNotSupportedError`.
        """
        return _execute_embed_sync(
            self,
            _EmbedOp(
                model=model,
                texts=texts,
                input_type=input_type,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
            ),
        )

    def embed_images(
        self,
        images: list[bytes],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Embed raw image bytes into unit-normalized vectors.

        Local ONNX route: no retries (deterministic
        local calls do not fail transiently), no token usage
        (the provider reports image counts). ``model`` must be
        an ``onnx/<model-id>`` string; the provider resolves it
        to ``<model_dir>/<model-id>.onnx``. Raises
        :class:`LLMKitNotSupportedError` for non-onnx providers (the
        ABC default), :class:`FileNotFoundError` for missing
        weights.
        """
        return _execute_embed_images_sync(
            self, _EmbedImagesOp(model=model, images=images),
        )

    def transcribe(
        self,
        audio: bytes | list[bytes],
        *,
        model: str | None = None,
        language: str | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Transcribe audio bytes to text (local route).

        Local ONNX route: no retries (deterministic local calls do
        not fail transiently), no token usage (the provider reports
        audio seconds). ``model`` must be an ``onnx/<model-id>``
        string with a ``task: "transcription"`` entry; ``model=None``
        uses ``LLMKIT_TRANSCRIBE_MODEL``. ``language`` optionally
        forces the language (skipping auto-detection). Returns a
        :class:`~llmkit.types.TranscriptionResult` for bytes input,
        or a list of them for list input.
        """
        return _execute_transcribe_sync(
            self, _TranscribeOp(model=model, audio=audio, language=language),
        )

    def speak(
        self,
        text: str,
        *,
        model: str | None = None,
        speed: float | None = None,
        volume: float | None = None,
        sentence_pause_s: float | None = None,
        comma_pause_s: float | None = None,
    ) -> "SynthesisResult":
        """Synthesize text to WAV audio bytes (local route).

        Local ONNX route: no retries (deterministic local calls do
        not fail transiently), no token usage. ``model`` must be an
        ``onnx/<model-id>`` string with a ``task: "synthesis"``
        entry; ``model=None`` uses ``LLMKIT_SPEAK_MODEL``. The knobs
        ride to the provider as one ``options`` dict: ``speed``
        (1.0 = native pace; < 1.0 faster, > 1.0 slower), ``volume``
        (1.0 = native loudness), ``sentence_pause_s`` (silence
        inserted between sentences), ``comma_pause_s`` (silence at
        clause boundaries -- comma, semicolon, colon). Returns
        :class:`~llmkit.types.SynthesisResult`.
        """
        return _execute_speak_sync(
            self,
            _SpeakOp(
                model=model,
                text=text,
                speed=speed,
                volume=volume,
                sentence_pause_s=sentence_pause_s,
                comma_pause_s=comma_pause_s,
            ),
        )

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncLLMClient(AsyncIOMixin):
    """Asynchronous client. Wraps async provider methods.

    Drop-in async surface for use in ``async def``
    contexts. Same methods, same options, same behavior as
    :class:`LLMClient`, but uses ``await`` and async iterators.

    The async client overrides ``record_usage`` and ``reset_usage``
    to use ``asyncio.Lock`` instead of the sync client's
    ``threading.Lock``, preventing event-loop blocking under
    contention, and overrides the sync ``close()`` teardown for its
    displaced-provider bookkeeping. ``aclose()`` is an addition on
    this class -- the sync client has no ``aclose`` to override.
    ``_async_lock`` is created here, on
    :class:`AsyncLLMClient` only -- the sync
    client does not allocate an asyncio.Lock it never uses.

    SINGLE-MODE RULE: usage accounting is guarded
    by the asyncio lock on this client and by a threading lock on the
    sync client, by design. Use one client instance from one
    mode: do not mix sync and async calls on the same instance, or
    concurrent usage updates are not mutually excluded.

    Example::

        async with AsyncLLMClient() as client:
            resp = await client.acomplete(
                [Message(Role.USER, "Hello")],
                model="anthropic/claude-opus-4-20250514",
            )
            print(resp.text)
    """

    # finishing: a concurrent aclose() joins the event instead of
    # returning at the empty claim; a completed teardown leaves the
    # marker set, so later calls claim nothing.
    _aclose_done: asyncio.Event | None = None

    async def acomplete(
        self,
        messages: list["Message"],
        *,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        reasoning: str | dict[str, Any] | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,
    ) -> ChatResponse:
        """Async twin of :meth:`LLMClient.complete`: same arguments,
        retry policy, and error semantics; asyncio.sleep backoff,
        usage recorded under the asyncio lock.
        """
        return await _execute_complete_async(
            self,
            _CompleteOp(
                model=model,
                messages=messages,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
                reasoning=reasoning,
                include_reasoning=include_reasoning,
                structured_output=structured_output,
            ),
        )

    def acomplete_stream(
        self,
        messages: list["Message"],
        *,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | ResponseSchema | None = None,
        tools: list["Tool"] | None = None,
        tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        reasoning: str | dict[str, Any] | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion asynchronously.

        Yields ``StreamChunk`` objects. Usage is recorded after the
        stream completes. Most errors wrap in
        ``LLMKitStreamError`` with ``partial_text``; ``LLMKitAuthError``,
        ``LLMKitRateLimitError``, ``LLMKitNotSupportedError``, and ``LLMKitQuotaError`` pass through
        unwrapped for caller catchability.

        Retry the initial HTTP request on transient
        errors. The provider's ``acomplete_stream()`` returns
        an async generator; the HTTP request fires on first
        iteration. We retry the generator creation + first
        ``__anext__`` call. Once we have the first chunk, the stream
        is live and mid-stream errors are not retried.
        """
        return _execute_complete_stream_async(
            self,
            _CompleteOp(
                model=model,
                messages=messages,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
                reasoning=reasoning,
                include_reasoning=include_reasoning,
                structured_output=structured_output,
            ),
        )

    async def aembed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        input_type: str | None = None,
    ) -> list[list[float]]:
        """Async version of :meth:`LLMClient.embed`: same arguments,
        retry policy, and error semantics; asyncio.sleep backoff.
        Raises :class:`LLMKitNotSupportedError` for providers without
        embeddings.
        """
        return await _execute_embed_async(
            self,
            _EmbedOp(
                model=model,
                texts=texts,
                input_type=input_type,
                retries=retries,
                retry_budget=retry_budget,
                retry_backoff=retry_backoff,
            ),
        )

    async def aembed_images(
        self,
        images: list[bytes],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Async embed of raw image bytes. Same semantics
        as :meth:`LLMClient.embed_images`; deterministic local call,
        no retry loop, no executor hop.
        """
        return await _execute_embed_images_async(
            self, _EmbedImagesOp(model=model, images=images),
        )

    async def atranscribe(
        self,
        audio: bytes | list[bytes],
        *,
        model: str | None = None,
        language: str | None = None,
    ) -> "TranscriptionResult | list[TranscriptionResult]":
        """Async transcribe of audio bytes. Same
        semantics as :meth:`LLMClient.transcribe`; deterministic
        local call, no retry loop.
        """
        return await _execute_transcribe_async(
            self, _TranscribeOp(model=model, audio=audio, language=language),
        )

    async def aspeak(
        self,
        text: str,
        *,
        model: str | None = None,
        speed: float | None = None,
        volume: float | None = None,
        sentence_pause_s: float | None = None,
        comma_pause_s: float | None = None,
    ) -> "SynthesisResult":
        """Async speak of text. Same semantics as
        :meth:`LLMClient.speak`; deterministic local call, no retry
        loop, worker-thread hop so the loop keeps serving.
        """
        return await _execute_speak_async(
            self,
            _SpeakOp(
                model=model,
                text=text,
                speed=speed,
                volume=volume,
                sentence_pause_s=sentence_pause_s,
                comma_pause_s=comma_pause_s,
            ),
        )

    def close(self) -> None:
        """Close all providers (sync cleanup path).

        Refuses, before changing any state, while a provider still holds a live
        async client: a sync close cannot await it, so it would leak. The client
        stays open and usable; teardown from an event loop is ``await aclose()``.
        """
        with self._lock:
            if self._closing:
                return
            live = [
                p.provider_key for p in [*self._providers.values(), *self._displaced_async]
                if provider_has_live_async_client(p)
            ]
            if live:
                raise LLMKitLifecycleError(
                    f"close() cannot release live async resources held by {live}; "
                    "use 'await aclose()' instead"
                )
            self._closing = True
            providers = list(self._providers.values())
            self._providers.clear()
            # Displaced providers passed the live check above (no
            # live async resources); their sync side is released here
            # too -- aclose() drains this list.
            providers += self._displaced_async
            self._displaced_async.clear()
        for prov in providers:
            try:
                prov.close()
            except Exception as e:
                self._log.warning(
                    "error closing provider %s: %s", prov.provider_key, e
                )

    async def aclose(self) -> None:
        """Close all providers: sync + async clients.

        .. note:: Lock order: ``_async_lock`` first, then ``_lock`` (the
           codebase convention). Never reverse it.

        The claim (dict snapshot + clear) is atomic under both locks,
        and the deciding check rides the client lock -- a sync
        ``close()`` setting ``_closing`` cannot be raced past it. A
        call arriving while an async teardown is in flight waits for its
        completion instead of returning at the empty claim; when the
        in-flight teardown is a sync ``close()`` (which sets ``_closing``
        without creating a completion event) an arriving ``aclose()``
        returns quiescent instead -- there is no event to join and the
        sync close owns every provider. After a teardown completes,
        later calls claim nothing and return without state changes. A joiner's or a quiescent return carries no drain
        failures: provider close/aclose errors are logged, not raised --
        the issuing caller's silence extends to callers who only joined.
        The completion marker is set when the teardown span ends even if
        it ends by cancellation (a partial drain reads as done;
        ``_closing`` already forbids further use). The blocking sync
        ``prov.close()`` calls run outside the locks so a slow transport
        teardown cannot stall the event loop; the async closes stay
        under ``_async_lock``.
        """
        joining: asyncio.Event | None = None
        owns: asyncio.Event | None = None
        providers: list["LLMProvider"] = []
        async with self._async_lock:
            if self._aclose_done is not None and self._aclose_done.is_set():
                # A prior teardown already ran to completion: claim
                # nothing, change no state, return quiescent.
                return
            with self._lock:
                # The deciding check rides the client lock: a sync
                # close() sets _closing under the same lock, so this
                # read cannot lose the race to it.
                if self._closing:
                    # A teardown is in flight: wait for its completion
                    # instead of returning at the empty claim -- a
                    # caller sequencing on aclose() must observe the
                    # teardown done. close() set _closing without an
                    # event (the sync path); its joining slot stays
                    # None and the caller below returns quiescent.
                    joining = self._aclose_done
                else:
                    self._closing = True
                    providers = list(self._providers.values())
                    self._providers.clear()
                    providers += self._displaced_async
                    self._displaced_async.clear()
                    # Assigned only after winning the deciding check:
                    # a loser never leaves an assigned-but-unset marker
                    # for later joiners to hang on.
                    owns = self._aclose_done = asyncio.Event()
        if joining is not None:
            # Wait OUTSIDE the locks: the in-flight teardown re-enters
            # _async_lock for its async-close span and must not deadlock
            # against a waiter holding it.
            await joining.wait()
            return
        if owns is None:
            # The deciding check found a sync close() in flight: there
            # is no completion event to join and the sync close owns
            # every provider -- claim nothing, change no state.
            return
        try:
            for prov in providers:
                try:
                    # The sync close() may do blocking I/O (closing an httpx.Client); run it
                    # in a worker thread so the event loop keeps serving other tasks during teardown.
                    await asyncio.to_thread(prov.close)
                except Exception:
                    self._log.warning(
                        "error closing provider %s (sync)",
                        prov.provider_key,
                        exc_info=True,
                    )
            async with self._async_lock:
                for prov in providers:
                    try:
                        await prov.aclose()
                    except Exception:
                        self._log.warning(
                            "error closing provider %s (async)",
                            prov.provider_key,
                            exc_info=True,
                        )
            # The straggler sweep: a request in flight during the drain
            # can lazily BORN an async client on its claimed provider
            # after the pass above (the birth sits on the provider's
            # own lock, not the client's). An idempotent aclose()
            # releases born-while-draining resources -- a silent leak
            # is never the honest state.
            for prov in providers:
                if provider_has_live_async_client(prov):
                    try:
                        await prov.aclose()
                    except Exception:
                        self._log.warning(
                            "provider %s born an async client during "
                            "teardown; its re-aclose failed -- the async "
                            "resources are released to the process",
                            prov.provider_key,
                            exc_info=True,
                        )
                    else:
                        self._log.warning(
                            "provider %s born an async client during "
                            "teardown; aclosed it in the straggler sweep",
                            prov.provider_key,
                        )
        finally:
            # Task cancellation unwinds as BaseException past the
            # except-Exception guards: the owner must still mark the
            # teardown span ended. An unset marker parks every future
            # joiner on wait() forever; a partial drain reads as done
            # (the marker also makes later calls quiescent, and
            # _closing already forbids further use).
            if owns is not None:
                owns.set()

    async def __aenter__(self) -> "AsyncLLMClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


# The public name of the model-string parser (also used internally
# as split_model; both spellings are part of the public API).
parse_model = split_model


__all__ = [
    "LLMClient",
    "AsyncLLMClient",
    "parse_model",
]
