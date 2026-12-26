"""``MockLLMProvider`` — deterministic, no-network provider for tests.

Ships with six mock models (helmsman, navigator, lookout, compass,
canvas, sketch) so
any package built on llmkit can run its full test suite without hitting
a real LLM or spending API credits.

complete/acomplete/embed/aembed use the base-class template methods
(_do_complete/_do_acomplete/_do_embed/_do_aembed). A _MockHttpClient
returns canned httpx.Response objects so the template plumbing is
exercised the same way real providers are. Streaming methods
(complete_stream/acomplete_stream) stay per-provider — streaming is
where provider-specific quirks live. Error simulation via fail_next
plus exception instances in responses; call logging via typed
CallRecord entries.
"""

from __future__ import annotations

import threading

from llmkit.request import CompletionRequest

from typing import TYPE_CHECKING, Any, AsyncGenerator, Generator
from contextlib import contextmanager

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.messages import Message
from llmkit.model_info import ModelInfo
from llmkit.provider import _apply_include_reasoning, LLMProvider
from llmkit.capabilities import ProviderCapabilities
from llmkit.types import ChatResponse, StreamChunk, empty_usage
from llmkit.constants import AUDIO_GENERATION_CAPABILITY, IMAGE_EDIT_CAPABILITY, IMAGE_GENERATION_CAPABILITY
from llmkit.providers.mock.data import (
    CallRecord,
    _MOCK_MODELS,
    _default_music_media,
    _MOCK_MODEL_IDS,
    _default_chat_response,
    _default_image_media,
    _default_mock_usage,
    _default_stream_chunks,
)
from llmkit.providers.mock.transport import _MockHttpClient, _MockProviderTransport, _mock_build_embed_payload, _mock_build_payload, _mock_parse_complete, _mock_parse_embed

if TYPE_CHECKING:
    from llmkit.types import ResponseSchema


# ---------------------------------------------------------------------------
# MockLLMProvider
# ---------------------------------------------------------------------------


class MockLLMProvider(LLMProvider):
    """Deterministic, no-network LLM provider for tests.

    Ships with six mock models: ``helmsman`` (vision + tools +
    structured output), ``navigator`` (tools + thinking), ``lookout``
    (lightweight completion + tools), ``compass`` (embedding-only),
    ``canvas`` (image generation, the edit face, the music face),
    ``sketch`` (image generation without the edit face -- the edit
    and music refusals' live face).

    Two response modes:

    - **Default deterministic** (no ``responses=`` arg): returns a
      canned response that includes the model name and a prompt
      excerpt. Works out of the box for any test that just needs
      a response.
    - **Scripted** (``responses={...}``): the caller controls exactly
      what comes back. Supports ``ChatResponse``, ``dict``, exception
      instances (for error simulation), and canned streaming chunks.

    Error simulation:

    - ``mock.fail_next(LLMKitAuthError(...))`` — next call raises, then
      normal operation resumes.
    - ``mock.responses["complete"] = LLMKitRateLimitError(...)`` — every
      ``complete()`` raises until the key is removed.

    Call logging:

    - ``mock.calls`` is a ``list[CallRecord]`` with named fields.
      Access via ``mock.calls[-1].method``, ``mock.calls[-1].model``,
      ``mock.calls[-1].messages``, etc.

    Example::

        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient, Message, Role

        mock = MockLLMProvider()
        client = LLMClient(default_provider="mock")
        client.swap_provider("mock", mock)

        resp = client.complete(
            [Message(Role.USER, "hi")], model="mock/helmsman"
        )
        assert "helmsman" in resp.text
        assert mock.calls[-1].method == "complete"
        assert mock.calls[-1].model == "helmsman"
    """

    provider_key = "mock"
    # When True, check_model_capability trusts unknown model names
    # instead of failing fast. The mock is a test utility — its model list
    # doesn't need to be exhaustive. Test code uses arbitrary model names
    # (e.g. "llava", "llama3.2") with the mock, and the capability check
    # should pass them through.
    #
    # Override of the base class ``False`` default. Real providers
    # must NOT set this to True — it bypasses model validation and can
    # mask capability-check bugs in production.
    capabilities = ProviderCapabilities(trusts_unknown_models=True)

    def __init__(
        self,
        responses: dict[str, Any] | None = None,
        *,
        embed_dim: int = 384,
        **_unused: Any,
    ) -> None:
        # Reject unknown kwargs, matching every real
        # provider's fail-closed contract. The mock uses no config, so
        # any config kwarg (base_url, api_key, timeout, ...) is a
        # mistake -- fail loud at construction instead of silently
        # ignoring it.
        self._reject_unknown_kwargs(_unused)
        super().__init__()
        self.responses = responses or {}
        if isinstance(embed_dim, bool) or not isinstance(embed_dim, int):
            # bool is an int subclass: a JSON true/false would ride
            # 1/0 into every vector's width -- the constructor fails
            # at build like every real provider's contract.
            raise LLMKitConfigurationError(
                f"embed_dim must be a non-bool integer, got {embed_dim!r}")
        self.embed_dim = embed_dim
        self.calls: list[CallRecord] = []
        # The ONE-SHOT side-channel: a callable entry's dict/list
        # result is staged by the provider and consumed by the
        # transport's canned-response builder. ``responses`` stays
        # exactly as the caller set it -- the callable stays scripted
        # for later calls. Both sides go through the small helpers
        # under _state_lock (concurrent test threads).
        self._call_result: dict[str, Any] = {}
        # _state_lock owns the error simulation, the one-shot
        # staging, and the recording: every self.calls append rides
        # under the lock, so concurrent test threads and the stream
        # twins serialize their records.
        self._state_lock = threading.Lock()
        self._pending_error: BaseException | None = None
        self._fail_count: int = 0  # multi-shot error simulation
        # Inject the mock HTTP transport so template methods work.
        # (The transport owns the wire ops, so the mock overrides
        # ProviderTransport.post/apost to route to the mock HTTP client
        # instead of a real httpx connection.)
        self._mock_http = _MockHttpClient(self)
        self._transport = _MockProviderTransport(self)

    # -- error simulation ------------------------------------------------

    def fail_next(self, error: BaseException) -> None:
        """Configure the next call to any method to raise *error*.

        After the exception is raised once, normal operation resumes.
        Equivalent to ``fail_next_n(error, n=1)``.
        """
        with self._state_lock:
            self._pending_error = error
            self._fail_count = 1

    def fail_next_n(self, error: BaseException, n: int) -> None:
        """Configure the next *n* calls to any method to raise *error*.

        After *n* failures, normal operation resumes. Useful for
        simulating errors that persist across a retry loop.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            # bool is an int subclass: True passes the n < 1 test
            # and rides as one failure.
            raise LLMKitConfigurationError(
                "n must be a non-bool integer >= 1")
        with self._state_lock:
            self._pending_error = error
            self._fail_count = n

    def _check_fail(self) -> None:
        """Raise the pending error; the count decrements first, and the
        pending slot clears on the last shot."""
        with self._state_lock:
            if self._pending_error is not None and self._fail_count > 0:
                err = self._pending_error  # save before clearing
                self._fail_count -= 1
                if self._fail_count == 0:
                    self._pending_error = None
                # Same instance (the script pins identity), but the
                # accumulated chain resets per raise: N raises leave
                # one frame at the current site, not a growing chain.
                raise err.with_traceback(None) from err.__cause__

    def _check_responses_exception(self, key: str) -> None:
        """If responses[key] is an Exception instance, raise it.

        Callable responses are handled by _resolve_callable_response().

        A scripted instance re-raises HERE: the traceback starts at
        this line, not the caller's ``responses={...}`` dict (Python
        re-raise semantics for a never-raised instance). Which slot
        scripted the failure rides the call record:
        ``mock.calls[-1].raised_error`` holds the instance.
        """
        with self._state_lock:
            val = self.responses.get(key)
        if isinstance(val, BaseException):
            raise val

    @contextmanager
    def _record_call(self, record: CallRecord) -> Generator[CallRecord, None, None]:
        """Record a mock method call with error tracking.

        Shared by complete/acomplete/embed/aembed/list_models/
        list_models_full (the six non-streaming methods). Each method
        creates a CallRecord, enters this context, runs its body, and
        the context ensures raised_error is captured on exit. The
        streaming twins do NOT ride this helper: they inline their
        own locked append and their own BaseException filter so
        GeneratorExit passes unrecorded.
        """
        with self._state_lock:
            self.calls.append(record)
        try:
            yield record
        except BaseException as e:
            record.raised_error = e
            raise

    def _resolve_callable_response(
        self,
        key: str,
        *,
        model: str,
        messages: list[Message],
        options: dict[str, Any] | None = None,
    ) -> tuple[bool, ChatResponse | None]:
        """Resolve a callable responses entry.

        If ``responses[key]`` is a callable, invoke it with
        the method's keyword arguments and use the return value.

        Returns:
            (handled, response) — if handled is True, response is the
            ChatResponse to return (or None if the callable returned None,
            meaning fall through to default). If handled is False, the
            responses value is not a callable and the caller should handle
            it via the normal path.

        Raises:
            BaseException — if the callable returns or raises an exception.
        """
        with self._state_lock:
            val = self.responses.get(key)
        if not callable(val):
            return False, None
        result = val(model=model, messages=messages, options=options)
        if isinstance(result, BaseException):
            raise result
        if result is None:
            return True, None  # fall through to default
        if isinstance(result, ChatResponse):
            return True, result
        if isinstance(result, str):
            return True, ChatResponse(
                text=result,
                raw={},
                model=model,
                provider="mock",
                usage=empty_usage(),
                finish_reason="stop",
                tool_calls=[],
            )
        if isinstance(result, dict):
            # The one-shot side-channel carries the dict to the
            # transport's canned-response builder (consumed and
            # cleared there); responses is preserved and the callable
            # stays scripted for later calls.
            self._stage_call_result(key, result)
            return False, None
        # An unknown return type is a scripting mistake. Returning it as the call's
        # result would break the ChatResponse contract, so refuse it loudly.
        from llmkit.errors import LLMKitConfigurationError
        raise LLMKitConfigurationError(
            f"mock responses[{key!r}] callable returned {type(result).__name__}; expected "
            "ChatResponse, str, dict, an exception, or None"
        )

    def _stage_call_result(self, key: str, result: Any) -> None:
        """Stage a callable entry's one-shot dict/list result under the lock."""
        with self._state_lock:
            self._call_result[key] = result

    def _take_call_result(self, key: str) -> Any:
        """The transport's one-shot consume (under the lock).

        Returns None when nothing is staged -- the caller falls
        through to the canned/default face.
        """
        with self._state_lock:
            return self._call_result.pop(key, None)

    # -- helpers ---------------------------------------------------------

    def _complete_record(
        self,
        method: str,
        model: str,
        messages: list[Message],
        *,
        options: dict[str, Any] | None,
        format_schema: "dict[str, Any] | ResponseSchema | None",
        tools: list[Any] | None,
        tool_choice: Any,
        seed: int | None,
        stop: list[str] | None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,
    ) -> CallRecord:
        """The shared CallRecord construction for the complete twins
        (``complete`` / ``acomplete`` -- identical fields, differing only
        in the method name). The strip-law knob records beside the
        routing knobs so exercise faces can assert the request face."""
        return CallRecord(
            method=method, model=model, messages=messages,
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop,
            include_reasoning=include_reasoning,
            structured_output=structured_output,
        )

    def _complete_preflight(
        self,
        model: str,
        messages: list[Message],
        *,
        options: dict[str, Any] | None,
    ) -> tuple[bool, ChatResponse | None]:
        """Shared preflight for the complete twins -- call INSIDE the
        twin's recording context (the checks raise on failure and the
        record must capture them). Runs the fail simulation + responses
        exception checks and resolves a callable ``responses["complete"]``
        entry. Returns ``(handled, scripted)``; the twins keep only the
        scripted/default bookkeeping and their ``_do_complete`` /
        ``_do_acomplete`` wiring."""
        self._check_fail()
        self._check_responses_exception("complete")
        self._require_supported_complete_value()
        return self._resolve_callable_response(
            "complete", model=model, messages=messages, options=options,
        )

    def _require_stream_script(self, canned: Any) -> None:
        """A scripted ``responses["complete_stream"]`` must be an iterable
        of ``StreamChunk`` (list, tuple, or generator -- a generator's
        body runs under the recording context): a dict, a
        ``ChatResponse``, a bare string (it would stream
        per-character), a non-iterable object, or a callable refuses
        typed; the rows' own element types are the script's contract
        (spec 099: callables are unsupported for streaming)."""
        if isinstance(canned, (dict, ChatResponse, str)):
            raise LLMKitConfigurationError(
                "mock responses['complete_stream'] must be a "
                f"sequence of StreamChunk; got {type(canned).__name__}"
            )
        if callable(canned):
            raise LLMKitConfigurationError(
                "mock responses['complete_stream'] callable is "
                "not supported (spec 099): stream scripts are "
                "fixed sequences; use a re-iterable sequence "
                "or a generator"
            )
        try:
            iter(canned)
        except TypeError:
            # The callers gate None before this check: a non-iterable
            # script would otherwise escape as a bare TypeError at
            # iteration time.
            raise LLMKitConfigurationError(
                "mock responses['complete_stream'] must be an iterable "
                f"of StreamChunk; got {type(canned).__name__}"
            ) from None

    def _require_supported_complete_value(self) -> None:
        """A scripted ``responses["complete"]`` of an unsupported type is a scripting mistake: refuse it
        loudly instead of silently serving the default response."""
        with self._state_lock:
            val = self.responses.get("complete")
        # The transport's _check_responses_exception has already
        # refused BaseException values before this runs.
        if val is None or callable(val) or isinstance(val, (ChatResponse, dict)):
            return
        from llmkit.errors import LLMKitConfigurationError
        raise LLMKitConfigurationError(
            f"mock responses['complete'] is a {type(val).__name__}; expected ChatResponse, dict, "
            "a callable, or an exception"
        )

    def _embed_preflight(self, model: str, texts: list[str]) -> list[list[float]] | None:
        """Shared preflight for the embed twins -- call INSIDE the twin's
        recording context (the checks raise on failure and the record
        must capture them). Runs the fail simulation + responses
        exception checks, and resolves a callable responses["embed"]
        entry (the complete twins' convention, applied at
        the provider layer -- the transport never sees a callable).
        Returns `[]` for an empty batch or `None` meaning proceed
        to the `_do_embed` / `_do_aembed` call."""
        self._check_fail()
        self._check_responses_exception("embed")
        # The empty-batch short-circuit rides BEFORE the callable
        # resolution: nothing is produced for zero texts, so the
        # side-channel never stages for an empty call and a later
        # call never serves a stale shot.
        if not texts:
            return []
        with self._state_lock:
            canned = self.responses.get("embed")
        if callable(canned):
            result = canned(model=model, texts=texts)
            if isinstance(result, BaseException):
                raise result
            if result is None:
                pass  # fall through to the default vectors
            elif isinstance(result, list):
                # Side-channel, not self-mutation: the callable
                # stays scripted for later calls.
                self._stage_call_result("embed", result)
            else:
                from llmkit.errors import LLMKitConfigurationError
                raise LLMKitConfigurationError(
                    f"mock responses['embed'] callable returned {type(result).__name__}; "
                    "expected list, an exception, or None"
                )
        return None

    def _seen_models_with_canned(self) -> set[str]:
        """The model names seen in complete() calls plus any canned
        complete response's model, with a provider prefix stripped if
        present (e.g. "ollama/llava" -> "llava"). Shared by
        list_models and list_models_full (the block was duplicated
        verbatim between the two)."""
        # All four complete-family methods record their own method
        # names; they are the same operation, so all count toward
        # the seen set. The provider-prefix strip rides the one home
        # (_strip_provider_prefix): a prefixed CALL spelling derives
        # the same bare ids the canned branch already strips (spec
        # 099's "provider-prefix stripped" row).
        with self._state_lock:
            calls = list(self.calls)
        seen = {
            self._strip_provider_prefix(c.model) for c in calls
            if c.method in (
                "complete", "complete_stream",
                "acomplete", "acomplete_stream",
            ) and c.model
        }
        with self._state_lock:
            canned = self.responses.get("complete")
        if isinstance(canned, ChatResponse) and canned.model:
            seen.add(self._strip_provider_prefix(canned.model))
        elif isinstance(canned, dict) and canned.get("model"):
            seen.add(self._strip_provider_prefix(canned["model"]))
        return seen

    @staticmethod
    def _strip_provider_prefix(model: str) -> str:
        """A canned model name rides bare: a provider-prefixed spelling
        ("ollama/llava") strips to the model id ("llava"). One home
        for the ChatResponse and dict canned branches."""
        return model.split("/", 1)[-1] if "/" in model else model

    def _first_user_text(self, messages: list[Message]) -> str:
        """Extract text from the first user message, or '(no text)'."""
        for msg in messages:
            if msg.role.value == "user":
                content = msg.content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    texts = [
                        b.text for b in content
                        if hasattr(b, "text") and b.text
                    ]
                    if texts:
                        return texts[0]
        return "(no text)"

    def _first_user_text_from_payload(self, messages: list[dict[str, Any]]) -> str:
        """Extract text from the first user message in payload dict form."""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if content:
                    # Mock payload content is stored str (or a list on
                    # vision turns -- preserved as-is, mock-only).
                    return content  # type: ignore[no-any-return]
        return "(no text)"

    # -- template method transport --------------------------------------
    # The mock's wire ops override ProviderTransport, not the ABC: the
    # sync bridge injects transport.sync_post_coro / transport.apost, so
    # the mock transport routes those to the mock HTTP client.

    # -- sync methods ----------------------------------------------------

    def complete(self, request: "CompletionRequest") -> ChatResponse:
        """Canned or default sync completion; records the call."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        record = self._complete_record(
            "complete", model, messages,
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice, seed=seed, stop=stop,
            include_reasoning=request.include_reasoning,
            structured_output=request.structured_output,
        )
        with self._record_call(record):
            handled, scripted = self._complete_preflight(
                model, messages, options=options,
            )
            if handled:
                if scripted is not None:
                    scripted = _apply_include_reasoning(
                        scripted, request.include_reasoning)
                    record.response = scripted
                    return scripted
                # callable returned None — fall through to default
                # (handled=True means callable was invoked, None means default)
                resp = _default_chat_response(
                    model, self._first_user_text(messages),
                )
                # The strip law's one home applies here: the default
                # arm is a full request face (the mock exercises the
                # include_reasoning contract, not a bypass of it).
                resp = _apply_include_reasoning(
                    resp, request.include_reasoning)
                record.response = resp
                return resp
            resp = self._do_complete(
                model, messages,
                url="http://mock/complete",
                headers={},
                build_payload=_mock_build_payload,
                parse_response=_mock_parse_complete,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                reasoning=request.reasoning,
                output_cap=request.output_cap,
                model_info=request.model_info,
            )
            resp = _apply_include_reasoning(resp, request.include_reasoning)
            record.response = resp
            return resp

    def generate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Canned or default image generation; records the call.

        The default face returns prose beside a small MediaBlock;
        ``responses["generate_image"]`` scripts a canned ChatResponse or
        a canned exception; any other scripted value refuses typed
        (fail-loud -- the completion face's scripting doctrine). No
        callable face rides this method (the completion face owns
        callable scripting). The ``input``/``input_mime`` pair is the
        edit face, resolved by the engine -- recorded and gated here.
        """
        record = CallRecord(
            method="generate_image", model=model, options=options,
            inputs=None if input is None else ((input, input_mime or ""),),
        )
        with self._record_call(record):
            return self._generate_image_body(
                record, model, text, input, input_mime, options)

    async def agenerate_image(
        self, model: str, text: str, *,
        input: bytes | None = None,
        input_mime: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Async twin of :meth:`generate_image` (deterministic,
        in-process: no event-loop hop -- the mock sleeps nowhere).
        Records under its own ``agenerate_image`` method name; the
        edit face rides the same resolved pair."""
        record = CallRecord(
            method="agenerate_image", model=model, options=options,
            inputs=None if input is None else ((input, input_mime or ""),),
        )
        with self._record_call(record):
            return self._generate_image_body(
                record, model, text, input, input_mime, options)

    def _generate_image_body(
        self, record: CallRecord, model: str, text: str,
        input: bytes | None, input_mime: str | None,
        options: dict[str, Any] | None,
    ) -> ChatResponse:
        """The shared generate_image body (row gate, error simulation,
        scripted-or-default face); the twins own their records."""
        # The runtime row's verdict is the gate for named mock
        # models (image_output or not); unknown ids ride the
        # mock's test-utility trust doctrine.
        row = next((m for m in _MOCK_MODELS if m.id == model), None)
        if row is not None and not row.capabilities.get(
            IMAGE_GENERATION_CAPABILITY, False
        ):
            raise self._not_supported(
                IMAGE_GENERATION_CAPABILITY,
                f"mock/{model} does not declare image_output; use mock/canvas",
            )
        # The edit gate: a named row without image_edit refuses the
        # edit face typed before any artifact; the pair must be
        # complete (the engine is the resolver -- the provider never
        # re-sniffs).
        if input is not None:
            if not input_mime:
                raise LLMKitRequestError(
                    "mock generate_image: input_mime is required with "
                    "input (the engine hands the resolved pair)")
            if row is not None and not row.capabilities.get(
                IMAGE_EDIT_CAPABILITY, False
            ):
                raise self._not_supported(
                    IMAGE_EDIT_CAPABILITY,
                    f"mock/{model} does not declare image_edit; "
                    "use mock/canvas",
                )
        self._check_fail()
        self._check_responses_exception("generate_image")
        with self._state_lock:
            val = self.responses.get("generate_image")
        if isinstance(val, ChatResponse):
            record.response = val
            return val
        if val is not None:
            raise LLMKitConfigurationError(
                f"mock responses[\"generate_image\"] must be a ChatResponse or "
                f"an exception, got {type(val).__name__}"
            )
        resp = ChatResponse(
            text=f"Mock canvas: {text[:60]}",
            media=_default_image_media(),
            raw={}, model=model, provider="mock",
            usage=_default_mock_usage(text),
            finish_reason="stop",
        )
        record.response = resp
        return resp

    def generate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Canned or default music generation; records the call.

        The music face (``audio_output``): scripting and the default
        follow the image door's doctrine (``responses["generate_audio"]
        `` scripts a canned ChatResponse or a canned exception); no
        callable face rides this method.
        """
        record = CallRecord(method="generate_audio", model=model, options=options)
        with self._record_call(record):
            return self._generate_audio_body(record, model, text, options)

    async def agenerate_audio(
        self, model: str, text: str, *,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Async twin of :meth:`generate_audio` (deterministic,
        in-process: no event-loop hop -- the mock sleeps nowhere).
        Records under its own ``agenerate_audio`` method name."""
        record = CallRecord(method="agenerate_audio", model=model, options=options)
        with self._record_call(record):
            return self._generate_audio_body(record, model, text, options)

    def _generate_audio_body(
        self, record: CallRecord, model: str, text: str,
        options: dict[str, Any] | None,
    ) -> ChatResponse:
        """The shared generate_audio body (row gate, error simulation,
        scripted-or-default face); the twins own their records."""
        # The runtime row's verdict is the gate for named mock
        # models; unknown ids ride the mock's test-utility trust
        # doctrine.
        row = next((m for m in _MOCK_MODELS if m.id == model), None)
        if row is not None and not row.capabilities.get(
            AUDIO_GENERATION_CAPABILITY, False
        ):
            raise self._not_supported(
                AUDIO_GENERATION_CAPABILITY,
                f"mock/{model} does not declare audio_output; use mock/canvas",
            )
        self._check_fail()
        self._check_responses_exception("generate_audio")
        with self._state_lock:
            val = self.responses.get("generate_audio")
        if isinstance(val, ChatResponse):
            record.response = val
            return val
        if val is not None:
            raise LLMKitConfigurationError(
                f"mock responses[\"generate_audio\"] must be a ChatResponse or "
                f"an exception, got {type(val).__name__}"
            )
        resp = ChatResponse(
            text=f"Mock lyria: {text[:60]}",
            media=_default_music_media(),
            raw={}, model=model, provider="mock",
            usage=_default_mock_usage(text),
            finish_reason="stop",
        )
        record.response = resp
        return resp

    def complete_stream(self, request: "CompletionRequest") -> Generator[StreamChunk, None, None]:
        """Yield canned streaming chunks. Records the call.

        Default: 3 chunks (``"Mock "``, ``"response "``, ``"from {model}."``
        with ``finish_reason="stop"``). Scripted via
        ``responses["complete_stream"]``: a re-iterable sequence
        re-serves on every call; a generator is consumed on its first.
        Callables are NOT supported for streaming (spec 099); the
        mistake faces (a dict, a ChatResponse, a callable, a bare
        string) refuse typed at the dispatch.
        """
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        record = CallRecord(
            method="complete_stream", model=model, messages=messages,
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop,
        )
        # The whole generator body (including the canned
        # iteration and default yields) runs under the recording context
        # so a canned-iterable exception lands in record.raised_error.
        # GeneratorExit (the consumer abandoning
        # the stream early) is a normal caller pattern, not an error --
        # re-raise it without recording it.
        # The default terminal chunk carries final=True so a
        # consumer inspecting chunk.final can detect the stream end
        # (matching every real provider's terminal-chunk convention).
        with self._state_lock:
            self.calls.append(record)
        try:
            self._check_fail()
            self._check_responses_exception("complete_stream")
            with self._state_lock:
                canned = self.responses.get("complete_stream")
            if canned is not None:
                self._require_stream_script(canned)
                # Reads of the scripted value stay outside the lock:
                # the iteration may hold the generator open across
                # consumer suspends, and holding _state_lock across a
                # consumer's body would serialize every reader.
                yield from canned
                return
            yield from _default_stream_chunks(model)
        except GeneratorExit:
            # Normal early abandonment (the streaming contract allows the
            # consumer to stop iterating at any time) -- not an error.
            raise
        except BaseException as e:
            record.raised_error = e
            raise

    def embed(self, model: str, texts: list[str], *, input_type: str | None = None) -> list[list[float]]:
        """Embeds texts to vectors; records the call (input_type forwards)."""
        record = CallRecord(
            method="embed", model=model, texts=texts,
        )
        # Record the call even for an empty batch -- the recording
        # context wraps the preflight, so a pending fail_next still
        # fires (and is recorded) on an empty embed.
        with self._record_call(record):
            early = self._embed_preflight(model, texts)
            if early is not None:
                record.response = early
                return early
            # _do_embed runs INSIDE _record_call so a template-method
            # failure is captured in record.raised_error.
            vectors = self._do_embed(
                model, texts,
                url="http://mock/embed",
                headers={},
                build_payload=_mock_build_embed_payload,
                parse_response=_mock_parse_embed,
                input_type=input_type,
            )
            record.response = vectors
            return vectors

    def list_models(self) -> list[str]:
        """Model-id listing: canned or derived from recorded calls."""
        record = CallRecord(method="list_models")
        with self._record_call(record):
            self._check_fail()
            self._check_responses_exception("list_models")
            with self._state_lock:
                scripted = self.responses.get("list_models")
            if scripted is not None:
                # Materializing a scripted value happens INSIDE the error-tracking context.
                result = list(scripted)
                record.response = result
                return result
            # The seen-models derivation and the result
            # materialization ride inside the error-tracking
            # context too: a failure there lands in
            # record.raised_error like every other mocked call.
            seen = self._seen_models_with_canned()
            extra = sorted(seen - set(_MOCK_MODEL_IDS))
            result = list(_MOCK_MODEL_IDS) + extra
            record.response = result
            return result

    def list_models_full(self) -> list[ModelInfo]:
        """Full-row model listing: canned rows or synthesized ones."""
        record = CallRecord(method="list_models_full")
        with self._record_call(record):
            self._check_fail()
            self._check_responses_exception("list_models_full")
            with self._state_lock:
                scripted = self.responses.get("list_models_full")
            if scripted is not None:
                result = list(scripted)
                record.response = result
                return result
            # Start with the 6 mock models. The mock has no bundled data, so its
            # rows are the whole truth: declare each capability set exhaustive so
            # compose() keeps them (spec 050).
            infos = [ModelInfo(**m.to_dict()) for m in _MOCK_MODELS]
            # Synthesize ModelInfo entries for any model seen in complete()
            # calls or referenced in responses that isn't one of the mock
            # models. This lets test code use custom model names (e.g.
            # "llava") with the mock without the CLI's capability check
            # rejecting them as unknown.
            mock_ids = {m.id for m in _MOCK_MODELS}
            seen = self._seen_models_with_canned()
            for model_id in seen - mock_ids:
                infos.append(ModelInfo(
                    id=model_id,
                    provider="mock",
                    family="mock",
                    display_name=model_id.capitalize(),
                    context_window=128_000,
                    max_output_tokens=8192,
                    capabilities={"completion": True, "tool_use": True},
                ))
            for info in infos:
                # The canned rows declare their capability set as
                # the API verdict: fields, never raw (spec 050).
                info.api_caps = dict(info.capabilities)
                info.api_caps_exhaustive = True
            record.response = infos
            return infos

    def close(self) -> None:
        with self._state_lock:
            self.calls.append(CallRecord(method="close"))
        # The lifecycle chain: transport teardown rides the base
        # close (each of close/aclose closes only its own client),
        # the same face the inherited aclose() delegates.
        super().close()

    # -- async methods ---------------------------------------------------

    async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
        """Async complete. Same canned response as sync ``complete()``."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        record = self._complete_record(
            "acomplete", model, messages,
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice, seed=seed, stop=stop,
            include_reasoning=request.include_reasoning,
            structured_output=request.structured_output,
        )
        with self._record_call(record):
            handled, scripted = self._complete_preflight(
                model, messages, options=options,
            )
            if handled:
                if scripted is not None:
                    scripted = _apply_include_reasoning(
                        scripted, request.include_reasoning)
                    record.response = scripted
                    return scripted
                # callable returned None — fall through to default
                # (handled=True means callable was invoked, None means default)
                resp = _default_chat_response(
                    model, self._first_user_text(messages),
                )
                # The strip law's one home applies here: the default
                # arm is a full request face (the mock exercises the
                # include_reasoning contract, not a bypass of it).
                resp = _apply_include_reasoning(
                    resp, request.include_reasoning)
                record.response = resp
                return resp
            resp = await self._do_acomplete(
                model, messages,
                url="http://mock/complete",
                headers={},
                build_payload=_mock_build_payload,
                parse_response=_mock_parse_complete,
                options=options,
                format_schema=format_schema,
                tools=tools,
                tool_choice=tool_choice,
                seed=seed,
                stop=stop,
                reasoning=request.reasoning,
                output_cap=request.output_cap,
                model_info=request.model_info,
            )
            resp = _apply_include_reasoning(resp, request.include_reasoning)
            record.response = resp
            return resp

    async def acomplete_stream(self, request: "CompletionRequest") -> AsyncGenerator[StreamChunk, None]:
        """Async streaming. Yields the same chunks as ``complete_stream()``
        (the re-iterable-vs-generator scripting face rides the sync
        twin's docstring)."""
        model = request.model
        messages = request.messages
        options = request.options
        format_schema = request.format_schema
        tools = request.tools
        tool_choice = request.tool_choice
        seed = request.seed
        stop = request.stop
        record = CallRecord(
            method="acomplete_stream", model=model, messages=messages,
            options=options, format_schema=format_schema,
            tools=tools, tool_choice=tool_choice,
            seed=seed, stop=stop,
        )
        # Async mirror of complete_stream -- the body
        # runs under the recording context (canned-iterable errors reach
        # record.raised_error), GeneratorExit passes through unrecorded,
        # and the default terminal chunk carries final=True.
        with self._state_lock:
            self.calls.append(record)
        try:
            self._check_fail()
            self._check_responses_exception("complete_stream")
            with self._state_lock:
                canned = self.responses.get("complete_stream")
            if canned is not None:
                self._require_stream_script(canned)
                for chunk in canned:
                    yield chunk
                return
            for chunk in _default_stream_chunks(model):
                yield chunk
        except GeneratorExit:
            # Normal early abandonment -- not an error.
            raise
        except BaseException as e:
            record.raised_error = e
            raise

    async def aembed(
        self, model: str, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        """Async embed. Same vectors as sync ``embed()``."""
        record = CallRecord(
            method="aembed", model=model, texts=texts,
        )
        # Async mirror of embed -- record the call even for
        # an empty batch; the preflight's checks run inside the context
        # so a pending fail_next still fires (and is recorded) on an
        # empty aembed.
        with self._record_call(record):
            early = self._embed_preflight(model, texts)
            if early is not None:
                record.response = early
                return early
            # _do_aembed runs INSIDE _record_call so a template-method
            # failure is captured in record.raised_error.
            vectors = await self._do_aembed(
                model, texts,
                url="http://mock/embed",
                headers={},
                build_payload=_mock_build_embed_payload,
                parse_response=_mock_parse_embed,
                input_type=input_type,
            )
            record.response = vectors
            return vectors
