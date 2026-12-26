# 102 -- Provider Template Methods (Option C-pragmatic)

Non-streaming HTTP plumbing is a **single async source of truth** with
a sync bridge. The ORCHESTRATION (validate → pre-flight → build payload →
POST → status check → parse) is written ONCE, async-shaped, in
``orchestration.aop_complete`` / ``orchestration.aop_embed`` (module-level
functions in ``llmkit.orchestration``). The only per-transport difference is the
HTTP call, so it is INJECTED as an async callable ``post(url, **kw) ->
httpx.Response``. Async callers pass ``transport.apost``; the sync public
methods bridge to the same orchestrator via ``transport.run_sync``
(``asyncio.run`` on the calling thread's cached Runner), injecting ``transport.sync_post_coro`` (an async
wrapper around the sync ``transport.post``). A sync
caller therefore never allocates an async httpx client. This is the
litellm/langchain pattern (async is the source of truth, sync is a bridge).

**Streaming loop mechanics ARE shared; the semantics stay per-provider
(share the PUMP, not the semantics).**
``llmkit.stream_pump`` provides the ``pump``/``apump`` combinators: one
generator loop driving any wire format (SSE via ``iter_sse_lines``/
``aiter_sse_lines``, NDJSON via ``iter_ndjson_lines``), with a
provider-supplied step function producing ``StreamChunk``s and a
``stop_after`` predicate for the provider's clean-exit condition. The
sync/async generator-thread bridge is NOT used: each transport drives its
own pump. Provider quirks live in the step helpers (e.g.
``_step_gemini_sse_event``, ``_step_ollama_stream_line``), one home per
provider, shared by both transports. Streaming is where provider-specific
quirks live (Anthropic
tool-call buffering, OpenAI per-index tool accumulation, Ollama non-SSE lines).
This is a deliberate boundary, not a defect -- do not "fix" it by unifying.
The pump also fences runaway SSE events: one event's data exceeding
1,000,000 chars or 100,000 buffered lines before a dispatching blank
line raises ``LLMKitMalformedResponseError`` typed (an unbounded
payload never reaches a step function).

## Motivation

llmkit is growing to 5+ providers. Each provider's non-streaming path
(``complete``/``acomplete`` and ``embed``/``aembed``) would otherwise duplicate ~40
lines of HTTP plumbing twice (once sync, once async). The v0.8 unification
removes BOTH the per-provider duplication AND the sync/async duplication:
one orchestrator, one code path. Streaming duplication stays by design (see
above).

## Design

### Base-class source of truth + sync bridge

The transport is injected; the orchestrator is written once:

```python
# llmkit/orchestration.py — THE orchestrator. The provider is passed explicitly; `post`
# is an async callable (url, **kw) -> httpx.Response: `transport.apost`
# for async callers, `transport.sync_post_coro` for the sync bridge.

async def aop_complete(provider, model, messages, *, url, headers,
                       build_payload, parse_response, post,
                       model_info,          # the CLIENT-RESOLVED row (spec 050)
                       options=None, format_schema=None, tools=None,
                       tool_choice=None, seed=None, stop=None,
                       reasoning=None, output_cap=None,
                       pre_flight=None) -> T:
    validate_messages(messages)  # The single validation point
    if pre_flight is not None:
        result = pre_flight(
            model, messages, options, format_schema, tools, tool_choice,
            seed=seed, stop=stop,
        )
        if inspect.isawaitable(result):   # Async pre_flight
            await result                   # is awaited, never dropped
    _rkw = {}
    if reasoning is not None:
        _rkw["reasoning"] = reasoning     # rides ONLY when set (spec 110)
    if output_cap is not None:
        _rkw["output_cap"] = output_cap   # rides only when the client had one
    payload = build_payload(
        model, messages, model_info=model_info,
        options=options, format_schema=format_schema,
        tools=tools, tool_choice=tool_choice, seed=seed, stop=stop,
        **_rkw,
    )
    resp = await post(url, json=payload, headers=headers)
    if resp.status_code >= 400:
        raise provider.http_error(resp, context={"model": model, "options": options or {}})
    data = provider.parse_json(resp)
    result = parse_response(provider.provider_key, model, data)
    if reasoning is not None:
        _attach_reasoning_info(provider.provider_key, model, reasoning,
                               data, result)   # spec 110: reasoning_info stamp
    return result


# Two things the orchestrator adds beyond the original sketch: the
# `reasoning` / `output_cap` parameters (they ride to the payload
# builder only when set, so pre-110 builders with older signatures
# never see the kwargs), and the post-parse `reasoning_info` stamp
# when a reasoning level was requested. The embed orchestrator
# (aop_embed) additionally enforces the returned-vs-requested count
# invariant at its own return face -- one home for every provider
# wrapper.

# The orchestrator's `pre_flight` seam forwards the full first-class
# call state (seed, stop, plus reasoning / output_cap / model_info)
# with each of the three newer keys bound per key against the hook's
# signature (only when accepted; old-arity hooks keep the shipped
# (seed, stop) pair, an uninspectable callable keeps the full
# forward).


# llmkit/provider.py — the overridable seams (
# the seams carry the resolved `model_info`; the bodies are thin
# delegations):

class LLMProvider(ABC):
    async def _aop_complete(self, model, messages, *, url, headers,
                             build_payload, parse_response, options=None, ...,
                             pre_flight=None) -> T:
        """ABC seam: awaits orchestration.aop_complete; the ``post``
        transport callable arrives as a parameter (the _do_ twins
        inject transport.apost / transport.sync_post_coro)."""
        return await orchestration.aop_complete(self, model, messages, url=url,
            headers=headers, build_payload=build_payload,
            parse_response=parse_response,
            post=post, ...)

    def _do_complete(self, model, messages, *, url, headers,
                     build_payload, parse_response, options=None, ...,
                     pre_flight=None) -> T:
        """Sync bridge: transport.run_sync (the calling thread's cached Runner) over the ABC seam."""
        return cast(T, self._transport.run_sync(
            self._aop_complete(model, messages, url=url,
                headers=headers, build_payload=build_payload,
                parse_response=parse_response, ...)))

    async def _do_acomplete(self, model, messages, *, url, headers,
                            build_payload, parse_response, options=None, ...,
                            pre_flight=None) -> T:
        """Async: awaits the ABC seam (_aop_complete -> orchestration)."""
        return await self._aop_complete(model, messages, url=url,
            headers=headers, build_payload=build_payload,
            parse_response=parse_response, ...)

    # --- Embed mirrors the same pattern (orchestration.aop_embed,
    #     _aop_embed/_do_embed/_do_aembed seams on the ABC). ---
```

The bridge helpers live on the transport:

```python
# llmkit/transport.py

    async def sync_post_coro(self, url, **kwargs) -> httpx.Response:
        """Async wrapper around the sync post, injected as `post` so the
        sync path runs the SAME orchestrator without an async httpx client."""
        return self.post(url, **kwargs)

    def run_sync(self, coro) -> Any:
        """The single sync->async bridge. The calling thread's cached Runner
        (loop created once per thread; closed by close() and by the
        instance finalizer when a provider is abandoned). Raises
        LLMKitConfigurationError if called from a running event loop (a sync
        method must not be called from an async def; use the a* method)."""
        ...
```

### Callback contracts

``build_payload`` and ``parse_response`` remain pure functions (no I/O, no
provider state); ``pre_flight`` is optional and may raise; a hook the
binding probes accept but which still refuses the six positional call
arguments raises LLMKitRequestError typed (bad hook construction, never a
raw TypeError). They are
called from inside the async orchestrator; a pre_flight whose result is
awaitable is AWAITED (a sync hook returns a non-awaitable and simply
runs) — an unawaited coroutine would mean validation never ran. The
orchestrator passes the full first-class call state to pre_flight
(``seed``/``stop`` included, so a hook sees everything the payload
builder sees). Unchanged from v0.7, plus the additions the orchestrator
now threads through (``reasoning``/``output_cap`` ride to
``build_payload`` only when set):

**`build_payload`** — pure function, no I/O, no provider state.
```python
def build_payload(
    model: str,
    messages: list[Message],
    *,
    options: dict | None = None,
    format_schema: dict | ResponseSchema | None = None,
    tools: list | None = None,
    tool_choice: ToolChoice | str | dict | None = None,
    seed: int | None = None,                  # rides only when set (spec 104)
    stop: list[str] | None = None,            # rides only when set (spec 104)
    model_info: "ModelInfo | None" = None,   # the CLIENT-RESOLVED row (spec 050)
) -> dict
```
`model_info` is the client-resolved row when passed;
the signature default is None. Direct provider use (no client) runs
the chain row-less: every row-reading face (output cap, reasoning
resolution, sampling flags, the structured-output guard) takes the
row or None and falls back bundle-free -- a builder never reads the
bundle. Returns the provider-native request body. Already exists as
`_build_chat_payload` (Anthropic), `_build_payload` (OpenAI),
`_build_chat_payload` (Ollama).

**`parse_response`** — pure function, no I/O.
```python
def parse_response(
    provider_key: str,
    model: str,
    data: dict,
) -> ChatResponse
```
Converts the provider's JSON response into a `ChatResponse`. Already
exists as `_anthropic_response_to_chat`, `_openai_response_to_chat`,
`_ollama_response_to_chat`.

**`pre_flight`** (optional) — called before the HTTP request, may raise;
may be sync or async (an awaitable result is awaited).
```python
def pre_flight(
    model: str,
    messages: list[Message],
    options: dict | None,
    format_schema: dict | None,
    tools: list | None,
    tool_choice: Any | None,
    *,
    seed: int | None = None,
    stop: list[str] | None = None,
) -> None
```
Used by Anthropic for the sampling-param deprecation check. Most
providers don't need this — `pre_flight=None` skips it.

### SSE line iteration utility

`iter_sse_lines` and `aiter_sse_lines` live in
``llmkit.stream_pump`` (the module also owns the NDJSON
framing and the pump/apump combinators). These parse raw SSE byte
streams into frozen `SSEEvent` objects (`kind` DATA/DONE,
the `event_type` wire name, `data` explicitly typed; `[DONE]` is an
observable terminator event, not a swallowed `None`).

```python
# In llmkit.stream_pump:

def iter_sse_lines(resp: httpx.Response) -> Iterator[SSEEvent]:
    """Iterate over SSE events in an httpx streaming response.

    Yields frozen SSEEvent objects (kind DATA/DONE). Handles the SSE wire format:
    'event: foo\\n' lines set the event type, 'data: {...}\\n' lines
    accumulate JSON, a blank line dispatches the event (a data-less
blank line -- the SSE ping shape -- resets the state without
dispatching: the deliberate deviation from the SSE spec).
    """

async def aiter_sse_lines(resp, *, provider_key="unknown") -> AsyncIterator[SSEEvent]:
    """Async version of iter_sse_lines."""
```

Providers that use SSE (Anthropic, OpenAI, Gemini) call these.
Providers that don't (Ollama uses newline-delimited JSON) ignore them.

### What providers look like after migration

**MockLLMProvider:**

The mock injects a fake `httpx.Client` that returns canned responses.
The `build_payload` and `parse_response` callbacks are simple functions
that produce/parse the mock's deterministic response format.

```python
class MockLLMProvider(LLMProvider):
    def __init__(self, responses=None, *, embed_dim=384, **_unused):
        # Unknown kwargs are REJECTED (fail-closed at
        # construction, matching the real providers).
        if _unused:
            raise TypeError(...)
        super().__init__()
        self.responses = responses or {}
        self.embed_dim = embed_dim
        self.calls: list[CallRecord] = []
        self._pending_error = None
        self._fail_count = 0  # multi-shot error simulation (fail_next_n)
        # Inject a fake transport that routes the wire ops to the
        # mock HTTP client (overrides ProviderTransport.post/
        # apost; the ABC's bridge injects the transport).
        self._mock_http = _MockHttpClient(self)
        self._transport = _MockProviderTransport(self)

    def complete(self, request: CompletionRequest):
        model, messages = request.model, request.messages
        # Error simulation lives in the method body, not a pre_flight:
        # _check_fail() raises the pending fail_next() error;
        # _check_responses_exception("complete") raises a persistent
        # responses["complete"] = Exception. There is NO mock
        # pre-flight hook.
        self._check_fail()
        self._check_responses_exception("complete")
        return self._do_complete(model, messages, **kw,
            url="http://mock/complete",
            headers={},
            build_payload=_mock_build_payload,
            parse_response=_mock_parse_complete,
        )
```

The `_MockHttpClient` is a small class (or `MagicMock` configured in
`__init__`) that:
- Returns a canned `httpx.Response` with 200 status and the mock's
  deterministic JSON body for `post()` calls.
- Raises `self._pending_error` if one is set (for `fail_next()`; the
  `_check_fail`/`_check_responses_exception` guards at the top of
  each mock method raise before the HTTP layer).
- Returns canned error responses if `responses["complete"]` is an
  `Exception` instance (for persistent error simulation).

**AnthropicProvider:**

```python
class AnthropicProvider(LLMProvider):
    def complete(self, request: CompletionRequest):
        model, messages = request.model, request.messages
        resp = self._do_complete(model, messages, **kw,
            url=f"{self.base_url}/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
                "content-type": "application/json",
            },
            # the prompt-caching wrapper: _build_payload_cached wraps
            # _build_chat_payload (adds prompt-cache breakpoints); the
            # module-level builder stays the pure translation function.
            build_payload=self._build_payload_cached,
            parse_response=_anthropic_response_to_chat,
            pre_flight=self._check_sampling_params,
        )
        # spec 110: include_reasoning=False strips the thinking text
        # post-call (an honest None, never a faked empty).
        if include_reasoning is False and resp.reasoning is not None:
            resp.reasoning = None
        return resp
```

Each `complete`/`acomplete` is a small wrapper. The plumbing lives in
the base class.

**OpenAIProvider:**

Same pattern, different URL/headers/callbacks. No `pre_flight`.

**OllamaProvider:**

Same pattern. No `pre_flight`. The `_warn_format_schema` call moves
into `build_payload` or stays as a one-liner in the wrapper.

### What does NOT change

- **Streaming SEMANTICS stay per-provider.** Each provider's
  `complete_stream`/`acomplete_stream` override opens the httpx
  stream and drives it through `pump`/`apump` with its own step
  helper; the loop mechanics (framing, yield/close discipline) are
  shared in `stream_pump`.

- **The raw wire ops live on the transport.** `post`/`get`/
  `apost`, `parse_json`, `run_sync`, `sync_post_coro`, and the
  client pair are `ProviderTransport` methods reached as
  `self._transport.*`; the template methods inject them.

- **`_http_error` stays overridable on the provider.** Each
  provider's error mapping is unchanged (it reads the provider's
  billing taxonomy through the model-data access layer --
  `billing_codes()`/`billing_phrases()`, spec 050 -- so no
  provider module reads a bundled file directly; it stays with
  the provider).

- **`list_models` stays per-provider; `list_models_full` translates only.**
  The model-listing endpoint and response shape remain
  provider-specific (each API has a different listing endpoint).
A provider's translate function returns a PARTIAL live row: the
  fields its API declared, plus an `exhaustive` marker when the API's
  capability set is complete. It never reads bundled or consumer
  data and never infers capabilities. The client composes the final
  `ModelInfo` through `resolve()`, the one resolution ladder, against
  the provider's frozen `ProviderCapabilities` declaration --
  reasoning, structured_output_override, trusts_unknown_models, stub,
  supports_embed_input_type, supports_model_info_fetch -- with a
  conservative everything-off base default.
- **Provider-specific config (API key, base URL, headers) stays in
  the provider's `__init__`.** The template methods receive `url` and
  `headers` as parameters from the wrapper.

### Error simulation through the template

The mock's error/scripting surface (fully documented in spec 099):

1. `fail_next(error)` — the next call to any method raises *error*;
   equivalent to `fail_next_n(error, n=1)`.
2. `fail_next_n(error, n)` — the next *n* calls raise
   *error*, then normal operation resumes. Useful for simulating
   errors that persist across a retry loop. The guards live at the
   top of each mock method (`_check_fail()` raises and decrements
   the count), NOT in a pre-flight hook.
3. `responses[key] = Exception` — a persistent error: the mock's
   `_check_responses_exception("complete")` raises it before the
   HTTP layer.
4. Callable responses — a `responses[key]` that is a
   callable is invoked with the method's keyword arguments
   (`_resolve_callable_response`); the return value (or raised
   exception) becomes the response, and the resolved value lands on
   `record.response` for assertion. A `None` return falls through to
   the default.

All four work through the template because the mock's `_check_fail()`
/ `_check_responses_exception()` guards raise before the HTTP layer
and the callable seam short-circuits it entirely — the template's
`if resp.status_code >= 400` is never reached for a scripted failure.



## Gemini provider sketch (validation)

The non-streaming methods are thin over the templates:

```python
class GeminiProvider(LLMProvider):
    _api_version = "v1beta"

    def complete(self, request: CompletionRequest):
        model, messages = request.model, request.messages
        return self._do_complete(model, messages, **kw,
            url=f"{self.base_url}/{self._api_version}/models/{model}:generateContent",
            headers=self._headers(),
            build_payload=_build_chat_payload,
            parse_response=_parse_response,
        )
```

Streaming drives the shared skeleton (`stream_template` /
`astream_template` from `llmkit.stream_template`):

```python
    def complete_stream(self, model, messages, **kw):
        payload = _build_chat_payload(model, messages, stream=True, ...)
        # alt=sse is REQUIRED for SSE framing (without it Gemini
        # streams a JSON array the SSE parser cannot see).
        url = (f"{self.base_url}/{self._api_version}/models/{model}"
               f":streamGenerateContent?alt=sse")
        lc = StreamLifecycle(self.provider_key)
        yield from stream_template(
            provider_key=self.provider_key,
            method="complete_stream",
            messages=messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.client().stream(
                    "POST", url, json=payload, headers=self._headers(), ...),
                http_error=stream_http_error(self, model, options),
                events=lambda resp: iter_sse_lines(resp, provider_key=self.provider_key),
                step_fn=lambda evt: _step_gemini_sse_event(
                    evt.data, lc, self.provider_key,
                    include_reasoning=bool(include_reasoning)),
                stop_after=lambda: lc.clean_exit,
                lifecycle=lc,
                final_chunk_fn=lambda: _gemini_stream_final(lc),
            ),
        )
```

## Explicit non-goals

- **No streaming template method (superseded by spec 097).** Spec 097
  shipped what this row denies: ``llmkit.stream_template`` provides
  stream_template/astream_template owning the HTTP context, the
  bounded 4xx error read, ReadTimeout mapping, transport wraps, pump
  close, and the truncation marker for every provider. The loop
  MECHANICS ride stream_pump's pump/apump underneath it.
- **Transport abstraction.** The wire ops and the
  client pair moved off the base class onto
  `llmkit.transport.ProviderTransport` — not a behavior change, a
  relocation; the doctrine (async source of truth, sync bridge) is
  unchanged.
- **No async generator bridge.** Sync and async streaming each drive
  their own pump; no `asyncio.to_thread`, no queue bridges, no
  cross-thread generator handoff.
- **The public API holds; the private seams change.** `complete()`,
  `acomplete()`, `embed()`, `aembed()` signatures are unchanged.
  The template methods are private (`_do_*`);
  the resolved row rides the private seams (orchestrator ->
  `build_payload`), never the public surface.

## Test plan

- New tests for `_do_complete` edge cases:
  - `test_do_complete_empty_messages_raises`
  - `test_do_complete_pre_flight_called`
  - `test_do_complete_pre_flight_raises`
  - `test_do_complete_http_error_propagates`
  - `test_do_acomplete_same_as_sync`
- New tests for `iter_sse_lines`:
  - `test_iter_sse_lines_parses_events`
  - `test_iter_sse_lines_handles_ping`
  - `test_iter_sse_lines_handles_multiline_data`
  - `test_aiter_sse_lines_async`
