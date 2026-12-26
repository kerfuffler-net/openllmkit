# 099 -- MockLLMProvider

A deterministic, no-network provider for tests. Ships with five mock
models so any package built on llmkit can run its full test suite
without hitting a real LLM or spending API credits.

## Motivation

The `MockLLMProvider` (in `src/llmkit/providers/mock/provider.py`) provides five
mock models, async twins of every call method, named-field call
records (`CallRecord`), and error simulation — a universal test
stand-in.
## Capability declaration

The mock declares
`capabilities = ProviderCapabilities(trusts_unknown_models=True)`
(the frozen capability declaration, overriding the base-class
`False` default): `check_model_capability` passes unknown model
names through instead of failing fast, so test code can use
arbitrary model ids ("llava", "llama3.2", ...) with the mock.
Its own docstring pins the boundary: this is a test utility's
setting -- real providers must NOT set it, because it bypasses
model validation and can mask capability-check bugs in
production. The flag relaxes only the
model-capability check; it does not bypass the ladder: mock model
facts still flow through the client's resolve() (spec 050), with
the mock's predefined rows as live partial rows.

## Design

### CallRecord dataclass

Replace `list[tuple]` with `list[CallRecord]`. Single dataclass, no
per-method variants. Fields that don't apply to a given method are
`None`.

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class CallRecord:
    """One recorded call to the mock provider."""
        method: str                           # "complete", "complete_stream",
                                          # "acomplete", "acomplete_stream",
                                          # "embed", "aembed", "list_models",
                                          # "list_models_full", "close"
    model: str | None = None
    messages: list[Message] | None = None
    options: dict | None = None
        format_schema: dict | ResponseSchema | None = None   # dict shorthand or the typed constraint
    tools: list | None = None
    tool_choice: Any | None = None
    seed: int | None = None
    stop: list[str] | None = None
    texts: list[str] | None = None        # embed / aembed only
    include_reasoning: bool | None = None  # recorded by the complete faces
    structured_output: bool | None = None  # recorded by the complete faces
    response: Any = None                 # filled on success; type varies by method
    raised_error: BaseException | None = None  # filled on error
```

`self.calls` is `list[CallRecord]`. Single list, not per-method.
Tests access fields by name: `mock.calls[-1].method`,
`mock.calls[-1].model`, `mock.calls[-1].messages`.

Positional tuple access is not supported; access the record fields
by name.

#### Recording failed calls

The `CallRecord` is appended to `self.calls` **before**
error checks (`_check_fail()` and `_check_responses_exception()`). If
an error is raised, `record.raised_error` is set before re-raising.
This means failed calls are visible in `self.calls` with
`raised_error` populated, not silently dropped.

#### Validation behavior

The mock refuses mistake-shaped input fail-loud rather than
silently degrading:

- Unexpected constructor kwargs (config-shaped: `base_url`,
  `api_key`, `timeout`, ...) raise `TypeError` naming the kwargs --
  the mock uses no config, so any config kwarg is a mistake.
- An `Exception`-valued `responses[key]` raises that exception in
  the provider preflight, before the HTTP call; a callable entry
  that RETURNS an exception raises it at resolution.
- The multi-shot setter refuses `n = 0` with
  `LLMKitConfigurationError` (`n must be a non-bool integer >= 1`).
- A scripted `responses["complete_stream"]` (the one key the sync
  and `acomplete_stream` doors both read) that is a dict, a
  `ChatResponse`, a bare string, or a callable refuses
  `LLMKitConfigurationError`: streaming scripts are fixed
  sequences of `StreamChunk` (callables are unsupported for
  streaming; the rows' own element types are the script's
  contract).

On success, `record.response` is set to the returned value: a
`ChatResponse` for `complete`/`acomplete`, `list[list[float]]` for
`embed`/`aembed`, a list for `list_models`/`list_models_full`. Embed and
async-embed run their template method INSIDE the `_record_call` context,
so a template-method failure is captured in `record.raised_error` (the
record is not left looking successful). Scripted
`list_models`/`list_models_full` values are materialized INSIDE the
error-tracking context too (`list(self.responses[...])`), so a scripted
entry holding an exception is captured in `raised_error` rather than
lost.

For streaming methods, `record.response` is `None` (streaming yields
chunks, not a single response). The `raised_error` field still works
for streaming errors. The whole generator body runs inside the
recording context, so a canned iterable that raises lands in
`raised_error` like any other failure. One deliberate exception:
`GeneratorExit` (the consumer abandoning the stream early) is
re-raised WITHOUT recording -- a normal caller pattern, not an
error.

### Mock models (helmsman, navigator, lookout, compass, canvas)

Five predefined models with realistic metadata, served as LIVE
PARTIAL ROWS (spec 050): the mock's translate returns them and
the CLIENT composes each through resolve() -- never a final
hardcoded `ModelInfo`. Four names are nautical, short, and map to
real provider archetypes without being obvious parodies; `canvas`
names the image carrier directly.

| Model ID | Context Window | Max Output | Capabilities | Analog |
|---|---|---|---|---|
| `mock/helmsman` | 128,000 | 8,192 | completion, vision, tool_use, structured_output | GPT-4o |
| `mock/navigator` | 200,000 | 8,192 | completion, tool_use, thinking | Claude Sonnet |
| `mock/lookout` | 128,000 | 4,096 | completion, tool_use | Llama 3.2 |
| `mock/compass` | — | — | embedding | text-embedding-3-small |
| `mock/canvas` | 32,000 | 4,096 | completion, image_output | image-generation carrier |

Each model is a partial live row carrying the fields populated
above; the client's resolve() composes the final `ModelInfo`
(spec 050).
The `family` field is `"mock"` for all five. The `display_name` field
is the capitalized model name (e.g. `"Helmsman"`). The `raw` field is
an empty dict.

`list_models()` returns `["helmsman", "navigator", "lookout", "compass",
"canvas"]`
-- plus, in sorted order and provider-prefix stripped, the model
names seen in complete-family CALLS and the canned
`responses["complete"]` entry's own model, that are
not one of the five (`responses["list_models"]` scripts the
method WHOLE instead -- it replaces the return verbatim and never
feeds the seen-set). `list_models_full()` is scriptable whole:
a `responses["list_models_full"]` entry returns verbatim (an
exception raises like any scripted error; a value replaces the
five+synthesized rows), else it returns the five
live partial rows (the CLIENT composes them through resolve(),
spec 050; the provider only returns) and synthesizes rows for seen
models
(context window 128,000, max output 8,192, completion + tool_use)
so the CLI capability check accepts custom test models. The
five-only claim holds for a fresh mock with no scripted models.

The `provider_key` for all models is `"mock"`. When used via
`LLMClient`, the client resolves `mock/helmsman` to the mock provider
and model name `helmsman`.

### Default deterministic mode

When no `responses=` argument is passed to the constructor, the mock
returns deterministic canned responses — no scripting required.

**`complete()`:**

```python
ChatResponse(
    text=f"Mock response from {model}: {first_user_message[:50]}",
    raw={},
    model=model,
    provider="mock",
    usage={"input_tokens": len(first_user_message) // 3,
           "output_tokens": 10, "cached_input_tokens": None,
           "cache_creation_input_tokens": None,
           "reasoning_tokens": None},
    finish_reason="stop",
    tool_calls=[],
)
```

Where `first_user_message` is the first text-bearing user message in
the `messages` list (the scan walks the list; an image-only first
user message falls through to the next). When no user message
carries text, the fallback is `"(no text)"`.

**`complete_stream()`:**

Yields 3 chunks:
1. `StreamChunk(text="Mock ", raw={})`
2. `StreamChunk(text="response ", raw={})`
3. `StreamChunk(text=f"from {model}.", raw={}, finish_reason="stop",
   final=True,
   usage={"input_tokens": 5, "output_tokens": 3,
          "cached_input_tokens": None,
          "cache_creation_input_tokens": None,
          "reasoning_tokens": None})`

The terminal chunk carries `final=True` (a consumer inspecting
`chunk.final` can detect the stream end), and `usage` is the
canonical five-key shape (the three extended keys present,
`None` when not reported).

**`embed()`:**

Existing behavior — deterministic hash-based vectors using SHA-256
of each input text, repeated to `embed_dim`. Stable across processes.
No change from current implementation.

**`list_models()` / `list_models_full()`:**

Return the five mock models (see table above).

### Scripted mode

When `responses={...}` is passed, the existing behavior is preserved:
the mock returns exactly what was scripted. This is used for testing
specific response shapes, tool calls, error cases, etc.

Supported keys in `responses`:

| Key | Type | Description |
|---|---|---|
| `"complete"` | `ChatResponse`, `dict`, callable, or `Exception` | Canned complete response; callable supported) |
| `"complete_stream"` | `Iterable[StreamChunk]` | Canned streaming chunks |
| `"embed"` | `list[list[float]]`, callable, or `Exception` | Canned embeddings (callable supported; return dispatch: a `list` rides staged via the side-channel, a `BaseException` instance raises, `None` falls to the deterministic vectors, anything else refuses `LLMKitConfigurationError`) |
| `"list_models"` | `list[str]` | Canned model ID list |
| `"list_models_full"` | `list[ModelInfo]` | Canned full model rows |

If a key is present in `responses`, it overrides the default
deterministic response for that method.

#### Callable responses

`responses["complete"]` and `responses["embed"]`
can be a callable. When the
`responses[key]` value is a callable (has `__call__`), it is invoked
with the same keyword arguments the method received, and the return
value is used as the response.

The invocation passes the call-shape keyword arguments -- `model`,
`messages`, `options` for complete callables; `model`, `texts` for
embed callables -- and a dict return value rides the one-shot
side-channel: it is consumed for THIS call while the callable stays
scripted in `responses[key]` for later calls (the callable is never
consumed).

This enables per-call routing based on input content — essential for
testing multi-phase pipelines that call different models through a
single client.

**Callable signature:**

```python
def my_response(*, model: str, messages: list[Message],
                options: dict | None = None, **kwargs) -> ChatResponse | str | dict | BaseException:
    # Inspect messages to determine which phase is calling
    system = str(messages[0]) if messages else ""
    if "code specialist" in system.lower():
        return ChatResponse(text='{"findings": [], "summary": "ok"}')
    elif "arbitrator" in system.lower():
        return ChatResponse(text='{"critical": [], "warnings": [], ...}')
    # ...
```

**Return value dispatch:**

| Return type | Behavior |
|---|---|
| `ChatResponse` | Used directly as the response |
| `str` | Auto-wrapped in `ChatResponse(text=string, model=model, provider="mock", finish_reason="stop", tool_calls=[], raw={})` with the canonical empty usage dict (all five CANONICAL_USAGE_KEYS, None) |
| `dict` | Treated as the dict shorthand (existing behavior) |
| `BaseException` instance | Raised (enables per-call error simulation) |
| `None` | Falls through to default deterministic response |
| anything else | `LLMKitConfigurationError` (`"mock responses[...] callable returned {type}; expected ChatResponse, str, dict, an exception, or None"`) -- an unknown return type is a scripting mistake and is refused loudly instead of breaking the `ChatResponse` contract |

The callable receives `Message` objects (not raw dicts), so it can
inspect `messages[0].content` for the system prompt, `messages[1]`
for the user prompt, etc.

Callable resolution happens in the method body (e.g. `complete()`),
before the template method (`_do_complete()`) is invoked. This means
callable responses bypass the mock HTTP client entirely — the
`ChatResponse` is returned directly to the caller without going
through `_post()` → `_MockHttpClient`.

If the callable raises an exception (not returns one — actually
raises), it propagates normally. If it *returns* an exception
instance, the method raises it. Both paths set
`record.raised_error` on the `CallRecord`.

For streaming methods (`complete_stream`, `acomplete_stream`),
callable `responses["complete_stream"]` is not supported — streaming
responses are inherently iterable, and a callable that returns
different iterables per call would be confusing. Use scripted mode
with a fixed iterable for streaming tests.

### Error simulation

Three mechanisms for testing error handling:

**1. `fail_next()` method:**

```python
mock.fail_next(LLMKitAuthError("mock", 401, "bad key"))
# The next call to any method raises LLMKitAuthError.
# After the exception is raised, the mock returns to normal operation.
```

`fail_next()` sets an internal `_pending_error` field and
`_fail_count = 1`. The next call to any method checks this field
first, raises the error, decrements `_fail_count`, and clears the
error when it reaches zero. Subsequent calls behave normally.

**2. `fail_next_n()` method:**

```python
mock.fail_next_n(LLMKitProviderError("mock", 503, "server down"), n=3)
# The next 3 calls to any method raise LLMKitProviderError.
# After 3 failures, the mock returns to normal operation.
```

`fail_next_n()` is the multi-shot version of `fail_next()`. It sets
`_pending_error` and `_fail_count = n`. Each failed call decrements
`_fail_count`; when it reaches zero, the error is cleared and normal
operation resumes.

This is useful for simulating errors that persist across a retry
loop. For example, if `LLMClient.default_retries = 3`, setting
`fail_next_n(error, n=4)` guarantees the error propagates past
LLMKit's retry layer (4 failures > 3 retries).

`fail_next(error)` is equivalent to `fail_next_n(error, n=1)`.

**3. Exception in `responses`:**

```python
mock.responses["complete"] = LLMKitRateLimitError("mock", 429, "slow down")
# Every call to complete() raises LLMKitRateLimitError until the key is
# removed or replaced.
```

If a `responses` value is an `Exception` instance (checked via
`isinstance(value, BaseException)`), the method raises it instead of
returning it. This lets callers script persistent error states.

The three mechanisms compose with the following precedence:

1. `fail_next()` / `fail_next_n()` fires first (one-shot or
   multi-shot), then clears.
2. `responses` exception fires next (persistent), on every remaining
   call.
3. Callable `responses` value (if not an exception) is invoked next.
4. Default deterministic response.

#### `retries=0` for bypassing LLMKit's retry loop

`LLMClient` retries transient errors (`LLMKitProviderError`,
`LLMKitRateLimitError`) up to `default_retries` times (default: 3) before
re-raising. This means `fail_next()` errors are swallowed by LLMKit's
own retry loop — the caller never sees them.

This is correct behavior: LLMKit handles transient retries internally.
But for tests that want to verify a downstream package's own retry
layer, LLMKit's retries add noise. Two options:

1. Pass `retries=0` to `LLMClient.complete()` to disable LLMKit's
   retry for that call:
   ```python
   client.complete(messages, model="mock/helmsman", retries=0)
   ```
2. Use `fail_next_n(error, n=4)` to exceed LLMKit's retry budget
   (3 retries + 1 original = 4 attempts; 4 failures guarantees
   propagation).

Tests that call `mock.complete()` directly (not through
`LLMClient`) bypass LLMKit's retry entirely — `fail_next()` fires and
propagates immediately.

### Async support

Three async methods on `MockLLMProvider`:

```python
async def acomplete(self, request: "CompletionRequest") -> ChatResponse:
    """Async complete. Same canned response as sync complete()."""
    # Records to self.calls with method="acomplete"
async def acomplete_stream(self, request: "CompletionRequest"):
    """Async streaming. Yields the same chunks as complete_stream()."""
    # Records to self.calls with method="acomplete_stream"
async def aembed(self, model: str, texts: list[str], *,
                 input_type: str | None = None) -> list[list[float]]:
    """Async embed. Same vectors as sync embed()."""
    # Records to self.calls with method="aembed"
```

The async methods record to the same `self.calls` list with
`method="acomplete"` etc. for discrimination.

`fail_next()`, `fail_next_n()`, and `responses` exceptions apply to
async methods too. `fail_next()` / `fail_next_n()` is checked before
the async method body executes.

Callable `responses` values are supported for async methods too — the
callable is invoked the same way (sync callable, not async callable).

### Provider registration

The mock provider IS registered in `PROVIDER_REGISTRY` as a
first-class entry (`_REGISTRY_IMPORTS["mock"]` -> `MockLLMProvider`)
-- it is the CLI's fail-closed default (`mock/helmsman`,
`mock/compass`). To replace it with a scripted instance, use the
public `swap_provider` (never reach into the private `_providers`
dict):

```python
client = LLMClient(default_provider="mock", default_model="mock/helmsman")
client.swap_provider("mock", MockLLMProvider())
```

Named mock instances go through `provider_configs` like any other
provider (e.g. `{"mock-test": {"type": "mock", ...}}`).

## Transport wiring

The mock overrides the transport seam so the template
methods work without a network: `_MockProviderTransport`
(a `ProviderTransport` subclass) routes `post` / `apost`
to `_MockHttpClient`, which dispatches to the scripted/deterministic
responses and synthesizes `httpx.Response` objects. Callable
`responses` entries bypass the HTTP layer entirely: the callable
is resolved in the method body before the template method runs,
and its result returns directly to the caller.

## Public API

```python
from llmkit.providers.mock import MockLLMProvider, CallRecord
```

`CallRecord` is exported for type annotations in test code:

The mock also implements `generate_image` / `agenerate_image` (spec 117):
`responses["generate_image"]` scripts the response (a `ChatResponse`
text value or an exception instance; anything else refuses
`LLMKitConfigurationError`), and models whose row lacks the
`image_output` capability refuse typed on the named-model faces. The
default (unscripted) image response is deterministic, a `MediaBlock`.

```python
def assert_complete_call(call: CallRecord) -> None:
    assert call.method == "complete"
    assert call.model == "mock/helmsman"
    assert call.messages is not None
    assert call.raised_error is None
    assert call.response is not None
```

`close()` records a `CallRecord(method="close")` like any other
call -- it appends inline, and the two streaming twins do the same
(their complete_stream/acomplete_stream append with their own locked
inline append + BaseException filter, bypassing `_record_call`).

## What this spec does NOT cover

- **No network simulation.** No latency, no timeout simulation, no
  partial-read simulation. If a test needs those, wrap the mock with
  a delay-injecting proxy.
- **No fake tool call execution.** The mock returns canned tool calls
  if scripted via `responses={"complete": ChatResponse(tool_calls=[...])}`,
  but it does not "execute" tools or produce tool results. That is
  application-layer logic.
- **No per-model response variation in default mode.** The default
  response includes the model name in the text but is otherwise the
  same regardless of which mock model is selected. Model-specific
  responses use scripted mode or callable responses.
- **No mock context window JSON file.** The context windows are
  hardcoded on the mock's partial live rows, not loaded from
  `data/mock_context_windows.json`. The mock does not need file I/O.
- **No callable streaming responses.** `responses["complete_stream"]`
  must be an iterable, not a callable. Per-call streaming routing is
  not supported.

## Test plan

- `test_call_record`: CallRecord fields are accessible by name.
- `test_call_record_records_success`: `record.response` is
  set on success, `record.raised_error` is `None`.
- `test_call_record_records_error`: `record.raised_error` is
  set on failure, `record.response` is `None`. `len(mock.calls)`
  reflects failed attempts.
- `test_mock_models_list`: `list_models()` returns 5 model names.
- `test_mock_models_full`: `list_models_full()` returns 5 partial
  live rows; client-side resolve() composes them into ModelInfo with
  correct capabilities and context windows (provider returns
  partials only).
- `test_default_complete`: No `responses=` arg — returns deterministic
  response with model name and prompt excerpt.
- `test_default_stream`: No `responses=` arg — yields 3 chunks with
  stop on the last.
- `test_scripted_complete`: `responses={"complete": ChatResponse(...)}`
  returns the canned response.
- `test_scripted_stream`: `responses={"complete_stream": [chunk1, chunk2]}`
  yields the canned chunks.
- `test_callable_response_chatresponse`: callable returning
  `ChatResponse` is used directly.
- `test_callable_response_string`: callable returning `str`
  is auto-wrapped in `ChatResponse`.
- `test_callable_response_dict`: callable returning `dict` is
  treated as dict shorthand.
- `test_callable_response_exception_returned`: callable
  returning an `Exception` instance — the method raises it.
- `test_callable_response_raises`: callable that raises — the
  exception propagates and `record.raised_error` is set.
- `test_callable_response_none`: callable returning `None`
  falls through to default deterministic response.
- `test_callable_inspects_messages`: callable reads
  `messages[0].content` to route by system prompt content.
- `test_fail_next`: `fail_next(LLMKitAuthError(...))` — next call raises,
  subsequent calls are normal.
- `test_fail_next_n`: `fail_next_n(error, n=3)` — next 3 calls
  raise, 4th call succeeds.
- `test_fail_next_n_equals_fail_next`: `fail_next_n(error, 1)`
  behaves identically to `fail_next(error)`.
- `test_fail_next_n_zero_raises`: `fail_next_n(error, 0)`
  raises `LLMKitConfigurationError` ("n must be a non-bool integer >= 1").
- `test_responses_exception`: `responses={"complete": LLMKitRateLimitError(...)}`
  — every complete() raises. `record.raised_error` is set on each call.
- `test_responses_exception_callable`: callable returning
  an exception — method raises it, `record.raised_error` set.
- `test_async_complete`: `await mock.acomplete(...)` returns
  same response as sync.
- `test_async_stream`: `async for chunk in mock.acomplete_stream(...)`
  yields same chunks as sync.
- `test_async_embed`: `await mock.aembed(...)` returns same
  vectors as sync.
- `test_async_callable_response`: callable responses work
  with async methods.
- `test_capability_check`: `check_model_capability("mock/helmsman",
  COMPLETE_CAPABILITY, client)` returns True.
- `test_capability_check_embedding_model`:
  `check_model_capability("mock/compass", COMPLETE_CAPABILITY, client)`
  returns False.
