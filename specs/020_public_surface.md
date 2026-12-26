# 020 -- Public Surface

The `llmkit` package exports a single primary class (`LLMClient`),
a canonical message/response shape, an error hierarchy, and streaming
and tool-calling primitives. The full
import surface is:

```python
from llmkit import (
    # Client
    LLMClient,
    AsyncLLMClient,         # async surface
    ClientConfig,           # config dataclass
    parse_model,            # "provider/model" splitter
    parse_json,             # one-call JSON ladder: returns ParsedJson(data, steps) -- ParsedJson imports from llmkit.json_parse; raises LLMKitJsonError)
    # Response types (the provider ABC is llmkit.provider.LLMProvider)
    ChatResponse,
    StreamChunk,
    Tool,
    ToolCall,
    ToolChoice,
    ResponseSchema,
    PingResult,
    TokenUsage,
    TranscriptionResult,   # onnx transcription
    SynthesisResult,       # onnx synthesis (WAV out)
    # Messages and content blocks
    Message,
    Role,
    TextBlock,
    ImageBlock,
    AudioBlock,
    MediaBlock,
    ToolUseBlock,
    ToolResultBlock,
    ContentBlock,
    # Model metadata (canonical shape; helpers live in llmkit.models)
    ModelInfo,
    # Token estimation (the learner controls live in llmkit.density)
    estimate_tokens,       # universal offline estimate -> TokenEstimate
    estimate_request,      # whole-request estimate (messages, tools, schema) -> TokenEstimate
    TokenEstimate,         # (tokens, low, high, confidence) dataclass
    # Capability vocabulary (canonical ModelInfo.capabilities keys)
    COMPLETE_CAPABILITY,    # capability key
    EMBED_CAPABILITY,       # capability key
    TRANSCRIBE_CAPABILITY,  # transcription capability
    IMAGE_GENERATION_CAPABILITY,  # generated images on the response face (spec 117)
    AUDIO_GENERATION_CAPABILITY,  # generated audio/music on the response face (the music door)
    # The speak task's own vocabulary (not a caps key; CAPABILITY_FIELDS
    # carries "audio_speak" -- the speak door's caps row)
    SPEAK_CAPABILITY,       # local synthesis
    # Env-var name constants (re-exported for CLI-layer import)
    LLMKIT_PROVIDER,        # "LLMKIT_PROVIDER" single source of truth
    LLMKIT_MODEL,           # "LLMKIT_MODEL"
    LLMKIT_EMBED_MODEL,     # "LLMKIT_EMBED_MODEL"
    LLMKIT_TRANSCRIBE_MODEL,  # transcription default
    LLMKIT_SPEAK_MODEL,     # synthesis default
    # Errors
    LLMKitError,
    LLMKitConfigurationError,   # fail-closed error callers must catch
    LLMKitJsonError,            # model text could not become a JSON object (.rungs, .diagnosis)
    LLMKitLifecycleError,       # a client used in the wrong lifecycle state (closed, closing, sync close with live async resources)
    LLMKitRequestError,         # per-call input validation -- fix your input, do not retry
    LLMKitRequestTooLargeError,  # an oversize message or audio buffer (a content error, not configuration)
    LLMKitProviderError,
    LLMKitAuthError,
    LLMKitRateLimitError,
    LLMKitQuotaError,
    LLMKitStreamError,            # streaming partial-text
    LLMKitStreamTimeoutError,     # per-event stream stall
    LLMKitStreamTextOverflowError,  # the caller max_stream_text cap fires (a caller-policy abort)
    LLMKitNotSupportedError,
    LLMKitMalformedResponseError,  # a 2xx whose body arrived malformed or truncated
    LLMKitUnavailableError,        # a registered-but-unimplemented provider (the stub surface)
)
```

For model-metadata helpers (translators, capability rendering),
import from `llmkit.models`. `ModelInfo` and `CAPABILITY_FIELDS`
live in `llmkit.model_info` (the sealed public face; the definitions live canonically in `llmkit.model_info_parse`, the zero-import leaf -- both import paths serve the same objects,
or use the root re-export of `ModelInfo` above); `llmkit.models`
exports only the helpers below and does NOT re-export
`ModelInfo`/`CAPABILITY_FIELDS`:

```python
from llmkit.models import (
    render_capabilities,
    translate_anthropic_entry,
    translate_ollama_entry,
    translate_openai_entry,
)
```

For env-driven construction of `ClientConfig`, use the
`ClientConfig.from_env()` classmethod instead of relying
on implicit env reads:

```python
from llmkit import ClientConfig, LLMClient
client = LLMClient(ClientConfig.from_env())
```

## `LLMClient`

### Thread safety

`LLMClient` is safe to use concurrently from multiple threads
on the same instance. The contract:

- `complete()`, `complete_stream()`, `embed()`, `generate_image()`,
  `list_models()`, `list_models_full()`, `ping()` are all
  safe to call concurrently (`generate_image` rides the networked
  completion machinery). The provider's underlying
  `httpx.Client` is shared and is thread-safe by httpx's
  design contract.
- `embed_images()`, `transcribe()`, and `speak()` resolve
  through the same client machinery as `embed()`. The onnx
  routes are deterministic, retry-free, and usage-free; the
  gemini media doors ride the network (one typed wire call, the
  engine's no-retry lane kept). Each provider's own docstring
  names its face.
- The CLIENT owns the resolved-row cache and
  its single-flight lock. Providers keep only
  transport-level memoization and per-instance runtime state
  (e.g. the Anthropic sampling cache), each guarded by a
  per-instance `threading.Lock`, so the first concurrent
  call that misses the cache does a single HTTP fetch, not
  N parallel ones.
- The `TokenUsage` accumulator (`client.usage`) is
  lock-guarded **and immutable** (a frozen dataclass).
  Concurrent calls each have their usage recorded atomically
  via `record_usage()`, which atomically replaces `client.usage`
  with the result of the pure `TokenUsage.accumulated()` method.
  A read of `self.usage` after the calls return a consistent
  total; no in-place mutation path remains (accumulation goes
  through the pure `TokenUsage.accumulated()`).
- Provider access goes through the single public
  `client.get_provider(key)` .
  The `_providers` dict stays private. A provider's
  `provider_key` class attribute is required — a
  provider without one raises `LLMKitConfigurationError` at
  construction instead of silently mis-routing logs to
  `llmkit.unknown`.
- `reset_usage()`, `invalidate_provider()`,
  `swap_provider()` mutate client state. Callers
  serializing these against in-flight calls should hold an
  external lock (or use them before/after a batch of
  concurrent calls).
- `close()` is not safe to call while other threads may
  still be using the client. Use `LLMClient` as a context
  manager and don't share a closed client across threads.
  After `close()`, `get_provider()` raises
  `LLMKitLifecycleError` (the client never reopens).
  `AsyncLLMClient.close()` is the sync
  close, but it raises `LLMKitLifecycleError` (before changing
  any state) while a provider holds a live async client;
  `await client.aclose()`
  / `async with` closes the full provider lifecycle (sync + async
  httpx clients). `swap_provider()` raises
  `LLMKitLifecycleError` once the client is closing.
  `get_provider`
  has a lock-free fast path (cache hit reads without the lock); the
  lock is held only on the miss/build path.

```python
class LLMClient:  # constructor lives on ClientMixin (llmkit.client.base)
    def __init__(
        self,
        config: ClientConfig | None = None,   # the config dataclass
        *,
        # Every kwarg defaults to the _UNSET sentinel: a passed
        # value (even None) overrides the config field; omitted
        # keeps it. The DEFAULTS live on ClientConfig, not on this
        # signature.
        default_provider: str | None = _UNSET,   # LLMKIT_PROVIDER env var
        default_model: str | None = _UNSET,      # LLMKIT_MODEL env var
        default_embed_model: str | None = _UNSET, # LLMKIT_EMBED_MODEL env var
        default_transcribe_model: str | None = _UNSET,
        default_speak_model: str | None = _UNSET,   # LLMKIT_SPEAK_MODEL env var
        provider_configs: dict | None = _UNSET,   # override per-provider config
        cost_tracking: bool | None = _UNSET,      # track per-call cost
        pricing: dict | None = _UNSET,            # custom pricing table: the caller's EXPLICIT TOP resolve() rung; usage recording reads ModelInfo.pricing from the resolved row
        default_retries: int | None = _UNSET,
        retry_budget: float | None = _UNSET,      # seconds
        retry_backoff: float | None = _UNSET,
        model_data_files: dict | list | None = _UNSET,  # consumer model-data files
        max_audio_bytes: int | None = _UNSET,
        max_message_bytes: int | None = _UNSET,
        model_data_dir: str | None = _UNSET,
        confine_model_data: bool | None = _UNSET,
    ): ...

    def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,             # "provider/model-name"
        options: dict | None = None,          # temperature, max_tokens, ...
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,      # tool calling
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # deterministic sampling
        stop: list[str] | None = None,        # stop sequences
        retries: int | None = None,           # override default_retries
        retry_budget: float | None = None,    # override retry_budget
        retry_backoff: float | None = None,   # override retry_backoff
        reasoning: str | dict | None = None,  # "off" | "on" | "max" or {"effort": ...}
        include_reasoning: bool | None = None,  # surface the thinking text
        structured_output: bool | None = None,  # consumer override (per-call axis; the model fact is the resolved row's structured_output)
    ) -> ChatResponse: ...

    def complete_stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        options: dict | None = None,
        format_schema: dict | ResponseSchema | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | str | dict | None = None,
        seed: int | None = None,             # deterministic sampling
        stop: list[str] | None = None,        # stop sequences
        retries: int | None = None,
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
        reasoning: str | dict | None = None,
        include_reasoning: bool | None = None,
        structured_output: bool | None = None,  # consumer override (per-call axis), same as complete()
    ) -> Iterator[StreamChunk]: ...

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,             # must support embeddings
        retries: int | None = None,           # retry override
        retry_budget: float | None = None,    # retry override
        retry_backoff: float | None = None,   # retry override
        input_type: str | None = None,        # None | "query" | "document" (asymmetric prefixes; provider must declare supports_embed_input_type, else LLMKitNotSupportedError)
    ) -> list[list[float]]: ...

    def embed_images(
        self,
        images: list[bytes],                  # raw image bytes
        *,
        model: str | None = None,             # "onnx/<model-id>"
    ) -> list[list[float]]: ...               # unit-normalized vectors

    def transcribe(
        self,
        audio: bytes | list[bytes],           # raw audio; oversize -> LLMKitRequestTooLargeError
        *,
        model: str | None = None,             # provider-generic (onnx, gemini)
        language: str | None = None,
    ) -> TranscriptionResult | list[TranscriptionResult]: ...

    def speak(
        self,
        text: str,
        *,
        model: str | None = None,             # provider-generic (onnx, gemini)
        speed: float | None = None,           # 1.0 = native pace; 2.0 = twice as slow
        volume: float | None = None,          # 1.0 = native loudness
        sentence_pause_s: float | None = None,
        comma_pause_s: float | None = None,   # silence at commas
        voice: str | None = None,             # selectable voice (fixed-voice engines refuse typed)
    ) -> SynthesisResult: ...                 # WAV bytes (RIFF/PCM)

    def generate_image(
        self,
        text: str,                            # the generation prompt
        *,
        model: str | None = None,             # must declare image_output
        options: dict | None = None,          # the provider's known option set; unknown keys refuse typed
        retries: int | None = None,           # completion-family retry overrides
        retry_budget: float | None = None,
        retry_backoff: float | None = None,
    ) -> ChatResponse: ...                    # generated media on .media

    def list_models(self, provider: str | None = None) -> list[str]: ...

    def list_models_full(
        self,
        provider: str | None = None,
 ) -> list[ModelInfo]: ...                # with capabilities

    def resolve_model_info(                  # the resolution-ladder entry point
        self,
        model_id: str,
        provider: str | None = None,        # defaults to default_provider; the id may carry
    ) -> ModelInfo | None: ...              # a provider/ prefix, resolved by the same splitting
                                             # _resolve uses. Resolve-once: the (provider, id)
                                             # pair caches on the client instance; the FIRST call
                                             # may fetch over the network; only a successful resolved
                                             # row is cached -- a fetch-failure degrade row is
                                             # marked and not cached, so the next call retries.

    def ping(self, provider: str | None = None) -> PingResult: ...
                                                # health check
    def reset_usage(self) -> None: ...
    def invalidate_provider(self, key: str) -> None: ...
    def swap_provider(self, key: str, instance: LLMProvider) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "LLMClient": ...
    def __exit__(self, *exc) -> None: ...
```

`LLMClient` is the only object most callers need. Construct one
per process and reuse. Provider instances are lazily built on first
use and cached on the client.

## Messages

```python
class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"            # carries tool results

@dataclass
class TextBlock:
    text: str

@dataclass
class ImageBlock:
    data: bytes
    media_type: str = "image/png"

@dataclass
class AudioBlock:
    data: bytes
    media_type: str = "audio/wav"

@dataclass
class ToolUseBlock:           # assistant's tool calls
    id: str
    name: str
    input: dict
    provider_data: dict | None = None   # vendor data echoed back (Gemini 3 thoughtSignature); copy from ToolCall.provider_data

@dataclass
class ToolResultBlock:        # tool results
    tool_call_id: str
    content: str
    is_error: bool = False

ContentBlock = TextBlock | ImageBlock | AudioBlock | ToolUseBlock | ToolResultBlock

@dataclass
class Message:
    role: Role
    content: str | list[ContentBlock]

    def __post_init__(self):
        # Pure normalization, never raises. Valid
        # role strings are coerced to Role; invalid roles and
        # malformed content are stored as given and validated at
        # the API boundary (validate_messages).
        ...
```

**Canonical rules (enforced at the API boundary):**

Every client method taking ``messages`` calls
``validate_messages()`` first and raises
``LLMKitRequestError`` (per-call input validation;
naming the failing index) before
provider resolution:
- A `Message` with `content: str` is a single text part.
- A `Message` with `content: list[ContentBlock]` is a multi-part message.
- The system role should appear at most once, at index 0. Providers may
  relax this; the router does not enforce it.
- The assistant role is for returned messages only -- callers do not
  normally construct them, but the type allows it for round-tripping
  multi-turn histories.
- Tool-call graph: call ids are unique within one assistant turn, and
  every `ToolResultBlock` must match a preceding open `ToolUseBlock`
  by id (results arrive only after their call); every open call must
  CLOSE -- a history that ends with an unanswered `ToolUseBlock`
  refuses typed (cross-turn id reuse is legal: matching is per-turn).
- Additional boundary refusals the shipped validator enforces:
  empty string or empty list content refuses for every role;
  placement is typed -- a `ToolResultBlock` is legal only in
  `Role.TOOL`, a `ToolUseBlock` only in `Role.ASSISTANT`;
  `Role.SYSTEM` content is TextBlock-only; media blocks carry
  `bytes` data plus a `media_type` string.
- `ToolUseBlock.input`/`.provider_data`, `Tool.parameters`, and
  `Tool.provider_options` must carry string keys at every level and be
  JSON-serializable (the wire dumps each verbatim).

## `ChatResponse`

```python
@dataclass
class ChatResponse:
    text: str = ""                            # primary completion
    raw: dict = field(default_factory=dict)   # provider-native response
    model: str = ""                           # model actually used
    provider: str = ""                        # provider key
    usage: dict | None = None                 # canonical keys: types.CANONICAL_USAGE_KEYS (input_tokens, output_tokens, cached_input_tokens, cache_creation_input_tokens, reasoning_tokens)
    finish_reason: str | None = None
    reasoning: str | None = None              # thinking text, where the provider returns it
    reasoning_info: ReasoningInfo | None = None  # set only when a reasoning level was requested
    tool_calls: list[ToolCall] = field(default_factory=list)  # tool calling; graph invariants above
    stop_details: dict | None = None          # provider-native stop details beside finish_reason (refusal category/explanation; None where the provider reports none)
    media: list[MediaBlock] = field(default_factory=list)  # generated media (spec 117); empty = the turn carried none
```

`ReasoningInfo` (frozen dataclass, `llmkit.types`): `requested` (the caller's
level: "off"/"on"/"max" or the dict form), `native` (the provider-native
setting actually sent), `exact` (False when the level was DEGRADED, e.g. "off"
on a model that cannot disable thinking), `rung` (the resolved row's provenance:
live / bundled-exact / consumer-exact / bundled-family / consumer-family / `defaults`, or `provider` when the fallback is the provider's own declared default profile), for reasoning, the provider's
declared default profile is the fallback),
`tokens` (provider-reported reasoning
token count, None when not reported). Streaming: the FINAL,
non-truncated chunk of a stream opened with a reasoning level also
carries `reasoning_info` (`StreamChunk.reasoning_info`); every
other stream chunk carries `None` there.

## Errors

```python
class LLMKitError(Exception): ...              # base

class LLMKitProviderError(LLMKitError):
    """Provider returned an error response or HTTP failure."""
    def __init__(self, provider: str, status: int | None, message: str): ...

class LLMKitAuthError(LLMKitProviderError): ...            # 401/403
class LLMKitRateLimitError(LLMKitProviderError): ...       # 429
class LLMKitQuotaError(LLMKitProviderError): ...           # billing exhaustion (402, or a billing-signature 429)

class LLMKitNotSupportedError(LLMKitError):
    """Provider does not implement this capability."""
    def __init__(self, provider: str, capability: str, hint: str = ""): ...

class LLMKitConfigurationError(LLMKitError):
    """Client configuration is invalid (bad values, malformed model data, no model named)."""
    ...

class LLMKitJsonError(LLMKitError):
    """parse_json could not turn model text into a JSON object. Carries .rungs and .diagnosis."""
    ...

class LLMKitLifecycleError(LLMKitError):
    """A client was used in the wrong lifecycle state."""
    ...

class LLMKitRequestTooLargeError(LLMKitRequestError):
    """A request's content exceeds a size cap (oversize message or audio buffer)."""
    ...

class LLMKitMalformedResponseError(LLMKitProviderError):
    """A success-status response whose body was malformed or truncated."""
    ...

class LLMKitUnavailableError(LLMKitError, NotImplementedError):
    """A registered-but-unimplemented provider was called (the stub surface)."""
    ...
```

`LLMKitConfigurationError` is raised by `ClientConfig.validate()` (negative retry
settings), by `ClientMixin.__init__` for malformed model-data configuration, and at call
time when a call names no model and the client has no default. It is the canonical error
for "the client is misconfigured" — callers catching it can detect configuration issues
distinct from provider errors.

`LLMKitMalformedResponseError` marks a success-status response whose body was
malformed or truncated -- transient by nature (the retry loop retries it like a
garbled transmission); a VALID-JSON body with the wrong shape stays a plain
`LLMKitProviderError`. `LLMKitUnavailableError` is the registered-but-unimplemented
stub provider's call-time refusal, deliberately two parents: `LLMKitError` keeps the
documented catch-contract true for every raise in the library, and
`NotImplementedError` keeps the pin-style catch and the not-implemented meaning.

Provider error message text rides a 2000-character cap (`MAX_ERROR_MESSAGE_CHARS`, applied by
`_cap_error_message` at the errors layer -- `llmkit.provider` and the Anthropic SSE parser import the
same cap). The truncation marker (`... [truncated N chars]`) rides inside the cap, so a truncated
read is never invisible.

`parse_json(text)` (module `llmkit.json_parse`) runs the whole salvage ladder (strip fence, decode, salvage,
repair) and returns `ParsedJson(data, steps)`: `steps` names every ladder step that fired (empty when the text
parsed clean), so a repair is never invisible. A strict mode refuses the ladder entirely
(`strict=True`: only a clean in-line JSON object passes -- no fence stripped, no prose skipped, no repair rung). Dict only: a top-level array or scalar raises `LLMKitJsonError`,
as does hopeless text (`.rungs` = what was tried, `.diagnosis` = why it failed). Consumers that own their own
policy compose from the granular functions in `llmkit.json_repair` (`strip_fence`, `decode_first_object`,
`salvage_object`, `repair_json`, `diagnose_json`), which stay public there.

`LLMKitLifecycleError` is raised when a closed or closing client is asked for a provider, when a provider
is swapped into a closing client, and when an async client's sync `close()` would leak live async resources
(use `await aclose()`). The configuration is fine; the client is in the wrong state. Calls that name no
provider, or an unknown provider raise `LLMKitConfigurationError` (never a bare
`ValueError`); a MALFORMED model string (no prefix, empty parts) raises
`LLMKitRequestError` (per-call input validation). The CLI maps `LLMKitConfigurationError` to
the usage exit code.

`LLMKitRequestTooLargeError` is raised before any wire call when a message exceeds the
per-message cap (`ClientConfig.max_message_bytes`, derived from the context window by
default) or an audio buffer exceeds `ClientConfig.max_audio_bytes`. The client is
configured correctly; this input is too big, so it is not a configuration error.

`LLMKitNotSupportedError` is what `AnthropicProvider.embed()` raises. Its
`hint` points to a provider that does support it (e.g.
`"use ollama/<model> or openai/<model>"`).

The full taxonomy of transport errors collapses to a single
`LLMKitProviderError`. The per-error-type breakdown (timeout, connect,
reset) does not exist; a downed daemon is
`LLMKitProviderError(provider, status=None, "transport error: ...")`.

## `complete_stream`

Streaming completion. Returns a **sync iterator** of `StreamChunk`
objects, one per provider event. Each chunk carries an incremental
text delta; the caller concatenates the deltas to reconstruct the
full response.

```python
from llmkit import LLMClient, Message, Role, StreamChunk

# fail-closed config. No implicit mock default — pass an
# explicit provider/model (or set LLMKIT_PROVIDER / LLMKIT_MODEL).
client = LLMClient(default_provider="mock", default_model="mock/helmsman")
stream = client.complete_stream(
    [Message(Role.USER, "Tell me a story")],
    model="anthropic/claude-haiku-4-5-20251001",
)
for chunk in stream:
    if chunk.text:
        print(chunk.text, end="", flush=True)
    if chunk.finish_reason:
        # Final chunk. May carry usage; may not (provider-dependent).
        if chunk.usage:
            print(f"\n[usage: {chunk.usage}]")
```

### `StreamChunk`

```python
@dataclass
class StreamChunk:
    text: str = ""                            # incremental text delta
    raw: dict = field(default_factory=dict)   # provider-native event
    finish_reason: str | None = None          # terminal chunk, when a reason was reported (None on the truncated marker)
    usage: dict | None = None                 # set on the FINAL chunk, if reported
    tool_calls: list[ToolCall] = field(default_factory=list)
    truncated: bool = False                   # the stream cut without its terminator; never beside a finish_reason
    final: bool = False                      # set on the terminal chunk (natural stream end)
    reasoning: str | None = None             # thinking delta (Ollama today); carried whenever
                                             # include_reasoning is not False (None preserves)
    reasoning_info: ReasoningInfo | None = None  # stamped on the FINAL, non-truncated
                                                 # chunk of a stream opened with a reasoning
                                                 # level; None everywhere else
    stop_details: dict | None = None          # set on the FINAL chunk beside finish_reason
                                             # (refusal category/explanation; None where the
                                             # provider reports none)
```

`text` is the **delta** since the previous chunk, not a cumulative
re-send. The caller accumulates: ``full = "".join(c.text for c in stream)``.

`finish_reason` is `None` for all but the final chunk. The final
chunk carries ``finish_reason`` when a terminator frame reported
one, normalized across providers to one vocabulary: `"stop"` |
`"length"` | `"tool_calls"` | `"content_filter"`; the truncated
marker and a ``[DONE]`` whose frames never carried a reason arrive
as `final=True` with `finish_reason=None`. The provider-native value stays
in `raw`. Gemini and Ollama report a plain stop even on a tool turn,
so a response carrying tool calls normalizes to `"tool_calls"`; an
unknown native value raises `LLMKitProviderError` carrying the raw
value (``raw_finish_reason``; no silent pass-through) — a provider
that shipped new vocabulary registers it at runtime with
`llmkit.finish_reason.register_native`. Provider-by-provider
notes on `usage` reporting (`output_tokens` is always the billed
total, `reasoning_tokens` the thinking subset):

- **Anthropic:** always emits the final `usage` block in `message_delta`
  when the response is generated normally; no opt-in flag needed.
  (`stream_options={"include_usage": True}` is an OpenAI-ism and is
  rejected by Anthropic with HTTP 400.)
- **OpenAI:** requires `stream_options={"include_usage": True}` in the
  request body to get the final `usage` block. The default behavior
  of `complete_stream` sets this for the caller.
- **Ollama:** reports token usage on the final ``done: true``
  snapshot when the model populates ``prompt_eval_count`` /
  ``eval_count`` (which is the default for most Ollama models
  with stats enabled). For older or non-stats-enabled models
  the final chunk has no usage.

`truncated` signals that the stream ended without
a natural termination event -- usually because the connection was
cut, the server stalled, or the model hit `max_tokens` mid-stream.
When `True`:

- `finish_reason` is `None` (the stream did not reach its natural end).
- Any buffered tool calls the model committed to before the cut are
  flushed on the truncated chunk's `tool_calls` list, so the caller
  can act on them rather than silently losing the work.
- `text` is `""` (the truncated marker chunk is empty by
  construction; the partial text already streamed was yielded as
  prior chunks, and the recovery path for it is
  `LLMKitStreamError.partial_text`, not `chunk.text`).

The default is `False`; a clean stream produces no `truncated=True`
chunk. Consumers that need to distinguish a complete 0-token response
from a truncated one can check `chunk.truncated` on the final chunk.

`raw` is the provider-native event payload -- useful for debugging
or for callers that need fields `llmkit` doesn't surface (logprobs,
tool calls, citations).

### Sync-first, with an optional async surface

`llmkit` is sync-first (`httpx.Client` for the sync path,
`httpx.AsyncClient` for the async path). Sync codebases that adopt
the library work as-is. An async surface (`AsyncLLMClient` with
`acomplete`, `acomplete_stream`, `aembed`, `aembed_images`,
`atranscribe`, `aspeak`, `agenerate_image`) provides
the same shape (`agenerate_image` rides the networked, retried
completion machinery; the ONNX routes are deterministic local
calls, no retry loop by design). The
blocking `list_models` / `list_models_full` / `ping` /
`resolve_model_info` live on the sync client only (`SyncIOMixin`).
`AsyncLLMClient` (`AsyncIOMixin`) carries worker-thread async twins
-- `alist_models`, `alist_models_full`, `aping`, `aresolve_model_info`
-- each running the one private implementation on the shared core
in a worker thread (`asyncio.to_thread`) so locks, caching, and error
handling stay in a single place. The blocking spellings are not on the async client; the
async surface rides the async client's own methods.
Sync generators compose
naturally with the existing call sites:

```python
# Works in any sync context: scripts, REPL, batch jobs.
for chunk in client.complete_stream(messages, model="..."):
    ...
```

The async equivalent uses `async for`:

```python
async for chunk in async_client.acomplete_stream(messages, model="..."):
    ...
```

### What streaming does NOT support

- **Image inputs.** `Message.content` may carry image blocks, and
  streaming works with vision-capable models (Claude, GPT-4o, LLaVA),
  but the image is sent up front in the first event; no
  streaming-specific image handling.
- **`format_schema`.** Works with streaming where the provider
  supports it. For each provider the behavior is the same as
  non-streaming; the structured-outputs and configuration
  specs carry per-provider detail. Anthropic `strict=True` is natively
  supported (the `output_config.format` wire field) on structured-
  output-capable models; `strict=False` still uses the system-prompt
  nudge. Ollama `strict=True` sends the schema dict; a plain dict or
  `strict=False` sends loose `"json"`; a cloud-tagged model with
  `format_schema` and no `structured_output=True` override raises
  `LLMKitNotSupportedError`.

### Error handling

- **Pre-stream errors** (auth, quota, 4xx, 5xx, network) raise
  from the call to `complete_stream()` itself, before iteration
  starts. Same exception types as `complete()`.
- **Mid-stream errors** (rare; connection drop, server-side error
  after the response began) raise from the iterator. The library
  wraps mid-stream errors in `LLMKitStreamError`,
  which carries a `partial_text` attribute containing the text
  accumulated before the failure, whole (the recovery payload is
  content, not an error message: it never rides the error-message
  cap, and capping the recovery copy protects nothing -- the caller
  already received every chunk in the buffer on the wire before the
  wrap).

  `LLMKitAuthError`, `LLMKitRateLimitError`, `LLMKitNotSupportedError`, and
  `LLMKitQuotaError` pass through the stream wrapper **unwrapped**
  so callers can catch them specifically (e.g. `except LLMKitAuthError`).
  `LLMKitStreamTimeoutError` and mid-stream `LLMKitStreamError` are returned as
  the SAME exception object with the session's `partial_text`
  attached in place (same-object attach, never a
  reconstruction). All other mid-stream
  exceptions are wrapped in `LLMKitStreamError` with
  `partial_text` populated. Callers can access `e.partial_text` on a
  `LLMKitStreamError` to recover the partial response:

  ```python
  try:
      for chunk in client.complete_stream(messages, model="..."):
          ...
  except LLMKitStreamError as e:
      print(f"Partial text: {e.partial_text}")
  except LLMKitAuthError as e:
      # mid-stream auth failure (passes through unwrapped)
      ...
  ```

  `LLMKitStreamError` is a subclass of `LLMKitProviderError`, so existing
  `except LLMKitProviderError` handlers continue to work for wrapped errors.

### CLI integration

- `llmkit complete --stream "Tell me a story"` -- chunks go to
  stdout, flushed as they arrive. Default is non-streaming.
- `llmkit chat --stream` -- REPL starts with streaming on.
  The `/stream on|off` slash-command toggles for the next call.
  Status shown as `stream: on` or `stream: off` in the prompt.

## Tool calling

Provider-agnostic tool / function calling. The caller declares a
list of `Tool` objects (name, description, JSON-Schema parameters),
the model emits one or more `ToolCall` invocations, the caller
executes them locally and feeds the results back in a follow-up
`complete()` call.

### `Tool`, `ToolCall`, `ToolResult`

```python
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict = field(default_factory=dict)  # JSON Schema for the tool's arguments
    provider_options: dict[str, Any] | None = None  # per-provider extension namespace
```

`provider_options` is the per-provider extension namespace for
vendor-specific knobs that don't belong on the canonical Tool shape.
Each provider reads the keys it understands and ignores the rest.
This is the canonical extension point — future provider-specific
tool options go here, not as new top-level fields on Tool.

Example provider option: `provider_options={"eager_input_streaming": True}`
sets `eager_input_streaming: true` on the Anthropic tool definition,
disabling server-side JSON buffering of tool arguments during
streaming. Ignored by OpenAI and Ollama providers.

```python
@dataclass
class ToolCall:
    id: str                                  # unique per call
    name: str                                # tool name
    arguments: dict = field(default_factory=dict)  # parsed from JSON; an empty dict on a call with no arguments
    provider_data: dict | None = None        # vendor data to echo back on the next turn (Gemini 3 thoughtSignature); None elsewhere
    truncated: bool = False                  # abnormal end: cut mid-flight, or a length-finish flush; False on every clean call

@dataclass
class ToolResultBlock:
    tool_call_id: str                        # matches ToolCall.id
    content: str                             # string result
    is_error: bool = False
```

The canonical shape is intentionally Anthropic-flavoured (flat
`name`/`description`/`parameters`, no `function` wrapper) because
that's the simplest. Each provider translates to its native shape:
OpenAI and Ollama wrap each `Tool` in
`{"type": "function", "function": {...}}`; openai-responses
carries the flat `function` dict (`type`/`name`/`description`/
`parameters`) on the Responses wire; Anthropic passes the
`Tool` through as-is.

### `ChatResponse.tool_calls`

`ChatResponse` gains a `tool_calls: list[ToolCall]` field (default
`[]`). The model may emit zero, one, or many tool calls in a single
response. The `text` field may be empty when the model emits only
tool calls (Anthropic does this routinely; the model expects the
caller to handle the tool call and may write a follow-up message
after seeing the results).

### `Role.TOOL` and tool messages

`Role` gains a `TOOL` value. A tool message carries a list of
`ToolResultBlock` (one per executed tool call) as its content:

```python
result_block = ToolResultBlock(
    tool_call_id=call.id,
    content=json.dumps(weather_data),
)
messages.append(Message(Role.TOOL, [result_block]))
```

The API-boundary validator (`validate_messages`)
enforces this: a `Role.TOOL` message must have a list of
`ToolResultBlock` as content.

### Multi-turn tool calling (the agent loop)

```python
# fail-closed config. Pass an explicit default (or env vars).
client = LLMClient(default_provider="anthropic", default_model="claude-haiku-4-5-20251001")
tools = [Tool(name="get_weather", description=..., parameters={...})]

messages = [Message(Role.USER, "What's the weather in Paris?")]
resp = client.complete(messages, model="anthropic/claude-haiku-4-5-20251001",
                       tools=tools)

# The model may emit one or more tool calls. We execute them
# locally and feed the results back.
while resp.tool_calls:
    # Add the assistant's turn (which contains the tool calls)
    # to the history.
    messages.append(Message(Role.ASSISTANT, [
        *([TextBlock(resp.text)] if resp.text else []),
        *[ToolUseBlock(id=call.id, name=call.name, input=call.arguments)
          for call in resp.tool_calls],
    ]))
    # Execute each tool call and collect results.
    results = []
    for call in resp.tool_calls:
        try:
            output = execute(call.name, call.arguments)
            results.append(ToolResultBlock(tool_call_id=call.id, content=output))
        except Exception as e:
            results.append(ToolResultBlock(
                tool_call_id=call.id, content=str(e), is_error=True,
            ))
    messages.append(Message(Role.TOOL, results))
    # Ask the model for the next turn.
    resp = client.complete(messages, model=model, tools=tools)

print(resp.text)  # the model's final answer
```

`llmkit` does NOT provide the agent loop. Callers wire it up
themselves. The library's job is to (a) translate `Tool` lists to
provider-native shape on the way in, and (b) parse provider-native
tool-call responses into `ChatResponse.tool_calls` on the way out.

### What tool calling does NOT support

- **Streaming with tools.** Supported by every shipping provider
  (Anthropic, OpenAI, Ollama, Gemini, vLLM, openai-responses). The
  base-class default in `provider.py` still raises for a provider
  that does not implement it.

- **Tool choice control.** Anthropic supports
  `tool_choice={"type": "tool", "name": "..."}` to force a
  specific tool; OpenAI supports `tool_choice="required"` to
  force at least one tool call. The canonical
  ``ToolChoice`` dataclass carries factory methods (``auto()``,
  ``none()``, ``required()``, ``tool(name)``); the
  raw-dict pass-through still works as a backward-compat
  shorthand. The dataclass also carries
  `disable_parallel_tool_use: bool = False` (the parallel-calls
  kill switch for providers that support the knob).

- **Parallel tool calls.** Models can emit multiple tool calls
  in one response. `ChatResponse.tool_calls` is a list, so
  callers handle this naturally; no special API needed.

- **Server-side tool execution.** The library does not execute
  tools. The caller wires up the `Tool.name -> handler` mapping
  and runs them locally.

## Streaming with tool calls

`complete_stream` wires streaming-with-tools through
the same canonical `Tool` and `ToolCall` shapes used in
non-streaming, with internal buffering of incremental JSON
arguments.

### Design

The caller passes `tools=` to `complete_stream` exactly as
to `complete`:

```python
stream = client.complete_stream(
    [Message(Role.USER, "What's the weather in Paris?")],
    model="anthropic/claude-haiku-4-5-20251001",
    tools=[Tool(name="get_weather", description=...,
                parameters={...})],
)
for chunk in stream:
    if chunk.text:
        print(chunk.text, end="", flush=True)
    if chunk.tool_calls:
        # One chunk per complete tool call. The arguments
        # dict is the parsed JSON; never a partial string.
        for call in chunk.tool_calls:
            execute(call.name, call.arguments)
```

A chunk's ``tool_calls`` is a list. The library buffers
internal state and emits a chunk with ``tool_calls`` only
when a tool call is **complete**:

- **Anthropic:** buffered through ``content_block_stop``,
  emitted on the ``message_stop`` final chunk.
- **OpenAI:** complete on the ``[DONE]`` terminator (NOT
  on the ``finish_reason: "tool_calls"`` chunk; the
  buffered tool calls are flushed at the end of the
  stream). OpenAI's tool-call deltas are not
  complete at the ``finish_reason`` chunk, so the
  library correctly buffers and emits on ``[DONE]``.

In between, no ``tool_calls`` are emitted; the caller doesn't
see partial JSON or know a tool is in flight. This is the
buffer-and-emit-complete strategy.

On a naturally-terminated stream, the final chunk carries the
same ``finish_reason`` as a non-streaming response (``usage``
where reported); the ``truncated`` contract covers the cut
faces. After the final chunk, the caller inspects
``stream.tool_calls`` (the last chunk's list) to discover all
tool calls the model emitted in this turn.

### Partial JSON parsing

Tool arguments stream as incremental JSON deltas (Anthropic
``input_json_delta`` events; OpenAI partial JSON in
``tool_calls[*].function.arguments``). To handle the edge
case of an incomplete tool call (e.g. ``max_tokens`` cuts the
argument off mid-stream), the library uses the
``partialjson`` PyPI package (MIT-licensed,
pure-Python) to parse partial JSON defensively. It is an
OPTIONAL dependency (the ``[streaming]`` extra): the hard
dependencies are ``httpx>=0.27`` and ``tiktoken>=0.7``.
Without the extra, streaming-with-tools raises
``LLMKitNotSupportedError`` with a ``pip install "openllmkit[streaming]"``
hint. (The published distribution is ``openllmkit``; the import
package is ``llmkit``.)

The tool call is only emitted when the JSON is valid
(i.e., the stream has closed for that block). Defensive
parsing is for the cut-off case; we don't emit partial
arguments to the caller.

### Per-tool streaming flags (Anthropic)

Latency-sensitive callers opt in per-tool via
``provider_options={"eager_input_streaming": True}``:
the Anthropic provider then sets ``eager_input_streaming: true``
on the tool definition, disabling server-side JSON buffering.
Callers that want partial JSON earlier (e.g. for very large tool
arguments) opt in per-tool. Without the option, the server
buffers (the safe default).

In streaming-with-tools, the caller never sees partial
JSON regardless of this flag -- the library buffers either
way. The flag's effect is on the wire (server-side vs
client-side buffering), not on the library's API.

### What streaming-with-tools does NOT do

- **Ollama streaming-with-tools.**
  Ollama sends complete tool calls in a single chunk (not
  incrementally like OpenAI). The library accumulates them and
  emits on the final chunk. All six providers (Anthropic, OpenAI,
  Ollama, Gemini, vLLM, openai-responses) support streaming with tools.

- **Partial tool-call exposure.** The caller does not see
  partial JSON arguments. The library buffers until the
  tool call is complete, then emits. If you need partial
  access (e.g. for progress indicators on huge tool calls),
  use ``complete()`` and poll the provider's API directly.

- **Mid-stream tool-choice changes.** ``tool_choice`` is
  fixed at the start of the call; changing it
  mid-stream is not supported.

### Errors

Pre-stream errors (auth, quota, 4xx/5xx, network) raise
from the call itself, before iteration. Mid-stream errors
(provider sends ``event: error`` on Anthropic, or a chunk
with an error on OpenAI) raise from the iterator. The
caller catches them like any other iteration error.

A normally-terminated stream ends with a final chunk carrying
``finish_reason`` when a terminator frame reported one. If the
model emits a tool call but the stream is cut off before
``message_stop`` (Anthropic) or ``[DONE]`` (OpenAI), the partial
tool call is NOT dropped. Instead, the library flushes any
buffered tool calls on the terminating ``truncated=True`` chunk
(``finish_reason=None``; the ``truncated`` contract).
