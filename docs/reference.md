# llmkit API reference

The public surface, hand-organized by concept. Every signature's
full semantics live in its docstring (the source is the truth);
this page is the map. For the CLI, see [cli.md](cli.md); for a
guided tour, [tutorial.md](tutorial.md).

Import the core from the package root:

```python
from llmkit import LLMClient, Message, Role
```

Specialist surfaces live in their own modules (no root
re-exports): the learner controls in `llmkit.density`;
JSON repair in `llmkit.json_repair` and `llmkit.json_parse`;
the provider ABC in
`llmkit.provider`; the Responses-wire provider (registry key
`openai-responses`) in `llmkit.providers.openai_responses`; the
local ONNX specialist (synthesis, transcription, embeddings) in
`llmkit.providers.onnx`; the mock test double in
`llmkit.providers.mock`; capability rendering in `llmkit.models`;
the provider list in `llmkit.providers`; logging in
`llmkit.diagnostics`. (A few specialist names are also root
re-exports for convenience — `parse_json`, `estimate_request`,
`TokenUsage` among them — documented in their concept sections
below.)

The package's `__all__` is the authoritative list of root re-exports.

---

## Clients

### `LLMClient(config | default_provider, default_model)`

The synchronous entry point. Fail-closed: no default
provider/model raises `LLMKitConfigurationError` — never a silent
fallback. Construct with a `ClientConfig` or the two shorthand
args.

```python
client = LLMClient(ClientConfig(
    default_provider="anthropic",
    default_model="anthropic/claude-sonnet-4-5-20250929",
))
```

- `complete(messages, *, model=None, options=None, format_schema=None, tools=None, tool_choice=None, seed=None, stop=None, retries=None, retry_budget=None, retry_backoff=None, reasoning=None, include_reasoning=None, structured_output=None) -> ChatResponse`
  — one chat completion with retry/backoff. `model` is a
  `"provider/model"` string; `None` = client default. All
  parameters after `messages` are keyword-only.
- `complete_stream(messages, *, model=None, options=None, format_schema=None, tools=None, tool_choice=None, seed=None, stop=None, retries=None, retry_budget=None, retry_backoff=None, reasoning=None, include_reasoning=None, structured_output=None) -> Iterator[StreamChunk]`
  — streaming completion; usage arrives on the final chunk
  (`stream_options.include_usage` is set for OpenAI automatically).
  Same per-call overrides as `complete()`.
  The trailing knobs are the reasoning/structured-output axes:
  `reasoning` (a level string or provider-shaped dict —
  resolved per provider/model via `llmkit.reasoning`;
  `LLMKitNotSupportedError` where the provider has no reasoning rows),
  `include_reasoning` (return the thinking text on the response),
  and `structured_output` (a per-call override of the model's
  declared structured-output behavior; refused with
  `LLMKitNotSupportedError` when the provider never declared the
  override capability). They apply only when non-`None`.
- `embed(texts, *, model=None, retries=None, retry_budget=None,
  retry_backoff=None, input_type=None) -> list[list[float]]` —
  text embeddings (`input_type`: None | "query" | "document", where
  the model entry supports one).
- `embed_images(images, *, model=None) -> list[list[float]]` —
  embeds raw image BYTES (the CLI does the path-to-bytes read
  itself).
- `transcribe(audio, *, model=None, language=None) -> TranscriptionResult | list[TranscriptionResult]` —
  audio transcription of raw audio BYTES or a list of them
  (local ONNX whisper models); a list in yields a list out.
- `speak(text, *, model=None, speed=None, volume=None,
  sentence_pause_s=None, comma_pause_s=None) -> SynthesisResult` —
  synthesize text to WAV audio bytes (local ONNX synthesis):
  no retries, no token usage. `model` is a `"provider/model"`
  string whose entry carries the synthesis task; `None` =
  `LLMKIT_SPEAK_MODEL`. `aspeak(...)` is the async twin.
- `acomplete(...)`, `acomplete_stream(...)` (and the async-native
  `AsyncLLMClient`) — the async twins; same signatures, same
  semantics.
- `list_models(provider=None) -> list[str]`,
  `list_models_full(provider=None) -> list[ModelInfo]` — the model
  catalog with capabilities/pricing.
- `ping(provider=None) -> PingResult` — liveness check.
- `get_provider(key)`, `swap_provider(key, instance)`,
  `invalidate_provider(key)` — provider-instance management.
- `record_usage(...)`, `reset_usage()` — usage/cost tracking.
- `close()` — release connection pools (context-manager
  supported).

### `ClientConfig`

Dataclass constructor: `default_provider`, `default_model`,
`default_embed_model`, `default_transcribe_model`,
`default_speak_model`,
`provider_configs` (named instances — run
two providers of the same type, e.g. two Ollama servers),
`cost_tracking` (default True; `pricing` overrides the bundled
tables), retry knobs (`default_retries` 3, `retry_budget` 30.0,
`retry_backoff` 0.5), `model_data_files` (consumer-provided
model-data JSON, list of paths or `{provider: [paths]}`, strict
schema-2, gap-fill only), `max_audio_bytes` (per-item transcribe
cap, default 50 MB), `max_message_bytes` (per-message byte cap;
`None` derives it from the model's context window),
`max_stream_text` (per-call aggregate streamed-text cap in
chars, bundled default; `None` = unbounded),
`model_data_dir` (when set, every `model_data_files` path must
resolve inside it). `ClientConfig.from_env()` reads
`LLMKIT_PROVIDER` / `LLMKIT_MODEL` / `LLMKIT_EMBED_MODEL` /
`LLMKIT_TRANSCRIBE_MODEL` / `LLMKIT_SPEAK_MODEL` explicitly.

### `parse_model(model_string)`

Split a `"provider/model"` string; raises on missing prefix.

## Messages

- `Message(role, content)` — a conversation turn. `role` is a
  `Role` enum (`SYSTEM`, `USER`, `ASSISTANT`, `TOOL`); `content` is a
  string or a list of content blocks.
- `TextBlock(text)`, `ImageBlock(...)`, `ToolUseBlock(...)`,
  `ToolResultBlock(...)` — typed content blocks for multimodal
  and tool conversations.

## Responses

- `ChatResponse` — `.text`, `.model`, `.provider`, `.usage`
  (canonical dict: `input_tokens`, `output_tokens`,
  `cached_input_tokens`, `cache_creation_input_tokens`,
  `reasoning_tokens`), `.raw` (provider payload), `.finish_reason`,
  `.stop_details` (provider-native stop details
  attached to refusal-class finishes alongside `finish_reason` — Anthropic
  populates it today; honest `None` where the provider reports
  none), `.tool_calls` (streaming-with-tools results).
- `StreamChunk` — one streaming event: `.text` (delta),
  `.final`, `.truncated`, `.usage` (on the final chunk),
  `.finish_reason` (final chunk only), `.tool_calls` (on the
  final chunk, streaming-with-tools), `.stop_details` (final
  chunk only — wherever `finish_reason` appears, `stop_details`
  appears beside it).
- `SynthesisResult` — `.audio` (the rendered WAV bytes),
  `.duration` (rendered length in seconds), `.sample_rate` (the
  container's rate); the request's knobs are not echoed on the result.
- `PingResult` — provider liveness.
- `TokenUsage` — the aggregated usage/cost accumulator read via
  `client.usage`: `input_tokens`, `output_tokens`, `cost_usd`,
  `by_model` (per-model `(id, in, out, cost)` breakdown), and
  the extended counters (`reasoning_tokens`, `cached_input_tokens`,
  `cache_creation_input_tokens`). Frozen/immutable — accumulation
  goes through `accumulated()` (pure) and `record_usage()`.

Cache fields are provider-honest: reported where the provider
reports them (Anthropic explicit read/write; OpenAI automatic
`cached_tokens`; Gemini explicit context cache; Ollama cloud
`prompt_eval_cached_count`), `None` where it doesn't (Ollama
local).

## Tools

- `Tool(name, description, parameters)` — a function schema
  (`parameters` is a JSON-Schema dict).
- `ToolChoice(mode, name)` — `"auto" | "none" | "required" |
  "tool"`, or pass the string / OpenAI-shaped dict directly.
- `ToolCall(id, name, arguments)` — extracted from a response's
  `tool_calls`.

## Structured output

- `format_schema=` — a JSON-Schema dict or a `ResponseSchema`
  on any complete/stream call. Providers without native support
  raise `LLMKitNotSupportedError`; no silent best-effort mode.
- `ResponseSchema(name, schema, strict)` — the typed,
  provider-portable constraint object (`strict=True` asks for the
  provider's strictest enforcement — OpenAI strict JSON-schema
  mode, Anthropic native `output_config.format`, Ollama grammar
  mode; `strict=False` falls back to free-form JSON where
  supported). A plain dict stays non-strict and unnamed.

## JSON parsing (model output)

- `parse_json(text) -> ParsedJson` (root re-export of
  `llmkit.json_parse`) — parse model text into a JSON object,
  repairing deterministically when needed. `ParsedJson` carries
  `data` plus the repair `steps` that were needed (empty when the
  text was clean). Raises `LLMKitJsonError` (naming the repair
  steps and a diagnosis) when nothing deterministic works.

## Token estimation (offline)

- `estimate_tokens(text, model=None, density_scale=None) ->
  TokenEstimate` — universal, offline, milliseconds.
  `TokenEstimate` carries `tokens`, `low`, `high`, `confidence`
  (`"model" | "family" | "universal"` — the calibration tier
that produced the estimate; `universal` is the honest flag
for unknown models).
  `density_scale`: caller-supplied per-model scale
  override (argument > bundled row > 1.0); feed observed
  actual/estimate ratios back for a self-calibrating estimator.
- `estimate_request(messages, *, tools=None, format_schema=None, model=None, density_scale=None) -> TokenEstimate`
  (root re-export) — the front door over `estimate_tokens`:
  serializes everything the provider will read (message text,
  tool-use input, tool-result text, tool definitions, the
  response schema) and estimates that text; images are ignored.
  With no `model` the result is the RAW estimate (scale 1.0) —
  the number to hand `record_actual` with the provider's
  reported input tokens.
- Density learning hooks (`llmkit.density`, the estimator's
  CLI-bench-facing feed — bench's `--json` calibration row is
  built on them): `record_actual(model, raw_estimate,
  actual_tokens)` feeds one (raw estimate, actual) pair to the
  learner; `learned_scale(model)` reads the scale the in-memory
  learner currently applies (None when it would not change the
  estimate); `bundled_scale(model)` reads the bundled density
  row (1.0 for unknown models), pure, learner-unaware.
  Learning is RAM-only and off by default
  (`set_learning(True)` opts in; `seed_scale`/`reset_learning`
  manage the prior and the pairs).
- `LLMProvider.exact_tokens(text)` — opt-in exact count where a
  real mechanism exists (OpenAI tiktoken, Anthropic count_tokens
  round-trip, Ollama loaded model); `LLMKitNotSupportedError`
  elsewhere. Calibration pairs (estimate, actual) are
  recorded by the client engine's learning path,
  not by `exact_tokens`. Reported usage from real responses
  stays authoritative for billing.

## Model metadata

- `ModelInfo` — the canonical per-model record: `context_window`,
  `max_output_tokens`, `capabilities`, `pricing`
  (`ModelPricing`: input/output/cached per-million), `tier`,
  `deprecated`, `raw`.
- `ModelInfoLookup` / `get_lookup(provider)` — the bundled
  per-provider data (`data/{provider}_models.json`), with
  `.lookup(id)`, `.prefix_set(key)`, `.prefix_matches(prefix,
  id)` (boundary-safe), `.capabilities_for(id)`.
- `render_capabilities(ModelInfo)` — human table.
- `list_providers()` — registry snapshot (key, is_stub, reason).
- `COMPLETE_CAPABILITY`, `EMBED_CAPABILITY` — the canonical
  capability-vocabulary keys.

## Errors

All inherit `LLMKitError`.

- `LLMKitConfigurationError` — bad client configuration: fail-closed
  construction, invalid retry knobs, unknown provider keys in named
  configs. Fix the setup, not the call.
- `LLMKitRequestError` — the request for THIS call failed its per-call
  validation (malformed messages, bad option values, unknown
  reasoning levels, bad model strings, schema-shape refusals): fix
  the input, never retry.
- `LLMKitRequestTooLargeError` — a request's content exceeds a size
  cap (oversize message or audio buffer), raised before any wire
  call. (The CLI edge reports its file caps as usage errors instead;
  this one is the library-side cap.)
- `LLMKitProviderError` — HTTP-shaped failure: `.provider`, `.status`,
  `.message`.
- `LLMKitAuthError` — 401/403; keys rejected.
- `LLMKitRateLimitError` — 429 (retryable).
- `LLMKitQuotaError` — billing/quota exhausted.
- `LLMKitUnavailableError` — a registered-but-unimplemented provider
  was called (the stub surface).
- `LLMKitMalformedResponseError` — a success-status response whose
  body was malformed or truncated (HTTP 200, unparseable payload —
  typically a dropped connection); transient: the retry loop treats
  it like any garbled transmission.
- `LLMKitStreamError` — mid-stream failure; `.partial_text` is
  attached every time.
- `LLMKitStreamTimeoutError` — read timeout between chunks.
- `LLMKitStreamTextOverflowError` — the caller's `max_stream_text` cap
  crossed (a caller-policy abort, never retried).
- `LLMKitLifecycleError` — a client used in the wrong lifecycle state
  (closed/closing client asked for a provider, sync `close()` on an
  async client); the config is fine, the client is in the wrong state.
- `LLMKitJsonError` — `parse_json` could not turn model text into a
  JSON object (see
  [JSON parsing](#json-parsing-model-output));
  carries the repair steps (`rungs`) tried and a `diagnosis`.
- `LLMKitNotSupportedError` (carries `.hint`) — the provider genuinely
  lacks the capability (`.provider`, `.capability`, `.hint`); never a
  silent approximate path.

## Providers (advanced)

`LLMProvider` is the ABC every provider implements: `complete`,
`complete_stream`, `embed`, `embed_images`, `exact_tokens`,
`transcribe`, `speak`, `acomplete`, `acomplete_stream`,
`atranscribe`, `aspeak`, `aembed`, `aembed_images`.
Implementing a custom provider and registering it is the
supported extension path; the HTTP/streaming machinery
(`llmkit.stream_template`, `stream_pump`, `stream_lifecycle`)
is internal and not part of the contract.

## Diagnostics

- `configure_logging(level)` — stderr handler wiring.
- `logger` — the library's logger.

## Environment variables

`LLMKIT_PROVIDER`, `LLMKIT_MODEL`, `LLMKIT_EMBED_MODEL`,
`LLMKIT_TRANSCRIBE_MODEL`, `LLMKIT_SPEAK_MODEL` — read explicitly by
`ClientConfig.from_env()` / the CLI; never implicit fallbacks in
library code. API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`GEMINI_API_KEY`, `OLLAMA_API_KEY`, `VLLM_API_KEY`) are read from
the environment only.
