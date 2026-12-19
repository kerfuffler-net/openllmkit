# 040 -- Providers

Eight providers ship: Ollama, Anthropic, OpenAI, vLLM, Gemini,
openai-responses (the Responses wire, spec 116), the Mock
(testing) provider, and ONNX (local image embeddings). Each is a class implementing the
`LLMProvider` ABC. The canonical model-metadata shape and the
`format_schema` contract are shared; everything else is
provider-specific. The seam itself -- how to add a provider, the
registry, named instances -- is spec 060; this spec holds the
per-provider details for Ollama, Anthropic, and OpenAI (Gemini:
spec 103; Mock: spec 099; vLLM: spec 112; openai-responses:
spec 116; ONNX: spec 106). The Anthropic
whole-provider detail lives in its central spec --
[111 -- Anthropic Provider](111_anthropic_provider.md); the
section below keeps the seam-level summary and points there.

For model metadata, the `list_models_full()` method returns
`ModelInfo` records per the canonical shape defined in
[050 -- Canonical Model Metadata](050_model_metadata.md).

### Model facts: providers translate, the client composes (spec 050)

A provider never reads bundled or consumer model data and never takes a
consumer argument. Its translate function turns the native payload into a
partial live row: only the fields the API declared, plus the
capability-verdict fields (an `api_caps` overlay set, and
`api_caps_exhaustive` when the API's set is complete). The CLIENT passes
those rows through the one `resolve()` ladder (spec 050: live, bundled
exact, consumer exact, bundled family, consumer family, then `defaults` for
capabilities), field by field. `ProviderCapabilities` declares the
live sources: `supports_model_info_fetch` (single-model fetch) and
`supports_model_list` (the cached list call -- openai,
openai-responses, anthropic, gemini, ollama and vllm declare it).
The base
`list_models_full` default raises `LLMKitNotSupportedError` (a loud failure,
not an empty list). New model families are a DATA edit (an exact row or a
family-list row in the bundled JSON), never a code edit.

For `format_schema` behavior, see
[070 -- Configuration](070_configuration.md) under the `format_schema`
contract section.

## The `output_cap` parameter (the always-send cap, spec 050)

The cap rides `CompletionRequest.output_cap` (spec 102): the public `complete`/streaming signatures
take the request, and the private template methods
(`_do_complete`/`_aop_complete`/`_do_acomplete`) carry the
`output_cap` parameter. The
client engine -- not the caller -- supplies it: on every call it
resolves the model through the client's resolved-row cache (first call
may fetch; `resolve_model_info` / `aresolve_model_info`, spec 050),
computes the default output cap from that row, and injects it as the explicit
`output_cap` keyword into the provider call (`_output_cap_kw` in
`client_engine.py`). The keyword is passed only when the client
holds a resolved row, so providers and test doubles without the
parameter never see it. A model that resolves to an honest `None` gets the
provider-level `fallthrough_max_tokens` (spec 050); no payload builder
reads the bundle. A caller's own `max_tokens` /
`max_completion_tokens` option replaces the injected cap (OpenAI
`convert.py`: "The default cap is always sent; a caller's
max_tokens replaces it").

## `ollama` -- `OllamaProvider`

- **Endpoints:** `/api/chat`, `/api/embed`, `/api/tags`, and
  `POST /api/show` (the single-model metadata fetch: one targeted
  `POST` per model id, used by `fetch_model_info` for the resolution
  ladder and by `list_models_full()`'s fan-out; never `list_models`'s
  single `/api/tags` call).
- **Env:** `OLLAMA_BASE_URL` (default `http://localhost:11434`).
- **Capabilities:** `complete` (chat), `embed`, `list_models`.
- **Notes:** Internally maps the canonical `Message` list to Ollama's
  `{"role": "user", "content": "...", "images": [...]}` shape.
  `format_schema` maps onto Ollama's `format` field's two real wire
  semantics (spec 105): `strict=True` -> the schema dict (grammar-
  enforced), `strict=False` / a plain dict -> the loose `"json"`
  free-form mode. On a Cloud model (the live ``model:cloud`` tag
  convention; the older ``-cloud`` id suffix is a legacy fallback)
  `format_schema` is gated at the provider boundary: the gate runs
  at the top of all four complete/stream variants, first statement
  (gate beats any later error) -- the sync variants call the sync
  gate, the async twins the async twin gate whose live step rides
  a worker thread; capability is PER-MODEL via the resolution
  ladder's live step / the bundled rows (spec 110), and the
  `structured_output=True` per-call override is the consumer's
  tested assertion. See
  [105 -- Structured Outputs](105_structured_outputs.md).
- **Embeddings:** uses `/api/embed` with `input: list[str]` (batch).
- **Streaming-with-tools:** supported. Ollama's `complete_stream()`
  accepts `tools=` and `tool_choice=` and forwards them to the API.
  Live testing on Qwen 3.6 and Kimi K2.7 cloud
  showed Ollama writes tool calls as text deltas rather than
  structured `ToolCall` events in `StreamChunk`. Structured tool
  call extraction is a model-level behavior, not a code-level error.
  `tool_choice` is forwarded via `_build_chat_payload` and honors
  the same OpenAI-compatible shapes (`auto`, `none`, `required`,
  `{"type": "function", ...}`).

## `anthropic` -- `AnthropicProvider`

> Whole-provider detail (translation, tools, structured outputs,
> sampling cache, errors, streaming, usage, prompt caching) lives
> in [111 -- Anthropic Provider](111_anthropic_provider.md) --
> the central home. The seam summary stays here.

- **Endpoint:** `POST https://api.anthropic.com/v1/messages`.
- **Env:** `ANTHROPIC_API_KEY` (required), `ANTHROPIC_BASE_URL`
  (optional, default `https://api.anthropic.com`).
- **Headers:** `x-api-key`, `anthropic-version: 2023-06-01`,
  `content-type: application/json`.
- **Capabilities:** `complete` (chat), `list_models`. **No `embed`.**
- **`list_models()`:** queries `GET /v1/models` live and returns the
  account-specific list of model IDs, sorted and deduplicated. The
  list rotates over time and varies by account (private previews,
  partner deployments, regional availability), so a hard-coded
  curated list was the wrong shape -- the live API is the source of
  truth. Errors: 401 -> `LLMKitAuthError`, 429 -> `LLMKitRateLimitError`,
  transport failures -> `LLMKitProviderError`.
- **`list_models_full()`:** returns the full JSON entries
  (id, display_name, max_input_tokens, max_tokens, capabilities)
  from `/v1/models`. Same backing HTTP call as `list_models()`;
  results are cached on the provider instance. The capabilities
  block enumerates new features (effort, thinking, image_input,
  structured_outputs, code_execution, etc.) but does NOT enumerate
  legacy sampling parameters. Useful for tooling that wants to
  introspect what a model supports; not used by the pre-flight check
  below (which uses the per-instance sampling cache).

### Live single-model fetch (the resolution ladder, spec 050)

Each provider DECLARES whether its API can report one model's
metadata on demand: `supports_model_info_fetch` (a
  `ProviderCapabilities` field -- one object
  carries every flag -- because it is a property of the
  provider's API surface). `fetch_model_info
(model_id)` is the implementation contract:

- **model absent from the server -> return `None`** (an honest
  negative -- the ladder continues to JSON);
- **transport/API failure -> RAISE the provider error** (the
  ladder catches, logs, degrades to JSON-only -- "couldn't
  check" never masquerades as "not there");
- a provider may memoize the transport call per model id (bounded,
  single-flight, TTL-read: an entry -- positive or 404 negative --
  older than the provider's TTL re-fetches; Ollama's is 300s) so a
  route swap does not re-pay the round trip within the window; this is
  transport memoization only -- the CLIENT owns the resolved-row cache and
  never caches a degraded (transport-failure) row.

**Ollama** implements it (declared `True`): a targeted single
  `POST /api/show` for the requested id -- never the N+1
  `/api/tags` fan-out `list_models_full()` pays. The base class
  default is `False` + `LLMKitNotSupportedError` (a typed error naming
  the capability; the ladder never calls an undeclared provider).

**Anthropic** implements it too (declared `True`): a
  single `GET /v1/models/{id}`; the server resolves aliases to the
  dated id. Same contract: 404 -> `None`, other failures raise,
  cached per requested id (bounded, single-flight).

**Gemini** implements it too (declared `True`): a single
  `GET /v1beta/models/{id}` (unknown id ->
  HTTP 404). Same contract: 404 -> `None`, other failures raise,
  cached per id (bounded at 256, a negative is never cached). The
  live entry carries `outputTokenLimit`, so `max_output_tokens` is no
  longer `None` through `resolve_model_info`.
- **Sampling-param pre-flight:** the provider keeps a per-instance
  runtime cache
  ``{model_id: {"supports_sampling": bool, "source": "seed" | "observed"}}``
  populated lazily per model. The seed is the resolved row's
  sampling-deprecated field (spec 050, schema 4; the engine passes the
  resolved row in), never a direct bundle read; observed 400s write
  entries stamped ``source: "observed"``. The cache is LRU-bounded. When
  `complete()` is called
  with `options={"temperature": N}` (or `top_p`, `top_k`):

  - Seed match or cache hit on a "doesn't support" entry -> raise
    `LLMKitNotSupportedError` with a hint pointing at 4.5/4.6 models and
    mentioning `effort`/`thinking`. **No HTTP call.**
  - Cache hit on a "supports" entry, or no seed/cache entry ->
    send the param.
    On a 400 with a sampling-deprecation message, the cache
    self-updates (`source: "observed"`) and subsequent calls fail
    fast.

  Result: the first call to a new model that rejects the param
  surfaces a 400 once; the second call is pre-flight rejected. After
  the first observation, no further HTTP round-trips for that model.
- **Translation:**
  - System message at index 0 is hoisted to the top-level `system` field.
  - User/assistant messages map to `content` blocks.
  - `ImageBlock` maps to Anthropic's `{"type": "image",
    "source": {"type": "base64", "media_type": ..., "data": ...}}`.
  - `TextBlock` maps to `{"type": "text", "text": ...}`.
  - ``options["max_tokens"]`` is required by Anthropic; when not set,
    the default comes from the one output-cap computation over the
    RESOLVED row (spec 050: the row's ``default_max_tokens`` >
    calculated from its window; the provider file's
    ``fallthrough_max_tokens`` only when no row resolves).
  - ``format_schema``: structured outputs are GA across the 4.5+ line
    (spec 105). Two strategies:
    - ``ResponseSchema(strict=True)`` -> the native
      ``output_config.format = {"type": "json_schema", "schema": {...}}``
      wire field (no beta header) on a structured-output-capable model.
      A model the resolved row marks as unsupported
      (``structured_output: false``) raises
      ``LLMKitConfigurationError``. The schema is validated client-side
      against the documented JSON Schema support list first (fail loud,
      naming the offending key), then ``additionalProperties: false``
      is auto-injected. No system-prompt nudge on the strict path.
    - ``ResponseSchema(strict=False)`` (or a plain dict) -> the
      best-effort "nudge": a JSON-shape instruction folded into the
      system prompt. No structured-output guarantee; the caller should
      validate the output.
    The current contract (strict raises on unsupported models,
    non-strict nudges) is natively supported via
    ``output_config.format`` on structured-output-capable models.
    See [105 -- Structured Outputs](105_structured_outputs.md) and
    [070 -- Configuration](070_configuration.md) for the full
    ``format_schema`` contract.
- **Response:** `{"text": resp["content"][0]["text"], ...}`.
- **Usage:** `usage.input_tokens`, `usage.output_tokens`.

## `openai` -- `OpenAIProvider`

- **Endpoint:** `POST https://api.openai.com/v1/chat/completions`,
  `POST https://api.openai.com/v1/embeddings`,
  `GET https://api.openai.com/v1/models`.
- **Env:** `OPENAI_API_KEY` (required), `OPENAI_BASE_URL` (optional,
  default `https://api.openai.com`).
- **Headers:** `Authorization: Bearer <api_key>`,
  `content-type: application/json`, optional `OpenAI-Organization`.
- **Capabilities:** `complete` (chat + vision), `embed`, `list_models`.
  Capability inference is **not hardcoded** in the provider:
  OpenAI's `/v1/models` is sparse, so its translate returns only the
  fields the API declares and the client's `resolve()` fills the rest
  from `data/openai_models.json` -- exact row first, then the
  ordered family list, then `defaults` (spec 050). A
  new OpenAI family (gpt-4.1-2025-08-05, whatever's next) is a
  DATA edit, not a code edit. OpenAI's chat endpoints all support
  function calling (`tool_use`) and JSON mode (`structured_output`)
  via the `defaults` block; reasoning models (a reasoning field
  on the resolved row, spec 050 -- whatever families the data names)
  support
  `thinking` and reject `max_tokens`. Legacy sampling parameters
  (`temperature`, `top_p`) are fully supported. `top_k` is NOT
  supported by OpenAI and is rejected with a typed
  `LLMKitConfigurationError` rather than silently
  dropped.
- **`format_schema` semantics:** three modes, in order of
  strictness:
  1. ``ResponseSchema(strict=True)``:
     translates to
     ``response_format={"type": "json_schema",
     "json_schema": {"name": ..., "schema": ...,
     "strict": true}}``. llmkit injects
     ``additionalProperties: false`` client-side on every object
     (the shared spec 093 walker -- OpenAI's strict-mode
     requirement). This is
     the canonical, contractually-binding structured-output
     mode.
  2. ``ResponseSchema(strict=False)`` (or a plain dict -- a dict
     IS the raw schema body, always non-strict; no magic-key
     extraction): translates to
     ``response_format={"type": "json_object"}`` -- the simple
     JSON-mode response_format. The schema body is NOT sent to
     OpenAI in non-strict mode; the model returns valid JSON
     but the library does not validate it against the supplied
     schema. (The implementation uses json_object for non-strict because
     OpenAI's json_schema mode only supports strict=True.)
  3. ``format_schema={"type": "json_object"}``: the dict is a
     raw non-strict schema body (as in mode 2); for OpenAI the
     outcome is the simple JSON-mode response_format, and the
     schema body is not sent.
- **Translation:**
  - System/user/assistant messages map directly (OpenAI uses the
    same role taxonomy as our canonical ``Message``).
  - ``TextBlock`` maps to ``{"type": "text", "text": ...}``.
  - ``ImageBlock`` maps to OpenAI's ``{"type": "image_url",
    "image_url": {"url": "data:<media_type>;base64,..."}}``.
- **Response:** first choice's message content as ``text``;
  ``finish_reason`` from the choice; ``usage`` mapped into the
  canonical shape (``input_tokens`` / ``output_tokens`` plus the
  extended fields -- ``cached_input_tokens``,
  ``cache_creation_input_tokens``, ``reasoning_tokens`` -- from
  the provider's token-detail blocks when present).

## Error mapping

The base class (`LLMProvider._http_error()`, the
`llmkit.provider_errors` mixin composed onto it) maps HTTP status
codes to typed errors;
the billing-detection algorithm and per-provider signal data are
specified in spec 090 and live in each provider's bundled JSON
`error_taxonomy` block (spec 050). Summary:

- 401/403 -> `LLMKitAuthError` (a 403 whose extracted primitives
  match the provider's `error_taxonomy` billing codes/phrases takes
  the billing face instead: `LLMKitQuotaError` -- the classifier
  runs on 403 the same as on 429)
- 402 -> `LLMKitQuotaError` (every provider, unconditionally)
- 429 -> `LLMKitQuotaError` only on a confident billing signal (structured
  code match or tight phrase match from the provider's JSON
  `error_taxonomy`); every other 429 -> `LLMKitRateLimitError`
  (fail-toward-retryable)
- everything else -> `LLMKitProviderError`

No billing identifier is hardcoded in provider code: structured
codes and phrases come from the JSON, raw-body scanning is banned
(phrase matches run on the error-message field only), and a 429
that matches neither stage is a `LLMKitRateLimitError`, never a
`LLMKitQuotaError`.

Provider-specific overrides:

- **OpenAI:** no `_http_error` override exists; the base default
  handles OpenAI's `error.code` via the shared extractor
  (``code`` then ``type``). The billing allowlist is the JSON
  `billing_codes` list (`insufficient_quota`,
  `credit_balance_exhausted`, the org/project spend- and
  usage-limit codes).
- **Anthropic:** `_http_error` classifies 429s via the shared
  extractor (`error.type`) against the JSON `billing_codes`
  (`billing_limit_error`, `over_limit_error`), and handles 400
  sampling-deprecation errors (returns `LLMKitNotSupportedError`). The
  SSE error handler sources the same two billing types from the
  same JSON block (spec 090, "Provider-specific overrides").
- **Ollama:** `_http_error` handles non-standard billing status
  codes: 402 is always `LLMKitQuotaError`; 403 is `LLMKitQuotaError` when the
  billing-phrase check matches the `error` string (the base maps
  403 -> `LLMKitAuthError`); 429s go through the base algorithm (phrase
  only -- Ollama has no billing codes).
- **Gemini:** 429s route to the base algorithm. Google exposes no
  distinct billing identifier for the consumer API and treats
  `RESOURCE_EXHAUSTED` as retryable, so Gemini's `error_taxonomy`
  carries empty `billing_codes`/`billing_phrases` lists and its
  429s are `LLMKitRateLimitError` under the current data (spec 090,
  "Gemini"). The override also maps prompt-safety blocks
  (`promptFeedback.blockReason`) to `LLMKitProviderError` ("prompt
  blocked: ...").

### `_is_reasoning_model` and `max_completion_tokens` (OpenAI)

OpenAI reasoning models (the resolved row's reasoning field,
see the OpenAI capabilities section) reject the legacy
`max_tokens` parameter name with a 400. The OpenAI payload builder reads the resolved row to detect these
models (never the bundle) and sends
`max_completion_tokens` instead of `max_tokens`. Non-reasoning
models (GPT-4o, GPT-4, etc.) accept `max_tokens` as before.
See `src/llmkit/providers/openai/convert.py` for the model pattern
list.


## `onnx` -- `OnnxProvider`

- **Not HTTP.** Local, in-process onnxruntime. No retries (deterministic local calls), no token usage (image counts); pricing comes from the resolved row (the bundled onnx rows carry zero -- a row field, not a code constant).
- **Config:** `model_dir` kwarg or `LLMKIT_ONNX_MODEL_DIR` env default; weights are EXTERNAL (llmkit ships no model bytes).
- **Capabilities:** image + text `embed`, `transcribe` (Whisper ASR), `speak`/`aspeak` (piper synthesis); `complete` raises `LLMKitNotSupportedError`.
- **Model knowledge is data:** preprocessing recipes live in `data/onnx_models.json`, keyed by model id.
- Full design: [106 -- ONNX Provider](106_onnx_provider.md).
