# 103 -- Gemini Provider

Native Google Gemini API provider for llmkit. Uses the Gemini REST API
directly (not the OpenAI compatibility shim) to access Gemini-specific
features: system instructions, safety settings, multimodal parts,
grounding, and native tool calling.

## Motivation

llmkit is growing to 5+ providers. Gemini is the first new provider
built on the spec 102 template methods. The non-streaming methods will
be trivial wrappers using `_do_complete`/`_do_acomplete`/`_do_embed`/
`_do_aembed`. Streaming will be a native implementation using the
shared `iter_sse_lines`/`aiter_sse_lines` utility from
`llmkit.stream_pump` (the W3 fold of the old `streaming_utils.py`; the
module also owns the pump/apump combinators Gemini's streams drive).

## API endpoints

Base URL: `https://generativelanguage.googleapis.com`

All endpoints use the `v1beta` API version.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/v1beta/models/{model}:generateContent` | Non-streaming completion |
| `POST` | `/v1beta/models/{model}:streamGenerateContent` | Streaming completion |
| `POST` | `/v1beta/models/{model}:embedContent` | Embeddings |
| `GET` | `/v1beta/models` | List models |
| `GET` | `/v1beta/models/{model}` | Get model info |

The model name is part of the URL path, not the request body
(`quote(model, safe="")` percent-encoding — every `/` and `:` in a
colon-tagged id ships encoded). Format:
`models/{model}` (e.g. `models/gemini-3.6-flash`).

## Authentication

API key via the `x-goog-api-key` header (preferred) or `?key=***` query
parameter. The provider uses the header.

```python
headers = {
    "x-goog-api-key": api_key,
    "content-type": "application/json",
}
```

Env var: `GEMINI_API_KEY` (read if `api_key` arg is not passed to the
constructor). No key is required for the mock provider, but the Gemini
provider requires one for real API calls.

Free tier: Available at https://aistudio.google.com/apikey. No credit
card required. Rate limited. Content submitted to the free tier is used
to improve Google's products.

## Provider class

```python
class GeminiProvider(LLMProvider):
    provider_key = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        stream_timeout: float = 900.0,
        stream_connect_timeout: float = 5.0,
        allow_insecure_http: bool = False,
        allow_custom_base_url: bool = False,
        **_unused: Any,
    ) -> None:
        # Fail-closed constructor: unknown kwargs raise TypeError at
        # construction (the base-class law), never at first call.
        # The base-url allowlist: only googleapis.com hosts (or
        # subdomains) and loopback hosts pass; any other host
        # refuses typed unless allow_custom_base_url=True (which
        # logs a warning).
        if _unused:
            raise TypeError(...)
        super().__init__(timeout=timeout, stream_timeout=stream_timeout,
                         stream_connect_timeout=stream_connect_timeout)
        self.api_key: str = api_key or os.getenv(GEMINI_API_KEY) or ""
        if not self.api_key:
            raise LLMKitConfigurationError("GEMINI_API_KEY is not set; ...")
        self.base_url = (
            base_url or os.getenv("GEMINI_BASE_URL")
            or "https://generativelanguage.googleapis.com"
        ).rstrip("/")
        # Validate-then-allocate: no eager httpx.Client; the subclass
        # validates config first, then creates the transport via
        # _init_client().
        self._fetch_info_cache: dict[str, ModelInfo] = {}  # transport memoization only (spec 050); the resolved-row cache is the CLIENT's
        self._fetch_inflight: dict[str, Any] = {}  # per-id single-flight map (spec 050)
        self._init_client()
```

(``GEMINI_API_KEY`` is the env var name constant; the live form of the
key check treats an empty string exactly like None.)

## Request translation

### Message → contents[]

Gemini uses `contents[]` with `role` and `parts[]` instead of
`messages[]` with `role` and `content`. The translation:

| llmkit | Gemini |
|--------|--------|
| `Message(Role.SYSTEM, "text")` | `systemInstruction: {parts: [{text: "text"}]}` |
| `Message(Role.USER, "text")` | `contents: [{role: "user", parts: [{text: "text"}]}]` |
| `Message(Role.ASSISTANT, "text")` | `contents: [{role: "model", parts: [{text: "text"}]}]` |
| `Message(Role.USER, [TextBlock, ImageBlock])` | `contents: [{role: "user", parts: [{text: ...}, {inlineData: {mimeType: ..., data: base64}}]}]` |

Role mapping:
- `Role.USER` → `"user"`
- `Role.ASSISTANT` → `"model"`
- `Role.SYSTEM` → extracted to `systemInstruction` (not in `contents`)
- `Role.TOOL` → `"user"` (Gemini's contents API accepts only `user` and `model`; tool-result messages carry `functionResponse` parts in a `user` turn)

### Content blocks → parts[]

| llmkit block | Gemini part |
|-------------|-------------|
| `TextBlock(text="hello")` | `{"text": "hello"}` |
| `ImageBlock(data=b"...", media_type="image/png")` | `{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(data).decode()}}` |
| `ToolUseBlock(id="1", name="search", input={...})` | `{"functionCall": {"id": "1", "name": "search", "args": {...}}}` |
| `ToolResultBlock(tool_call_id="1", content="result")` | `{"functionResponse": {"id": "1", "name": "...", "response": {"result": content}}}` |

### Tool definition

| llmkit | Gemini |
|--------|--------|
| `Tool(name="search", description="...", parameters={...})` | `{"functionDeclarations": [{"name": "search", "description": "...", "parameters": {...}}]}` |

Tool parameters pass through `_sanitize_gemini_schema` before the
declaration is wrapped. Two faces: boundary-metadata keys outside
Gemini's OpenAPI subset (`additionalProperties`, `patternProperties`,
`$schema`, `$ref`, `definitions`, `unevaluatedProperties`) strip
recursively and the dropped keys are logged on the module logger at
DEBUG; the semantic composition keys (`allOf`/`anyOf`/`oneOf`/`not`
and the `if`/`then`/`else` trio) raise `LLMKitRequestError` typed --
Gemini cannot express them, and stripping a composition key silently
changes what the schema means.

The ``properties`` value is a NAME map, not a schema object: its
keys are property names and ride VERBATIM (a parameter literally
named ``additionalProperties`` or ``oneOf`` is legal and reaches
Gemini); each item's VALUE walks as a schema and faces the
strip/compose law. Data-value keys (``const``/``default``/
``examples``) are VALUES, not schemas -- they ride verbatim whatever
their shape; ``dependentSchemas`` refuses as semantic composition
and ``$defs`` strips as boundary metadata.

A 200 body that parses to an array or scalar is a malformed
envelope: the shared transport's ``parse_json`` refuses a non-object
body typed, and the parse entries (chat, embed, media) carry the
same object gate as defense-in-depth below it.

### Tool choice

| llmkit ToolChoice | Gemini toolConfig |
|-------------------|-------------------|
| `ToolChoice.auto()` | `{"functionCallingConfig": {"mode": "AUTO"}}` |
| `ToolChoice.none()` | `{"functionCallingConfig": {"mode": "NONE"}}` |
| `ToolChoice.required()` | `{"functionCallingConfig": {"mode": "ANY"}}` |
| `ToolChoice.tool("search")` | `{"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["search"]}}` |
| a ToolChoice with `disable_parallel_tool_use=True` | refused (`LLMKitNotSupportedError`): Gemini's `functionCallingConfig` has no parallel-call switch; the flag is honored or refused, never dropped |

### Options → generationConfig

| llmkit options | Gemini generationConfig |
|----------------|------------------------|
| `options["temperature"]` | `generationConfig.temperature` |
| `options["max_tokens"]` | `generationConfig.maxOutputTokens` |
| `options["top_p"]` | `generationConfig.topP` |
| `options["top_k"]` | `generationConfig.topK` |
| `options["stop"]` | `generationConfig.stopSequences` |
| `options["seed"]` | `generationConfig.seed` (the first-class `seed=` argument rides the payload param and wins when both are set) |
| `options["thinkingConfig"]` | `generationConfig.thinkingConfig` (the spec-110 reasoning path rides it; `reasoning=` and a caller-supplied `options["thinkingConfig"]` conflict — refused) |
| `reasoning=` (spec 110) | sets `generationConfig.thinkingConfig` AND injects `includeThoughts: true` into it — thought parts only come back when included |
| `options["safety_settings"]` (snake_case) | top-level `safetySettings` on the request, NOT inside `generationConfig` (the camelCase `safetySettings` option is accepted too) |
| `format_schema` (strict and non-strict alike) | `generationConfig.responseMimeType = "application/json"` + `generationConfig.responseJsonSchema = schema` |
| `options["store"]` | top-level `store` on the request (data-for-training opt-in, passed through as-is; absent by default) |

Gemini's JSON mode is simpler than OpenAI's: set `responseMimeType`
to `"application/json"` and provide the schema. No strict/non-strict
distinction at the llmkit surface — the schema body is sent as-is in
either case.

**Unknown options are not silently dropped.** Any option key not in
the table above (and not `safety_settings`, which is passed through
raw) raises `LLMKitRequestError` naming the offending key and
listing the supported keys, so a typo'd option is visible rather than
quietly ignored. This mirrors the OpenAI provider's `_validate_options`
behavior. On top of the unknown-key check, `validate_option_types`
("gemini", options) fails loud on a non-numeric value for a known
numeric knob before the merge — a bad knob is the adapter's business,
never a raw server 400.

### format_schema handling

The wire field is **`responseJsonSchema`**, not `responseSchema`:
Gemini's OpenAPI-subset `responseSchema` field REJECTS
`additionalProperties` (HTTP 400, unknown field), so the
provider canonicalizes the schema (`canonicalize_format_schema`)
and sends the schema body as-is via `responseJsonSchema`, which takes
the JSON Schema without the subset restriction. Strict and non-strict
alike — there is no llmkit-side injection of
`additionalProperties: false` for Gemini (unlike the OpenAI/Anthropic
strict paths): the schema body is passed through unchanged.

Gemini does NOT need `_inject_additional_properties_false` — the
schema rides as-is.

A named `ResponseSchema` rides its `name` as the schema body's
`title` (added when absent; a caller's own `title` wins). No
`strict`-driven wire difference exists on this provider.

## Response translation

### generateContent response → ChatResponse

```json
{
  "candidates": [{
    "content": {"role": "model", "parts": [{"text": "response"}]},
    "finishReason": "STOP",
    "safetyRatings": [...]
  }],
  "usageMetadata": {
    "promptTokenCount": 5,
    "candidatesTokenCount": 10,
    "totalTokenCount": 15
  },
  "modelVersion": "gemini-3.6-flash"
}
```

Translation:

| Gemini field | llmkit ChatResponse field |
|-------------|--------------------------|
| `candidates[0].content.parts[].text` (joined) | `text` |
| `candidates[0].finishReason` | `finish_reason` (mapped via the canonical table; the blocked subset RAISES, see above) |
| `usageMetadata.promptTokenCount` | `usage["input_tokens"]` (honest `None` when the API omits it, never `0`) |
| `usageMetadata.candidatesTokenCount` + `thoughtsTokenCount` | `usage["output_tokens"]` — the BILLED TOTAL (the canonical usage rule: Gemini's candidatesTokenCount EXCLUDES thought tokens, so the fold `_gemini_output_total` adds thoughts back) |
| `usageMetadata.thoughtsTokenCount` | `usage["reasoning_tokens"]` (the thinking subset; `None` when absent) |
| `usageMetadata.cachedContentTokenCount` | `usage["cached_input_tokens"]` (`None` when absent) |
| `cache_creation_input_tokens` | always `None` (Gemini reports no cache-creation bucket) |
| `modelVersion` | `model` |
| `candidates[0].content.parts[].functionCall` | `tool_calls[]` (each carries `provider_data` with the thoughtSignature when present) |
| `candidates[0].content.parts[]` with `thought: true` | `reasoning` (the joined thought text; never enters `text`) |
| raw response | `raw` |

### finishReason mapping

Gemini native finish reasons map to the canonical vocabulary
(`llmkit.finish_reason.normalize_finish_reason`, the shared table):
`stop` / `length` / `tool_calls` / `content_filter` — nothing else.
An UNKNOWN native value RAISES `LLMKitProviderError` — the typed
face, whose retry classification rides the hierarchy (a bare
`ValueError` would escape it); no silent pass-through, no
lowercasing. A new Gemini finish reason is a data edit to the
table, not a silent string.

| Gemini | llmkit |
|--------|--------|
| `STOP` | `"stop"` (a `stop` WITH tool calls reports `"tool_calls"` — Gemini's native stop does not distinguish a tool-call turn) |
| `FINISH_REASON_UNSPECIFIED` | `"stop"` |
| `OTHER` | `"stop"` |
| `MAX_TOKENS` | `"length"` |
| `SAFETY` / `RECITATION` / `LANGUAGE` / `BLOCKLIST` / `PROHIBITED_CONTENT` / `SPII` / `IMAGE_SAFETY` | `"content_filter"` — but see the blocked-response rule below |
| `MALFORMED_FUNCTION_CALL` | `"tool_calls"` |

**Blocked responses raise, they do not map.** In both parse paths
(`_parse_response` and the streaming handler), the blocked set is
DERIVED from the shared finish-reason table: every native reason the
table maps to `"content_filter"` raises `LLMKitProviderError` with
the reason named (`response blocked: finishReason=...`) — the same
fail-loud contract as a prompt-level
`promptFeedback.blockReason`. One home, no hand-written list: a new
table row mapping to `"content_filter"` becomes blocked
automatically. The table rows above are the full vocabulary
mapping; blocked reasons never reach a mapped finish_reason.

```json
{
  "candidates": [{
    "content": {
      "role": "model",
      "parts": [{
        "functionCall": {
          "id": "call_1",
          "name": "search",
          "args": {"query": "weather"}
        }
      }]
    },
    "finishReason": "STOP"
  }]
}
```

Translation to `ToolCall`:
```python
ToolCall(
    id=part["functionCall"].get("id", ""),
    name=part["functionCall"]["name"],
    arguments=part["functionCall"].get("args", {}),
)
```

### Streaming (SSE)

Gemini streams `streamGenerateContent` as line-delimited SSE -- a
`data: ` prefix per event, no `[DONE]` sentinel (the stream ends
on its own).

The `functionCall` parts ride the same `_part_to_tool_call` helper
as the non-streaming parser: a part carrying no/null `name` refuses
typed (the parser law); the `("name", "")` spellings in older
examples below predate that law. Each tool call may also carry
`provider_data` with Gemini 3's
`thoughtSignature` (extracted by `_part_provider_data` from the
part beside the `functionCall`). The signature is GEMINI-specific
law: on the REQUEST side, a `ToolUseBlock` whose `provider_data`
carries it gets the `thoughtSignature` echoed back beside the
rebuilt `functionCall` part in `_block_to_part` (Gemini 3 refuses
the next turn without the signature echoed beside the call).
This is not Anthropic law (spec 111 notes its absence there);
the request-side echo lives here.

### Error handling

| HTTP status | Error type |
|-------------|-----------|
| 400 | `LLMKitProviderError` (bad request — check for safety block) |
| 401 | `LLMKitAuthError` |
| 402 | `LLMKitQuotaError` (unconditional — base algorithm step 1; HTTP payment-required) |
| 403 | `LLMKitAuthError` (unconditional -- Gemini has no billing-LLMKitQuotaError path) |
| 429 | `LLMKitRateLimitError` (Google exposes no distinct billing identifier; `RESOURCE_EXHAUSTED` is retryable — spec 090 "Gemini") |
| 500-529 | `LLMKitProviderError` (transient, retryable) |

Safety blocks (prompt blocked):
- `promptFeedback.blockReason` present → `LLMKitProviderError` with block reason
- `candidates[0].finishReason` is any reason the shared finishReason table maps to `content_filter` (all seven) → `LLMKitProviderError` with reason -- the blocked set derives from that table, never a hand-written list

The `_http_error` override checks for safety-block patterns in the
response body before falling back to the base class.

## Streaming

### streamGenerateContent

Uses SSE (Server-Sent Events). Each chunk is a `GenerateContentResponse`
with partial `candidates[0].content.parts[0].text`. The stream ends when
a chunk has `finishReason` set.

The provider uses `iter_sse_lines`/`aiter_sse_lines` from
`stream_pump.py` (shared with the Anthropic provider; OpenAI
hand-rolls its own SSE line handling in `providers/openai/sse.py`),
driving the shared streaming skeleton `stream_template` /
`astream_template` from `llmkit.stream_template`:

```python
def complete_stream(self, request: "CompletionRequest"):
    payload = _build_chat_payload(model, messages, stream=True,
                                  model_info=model_info, ...)
    # alt=sse is REQUIRED for SSE framing; without it Gemini streams
    # a JSON array the SSE parser cannot see.
    url = f"{self.base_url}/{self._api_version}/models/{model}:streamGenerateContent?alt=sse"
    lc = StreamLifecycle(self.provider_key)
    yield from stream_template(
        provider_key=self.provider_key,
        method="complete_stream",
        messages=messages,
        hooks=StreamHooks(
            open_stream=lambda: self._transport.client().stream(
                "POST", url, json=payload, headers=self._headers(),
                timeout=httpx.Timeout(None, connect=self.stream_connect_timeout,
                                     read=self.stream_timeout)),
            http_error=stream_http_error(self, model, options),
            events=lambda resp: iter_sse_lines(resp, provider_key=self.provider_key),
            step_fn=lambda evt: _step_gemini_sse_event(
                evt.data, lc, self.provider_key,
                include_reasoning=include_reasoning),
            stop_after=lambda: lc.clean_exit,
            lifecycle=lc,
            final_chunk_fn=lambda: _gemini_stream_final(lc),
        ),
    )
```

The step helper `_step_gemini_sse_event(data, lc, provider_key,
include_reasoning)` (in `providers/gemini/provider.py`) wraps the core handler
and drives the lifecycle; the template owns the HTTP context entry,
error mapping, pump close, and the truncated-chunk finally.

### SSE event handling

Gemini's streaming format is simpler than Anthropic's. Each SSE `data:`
line is a complete `GenerateContentResponse` JSON object. There are no
named event types (no `event: foo` lines) — just `data: {...}`.

The core handler lives in `gemini/parse.py` and returns a Gemini-
shaped `SSEEventResult` (two fields: `chunk`, `is_message_stop`):

```python
def _handle_gemini_sse_event(data, provider_key="gemini",
                             include_reasoning: bool | None = None) -> SSEEventResult:
    """Process one Gemini streaming chunk (gemini/parse.py)."""
    candidates = data.get("candidates") or []
    if not candidates:
        return SSEEventResult()

    candidate = candidates[0]
    content = candidate.get("content") or {}
    parts = content.get("parts") or []

    text = ""
    thought = ""
    tool_calls = []
    for part in parts:
        if part.get("thought") is True and "text" in part:
            # a thought part NEVER enters the answer text; it rides
            # StreamChunk.reasoning carried whenever include_reasoning
            # is not False (None preserves).
            if include_reasoning is not False:
                thought += _wire_text(part, "text", provider_key)
        elif "text" in part:
            text += _wire_text(part, "text", provider_key)
        elif "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(ToolCall(
                id=fc.get("id", ""),
                name=fc.get("name", ""),
                arguments=fc.get("args", {}) or {},
                provider_data=_part_provider_data(part),
            ))

    finish_reason = candidate.get("finishReason")
    # The streaming path raises on the SAME blocked finish reasons the
    # non-streaming parse rejects (the derived
    # _BLOCKED_FINISH_REASONS constant -- every table row)
    # -- never a mapped "clean exit" for a blocked response.
    if finish_reason in _BLOCKED_FINISH_REASONS:
        raise LLMKitProviderError(provider_key, None,
                            f"response blocked: finishReason={finish_reason}")
    usage = None
    if "usageMetadata" in data:
        um = data["usageMetadata"] or {}
        # um.get(key) (None when absent), not um.get(key, 0): missing
        # token counts report None, so both paths agree.
        usage = {
            "input_tokens": um.get("promptTokenCount"),
            "output_tokens": _gemini_output_total(um),
            "cached_input_tokens": um.get("cachedContentTokenCount"),
            "cache_creation_input_tokens": None,
            "reasoning_tokens": um.get("thoughtsTokenCount"),
        }

    is_stop = finish_reason is not None
    chunk = None
    if text or thought or tool_calls or is_stop:
        chunk = StreamChunk(
            text=text,
            reasoning=thought or None,
            raw=data,
            finish_reason=(normalize_finish_reason(
                "gemini", finish_reason, bool(tool_calls)) if is_stop else None),
            usage=usage if is_stop else None,
            tool_calls=tool_calls,
        )

    return SSEEventResult(chunk=chunk, is_message_stop=is_stop)
```

Note: Gemini sends `usageMetadata` on the final chunk (the one with
`finishReason` set), not on every chunk. Intermediate chunks only have
`candidates[0].content.parts[].text`.

## Embeddings

### embedContent endpoint

```
POST /v1beta/models/{model}:embedContent
```

Request:
```json
{
  "content": {"parts": [{"text": "hello world"}]}
}
```

(``_build_embed_single_payload`` builds this single-text request; ``_build_embed_payload`` builds the ``batchEmbedContents`` shape for multi-text calls.)

Response:
```json
{
  "embedding": {"values": [0.1, 0.2, ...]}
}
```

The provider supports batch embeddings by calling `batchEmbedContents`:
```
POST /v1beta/models/{model}:batchEmbedContents
```

Request:
```json
{
  "requests": [
    {"model": "models/<model-id>", "content": {"parts": [{"text": "first"}]}},
    {"model": "models/<model-id>", "content": {"parts": [{"text": "second"}]}}
  ]
}
```

Response:
```json
{
  "embeddings": [{"values": [0.1, ...]}, {"values": [0.2, ...]}]
}
```

Each request in the batch MUST carry its own `model` (`models/<id>`);
the API answers HTTP 400 "model is not specified" otherwise -- the
batch shape has no top-level model, unlike single-text
`embedContent`.

The provider uses `batchEmbedContents` for multi-text embed calls and
`embedContent` for single-text calls.

Both embed faces refuse an absent `embeddings` list typed (the
malformed-envelope law). There is no requested-count parity check:
the parse layer cannot see the request's text count, so a count
mismatch raise does not exist at this face.

### Embedding models

- `gemini-embedding-2` — multimodal (text, images, video, audio, PDFs)
- `text-embedding-004` — text-only (legacy)

Default embed model: `gemini-embedding-2`.

## Model listing

### List models

```
GET /v1beta/models
```

Returns:
```json
{
  "models": [
    {
      "name": "models/gemini-3.6-flash",
      "version": "1",
      "displayName": "Gemini 3.6 Flash",
      "description": "...",
      "inputTokenLimit": 1048576,
      "outputTokenLimit": 65536,
      "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
      "temperature": 1.0,
      "topP": 0.95,
      "topK": 40
    }
  ]
}
```

The listing is paginated transparently: `list_models_full` follows
`nextPageToken` until the server stops handing one, so a caller reads
one complete list regardless of server-side page size. A defensive
bound stops the walk at 100 pages and raises `LLMKitProviderError`
(the server never cleared `nextPageToken` in 100 pages) instead of
following forever.

A listing row the translator refuses typed (`LLMKitProviderError`)
skips alone: catch-and-logged (a `WARNING` naming the defect), the
walk continues, and the healthy rows ride on -- the returned catalog
may be partial, and the warning is the data-quality signal. The
envelope itself stays fail-loud, and the targeted
`fetch_model_info` retrieve keeps its own fail-loud face (an honest
raise per the resolution ladder's law).

Translation to `ModelInfo`:

| Gemini field | ModelInfo field |
|-------------|-----------------|
| `name` (strip `models/` prefix) | `id` |
| `displayName` | `display_name` |
| `inputTokenLimit` | `context_window` |
| `outputTokenLimit` | `max_output_tokens` |
| `"gemini"` | `provider` |
| `"gemini"` | `family` |

Capabilities translated from `supportedGenerationMethods` (a
partial live row, spec 050):
- `generateContent` in list -> `completion: True` in the live row
- `embedContent` in list -> `embedding: True` in the live row

The translator returns ONLY what the API declared, plus the
`exhaustive` marker, set to False -- the method list speaks only to
completion/embedding, so the live row never claims to be a complete
capability statement and every undeclared claim resolves below.
It never reads
`data/gemini_models.json` and never fills gaps: every field the API
does not declare (`tool_use`, `thinking`, `vision`,
`structured_output`, pricing, ...) is merged by the client's
`resolve()` ladder (spec 050) from the bundled schema-4 rows and
consumer data. The old `_load_gemini_prefixes` provider-specific
loader is deleted. A new Gemini family is a DATA edit (a `models`
entry or an ordered `families` row), not a code edit. The
translator declares what the API itself declares
(`supportedGenerationMethods`); the True claims for vision and
structured_output ride the bundled exact rows and the provider
`defaults` block, never translator code.

## Module-level functions

Following the pattern of the other providers, the Gemini provider
uses module-level functions for payload building and response
parsing, split across a package — `providers/gemini/convert.py` (request side),
`providers/gemini/parse.py` (response, usage, SSE) and
`providers/gemini/models.py` (model-list entry translation) — beside
`providers/gemini/provider.py` (the provider class plus the single-text
embed helpers and the stream step helper):

```python
# src/llmkit/providers/gemini/convert.py (and parse.py, models.py)

def _build_chat_payload(
    model: str,
    messages: list[Message],
    *,
    stream: bool = False,
    options: dict | None = None,
    format_schema: dict | ResponseSchema | None = None,
    tools: list | None = None,
    tool_choice: ToolChoice | str | dict | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: ModelInfo | None = None,  # the client-resolved row (spec 050)
) -> dict:
    """Build Gemini GenerateContentRequest."""
    ...

def _parse_response(
    provider_key: str,
    model: str,
    data: dict,
) -> ChatResponse:
    """Parse Gemini GenerateContentResponse into ChatResponse."""
    ...

def _build_embed_payload(model: str, texts: list[str]) -> dict:
    """Build Gemini batchEmbedContents request."""
    ...

def _parse_embed_response(
    provider_key: str,
    model: str,
    data: dict,
) -> list[list[float]]:
    """Parse Gemini batchEmbedContents response."""
    ...

def _handle_gemini_sse_event(
    data: dict, provider_key: str = "gemini", include_reasoning: bool | None = None,
) -> SSEEventResult:
    """Core per-chunk handler (see the Streaming section)."""
    ...

def translate_gemini_entry(
    entry: dict,
    provider_key: str = "gemini",
) -> ModelInfo | None:
    """Translate a Gemini model entry into a PARTIAL live row
    (spec 050): only the fields the API declared, plus the
    `exhaustive` marker. Never reads bundled or consumer data;
    the client's resolve() composes every other field. A
    `tunedModels/` entry returns None (the `models/{id}` endpoint
    cannot resolve that namespace; the listing silently drops it)."""
    ...

# src/llmkit/providers/gemini/provider.py — single-text embed pair + step helper:

def _build_embed_single_payload(model: str, texts: list[str]) -> dict:
    """Build the embedContent request for one text."""
    ...

def _parse_embed_content_response(
    provider_key: str, model: str, data: dict,
) -> list[list[float]]:
    """Parse the embedContent response for one text."""
    ...

def _step_gemini_sse_event(data, lc, provider_key, include_reasoning):
    """The stream step helper: wraps _handle_gemini_sse_event and
    drives the StreamLifecycle (clean-exit marking, final chunk)."""
    ...
```

## Provider methods

### Non-streaming (via spec 102 template methods)

```python
def complete(self, request: "CompletionRequest"):
    return self._do_complete(model, messages, **kw,
        url=f"{self.base_url}/{self._api_version}/models/{model}:generateContent",
        headers=self._headers(),
        build_payload=_build_chat_payload,
        parse_response=_parse_response,
    )

async def acomplete(self, request: "CompletionRequest"):
    return await self._do_acomplete(model, messages, **kw,
        url=f"{self.base_url}/{self._api_version}/models/{model}:generateContent",
        headers=self._headers(),
        build_payload=_build_chat_payload,
        parse_response=_parse_response,
    )

def embed(self, model, texts):
    # input_type rides the ABC signature; a non-None value refuses
    # typed (the Gemini embedding API has no query/document concept;
    # the client gate covers embed-with-input_type upstream).
    # Empty list -> [] (no HTTP). Single text -> embedContent (one
    # simpler request); multiple -> batchEmbedContents.
    if not texts:
        return []
    if len(texts) == 1:
        return self._do_embed(model, texts[:1],
            url=f"{self.base_url}/{self._api_version}/models/{model}:embedContent",
            headers=self._headers(),
            build_payload=_build_embed_single_payload,
            parse_response=_parse_embed_content_response,
        )
    return self._do_embed(model, texts,
        url=f"{self.base_url}/{self._api_version}/models/{model}:batchEmbedContents",
        headers=self._headers(),
        build_payload=_build_embed_payload,      # builds the batch shape
        parse_response=_parse_embed_response,
    )

async def aembed(self, model, texts):
    # Same routing as embed; input_type refuses typed (no
    # query/document concept). Single -> embedContent, multi -> batch.
    if not texts:
        return []
    if len(texts) == 1:
        return await self._do_aembed(model, texts[:1],
            url=f"{self.base_url}/{self._api_version}/models/{model}:embedContent",
            headers=self._headers(),
            build_payload=_build_embed_single_payload,
            parse_response=_parse_embed_content_response,
        )
    return await self._do_aembed(model, texts,
        url=f"{self.base_url}/{self._api_version}/models/{model}:batchEmbedContents",
        headers=self._headers(),
        build_payload=_build_embed_payload,
        parse_response=_parse_embed_response,
    )
```

### Streaming (native, per-provider per spec 102)

```python
def complete_stream(self, request: "CompletionRequest"):
    """Stream via SSE using iter_sse_lines."""
    ...  # native implementation

async def acomplete_stream(self, request: "CompletionRequest"):
    """Async stream via SSE using aiter_sse_lines."""
    ...  # native implementation
```

### list_models / list_models_full

```python
def list_models_full(self) -> list[ModelInfo]:
    """GET /v1beta/models — return full ModelInfo list."""
    ...  # the only native listing face
```

`list_models` rides the composed `ProviderModelListing` default:
it derives the ID list from `list_models_full()`, sorted and
deduplicated — Gemini declares `supports_model_list=True` and
overrides only `list_models_full`.

The provider declares `capabilities =
ProviderCapabilities(reasoning=True, reasoning_text=True,
supports_model_info_fetch=True, supports_model_list=True)`
(the spec-110 reasoning knob + the 050 ladder's live step, both in
the one object): a single-model
fetch `fetch_model_info(id)` is one targeted
`GET /v1beta/models/{id}`, cached per
requested id in a bounded `_fetch_info_cache` (FIFO-capped at 256
entries — the oldest cached id evicts first-set-first-out).

### _headers

```python
def _headers(self) -> dict:
    return {
        "x-goog-api-key": self.api_key,
        "content-type": "application/json",
    }
```

### _http_error

Override for Gemini-specific error mapping — the body is read exactly
once and the status routing delegates to the base `_map_http_error` on
the already-extracted primitives:

```python
def _http_error(self, resp, *, context=None) -> LLMError:
    status = resp.status_code
    # Body read ONCE (shared by the prompt-block check and extraction);
    # message hygiene: the exception message comes from the extracted
    # error-message field, never the raw body.
    body = self._response_body(resp)
    if isinstance(body, dict):
        pf = body.get("promptFeedback") or {}
        block_reason = pf.get("blockReason")
        if block_reason:
            return LLMKitProviderError(self.provider_key, status,
                                 f"prompt blocked: {block_reason}")
    code, message = self._code_and_message_from_body(body, status)
    return self._map_http_error(status=status, code=code, message=message)
```

The base `_map_http_error` routing: 401/403 -> `LLMKitAuthError`, 402 ->
`LLMKitQuotaError` (HTTP payment-required semantics), 429 -> the base
billing detection — but Gemini's `error_taxonomy` is EMPTY (Google's
`RESOURCE_EXHAUSTED` is a retryable rate-limit status, not a billing
signal), so every Gemini 429 falls to `LLMKitRateLimitError`; everything
else -> `LLMKitProviderError`.

## Registry

```python
# In src/llmkit/providers/__init__.py:
_REGISTRY_IMPORTS = {
    ...
    "gemini": ("llmkit.providers.gemini", "GeminiProvider"),
}
```

## CLI flags

```
--gemini-base-url URL    Gemini API base URL. Also reads $GEMINI_BASE_URL.
                         Defaults to https://generativelanguage.googleapis.com.
```

No ``--gemini-api-key`` flag: CLI api-key flags were removed in
(credential leakage via shell history). Set ``GEMINI_API_KEY``
in the environment instead.

## Pricing (for reference, not hardcoded)

| Model | Input ($/1M tokens) | Output ($/1M tokens) |
|-------|---------------------|----------------------|
| gemini-3.6-flash | $0.75 | $3.75 |
| gemini-3.5-flash | $1.50 | $9.00 |
| gemini-3.5-flash-lite | $0.30 | $2.50 |
| gemini-2.5-pro | $1.25 | $10.00 |
| gemini-2.5-flash | $0.30 | $2.50 |
| gemini-2.5-flash-lite | $0.10 | $0.40 |
| gemini-embedding-2 | $0.075/1M input tokens | — |

Free tier available — no credit card required. Rate limited.

## What this spec does NOT cover

- **Grounding with Google Search** — no first-class surface (grounding
  metadata, search queries, and citations are not modeled), but the
  wire passthrough is live: the payload builder carries caller-supplied
  tools entries bearing a `googleSearch` or `googleSearchRetrieval` key
  verbatim, alongside wrapped function declarations.
- **Context caching** — deferred. Gemini supports cached content for
  long prompts. Low priority for llmkit's thin-abstraction use case.
- **Safety settings configuration** — the provider passes through
  `options["safety_settings"]` if provided, but doesn't validate or
  expose them as first-class options. Callers can pass raw safety
  settings via the options dict.
- **Code execution tool** — Gemini's built-in code execution
  (`tools: [{"codeExecution": {}}]`) is passed through if the caller
  includes it in the tools list, but llmkit doesn't model it as a
  first-class tool type.
- **Multimodal output** (image generation) — initially scoped out;
  since shipped and live-probed (spec 117: generate_image/
  agenerate_image ride `generationConfig.responseModalities=["IMAGE"]`,
  parsed media lifts to `ChatResponse.media`).
- **Live API** (bidirectional streaming) — out of scope. That's a
  different API surface, not a completion endpoint.

## Test plan

- `test_gemini_complete`: Mock response, verify text extraction.
- `test_gemini_complete_with_tools`: Verify tool call extraction.
- `test_gemini_complete_with_system`: Verify systemInstruction.
- `test_gemini_complete_with_format_schema`: Verify JSON mode.
- `test_gemini_stream`: Mock SSE stream, verify chunk extraction.
- `test_gemini_stream_with_tools`: Verify tool calls in stream.
- `test_gemini_embed`: Mock batch embed response.
- `test_gemini_list_models`: Mock model list, verify ModelInfo.
- `test_gemini_auth_error`: 401 → LLMKitAuthError.
- `test_gemini_rate_limit`: 429 → LLMKitRateLimitError.
- `test_gemini_safety_block`: promptFeedback.blockReason → LLMKitProviderError.
- `test_gemini_finish_reason_mapping`: All finish reasons mapped.
- `test_gemini_message_translation`: All message types → contents[].
- `test_gemini_image_block`: ImageBlock → inlineData part.
- `test_gemini_tool_choice_translation`: All ToolChoice modes → toolConfig.
- `test_gemini_async_complete`: Async path matches sync.
- `test_gemini_async_stream`: Async streaming.
- `test_gemini_async_embed`: Async embed.
