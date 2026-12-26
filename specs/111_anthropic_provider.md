# 111 -- Anthropic Provider (central)

This page covers endpoints, translation, tools, structured
outputs, the sampling capability cache, error mapping, model
listing, streaming, usage, the normalized reasoning surface, and
prompt caching.
## Module layout

Five modules under `src/llmkit/providers/anthropic/`:

- **provider.py** -- `AnthropicProvider`: orchestration,
  template methods, the per-instance capability cache, error mapping.
- **convert.py** -- pure translation: canonical
  messages -> Anthropic wire, payload assembly. No I/O. The
  response-parse faces live in `convert_parse.py` and re-export
  here, so this module's import face stays byte-stable.
- **convert_parse.py** -- the response-parse face: the bounded
  error-body scan, the sampling-rejection sniffer, the usage
  fold/extraction family. Pure -- no I/O.
- **sse.py** -- the streaming event machinery:
  `SSEEventResult`, per-event handlers, the
  dispatch function. Shared by the sync and async stream paths.
- **models_api.py** -- the `/v1/models` listing mixin: the
  endpoint call, the entry translation, and the cached-list face
  the resolution ladder's live-list step reads. The mixin calls
  the shared provider error faces explicitly rather than through
  `super()`.
## Endpoints, auth, construction

- `POST {base_url}/v1/messages` -- chat (streaming and not).
- `POST {base_url}/v1/messages/count_tokens` -- exact token
  counting (`exact_tokens`).
- `GET {base_url}/v1/models` -- model listing.
- Base URL default `https://api.anthropic.com`; `ANTHROPIC_BASE_URL`
  overrides. Env `ANTHROPIC_API_KEY` (required; `LLMKitConfigurationError` at
  construction if absent and no `api_key=` arg).
- Headers: `x-api-key`, `anthropic-version: 2023-06-01`
  (pinned constant, deliberately stable), `content-type`; the
  streaming path adds `accept: text/event-stream`.
- Constructor rejects unknown kwargs (typos fail at construction,
  never at first call -- the base-class law) with a Python
  `TypeError` (that expected-kwargs face lives outside the
  `LLMKitError` hierarchy).
- **No embeddings.** `embed`/`aembed` raise `LLMKitNotSupportedError`
  with a pointer at ollama/openai. Anthropic has no embeddings API.

## Message translation (`convert._messages_to_anthropic`)

- SYSTEM messages are hoisted to the top-level `system` field
  (concatenated when multiple). Anthropic accepts TEXT system
  prompts only: a non-text block in a system message raises
  `LLMKitRequestError` (silent drops are data loss;
  fail loud).
- TOOL messages become user messages whose content is
  `tool_result` blocks (`tool_use_id`, content, `is_error`).
  Anthropic embeds tool results in user turns, not a role.
- String content -> one text block; block lists map through
  `_block_to_anthropic` (TextBlock -> text block; ImageBlock ->
  base64 `image` source).
- At least one non-system message required
  (`LLMKitRequestError` otherwise).

## Payload assembly (`convert._build_chat_payload`)

Shared by all four call paths (complete/acomplete and both
streams) via the shared provider template methods.

### Reserved options keys

`options` rejects the reserved request fields (`model`,
`messages`, `stream`, `system`, `tools`, `tool_choice`,
`output_config`):
each is first-class on the call or built by the adapter, and a
smuggled copy would bypass Tool validation and tool_choice
translation (`LLMKitRequestError` naming the key and the
right door).

### The normalized reasoning surface

`reasoning=` resolves to the native `thinking` /
`output_config.effort` pair from the CLIENT-RESOLVED ModelInfo
row: the engine passes the resolved row to the payload builder
and `resolve_reasoning` reads that row only; it may
not be combined with a hand-set
`options['thinking']` (two sources for one wire field is the
silent-override bug class -- `LLMKitRequestError`).

With a thinking budget: the API requires `max_tokens` above
`budget_tokens` and refuses a `max_tokens` above the model's
live output limit (HTTP 400). A caller-set `max_tokens` at or
below the budget is refused loud; an unset one is lifted to
budget + the default cap, clamped to the resolved
row's `max_output_tokens`; a budget at or
above the model's output limit is refused
(`LLMKitConfigurationError` -- it leaves no room for answer
text under the limit).

An options-spelled `thinking` (`options['thinking']`) rides the
same gates the resolver-resolved spelling does: validation lives
in `_thinking_budget_fields` (`convert.py`), which refuses a
non-dict shape (`LLMKitRequestError`) and an `enabled` block
without `budget_tokens` or with a non-positive non-integer one
(`LLMKitConfigurationError`, its message naming the source --
the caller's options spelling or a resolver row); the budget
drives the same lifted-`max_tokens` discipline.

- **format_schema:** strict -> native
  `output_config.format` (json_schema) on structured-output-
  capable models, fail-closed `LLMKitNotSupportedError` on
  models the resolved row marks unsupported (the `model gate`;
  `LLMKitConfigurationError` is a sibling refusal, not the raised
  type); non-strict -> the
  best-effort system-prompt nudge. Client-side schema validation
  against the documented support list fires first (fail loud,
  naming the offending key); `additionalProperties: false` is
  auto-injected on strict.
- **options:** `validate_option_types` fail-loud pre-merge
  (a bad knob is the adapter's business, never a raw server 400);
  transport-level `timeout` stripped; `thinking` extracted to a
  top-level field (it is one on the wire, not an option).
- **seed is rejected** -- Anthropic has no seed; the options-path
  smuggle is promoted and rejected identically.
- **stop** -> `stop_sequences`.
- **max_tokens** is required by the API. Three-way precedence:
  the caller's `options['max_tokens']` wins (the cross-provider
  replace law -- the responses builder pins the caller's value
  over the engine cap); else the engine's `output_cap` (the
  output-cap computation over the resolved row, passed
  to the payload builder); else the provider-side bundle default
  (`_default_max_tokens` -> `default_output_cap`, the
  bundle > calculated > fallthrough chain -- unknown models get
  the provider file's `fallthrough_max_tokens`).
- **tools:** `{name, description, input_schema: parameters}`;
  `eager_input_streaming` passes through from
  `Tool.provider_options`. `tool_choice` translates via
  `_tool_choice_to_anthropic`.
- `stream: true` set only on the streaming paths.

## Sampling-param cache (per-instance runtime state)

Anthropic's 4.7+/5.x line REJECTS the legacy sampling params
(`temperature`, `top_p`, `top_k`) -- they moved to
`effort`/`thinking`. The provider handles this with a
per-instance RUNTIME cache (rows read from the resolved
row at pre-flight on cache miss; only live rejections are
written to the cache, never a direct bundle read):

- Shape: `{model_id: {"supports_sampling": bool,
  "source": "observed"}}` -- one entry per recorded live rejection.
  The resolved row's `sampling_deprecated` field seeds the refusal
  at pre-flight (an ordinary row field in schema 4 --
  a new model family is a data edit, not code) but is never written
  to the cache; only `_record_sampling_rejection` writes.
- LRU-capped at `_MODEL_CAPS_MAX = 128`; re-recording touches
  recency. Writes under `self._lock`.
- **Pre-flight** (`_check_sampling_params`, the template's
  `pre_flight` hook): a cache hit on "doesn't support" rejects
  with `LLMKitNotSupportedError` and a hint -- NO HTTP call. Cache
  miss or "supports" sends the param and lets the server rule.
- **Self-learning** (`_record_sampling_rejection`): a live 400
  with a deprecation message records `source: "observed"` --
  the first call to a new model eats one 400, every later call
  fails fast.

## Error mapping (`_http_error` override)

- **400 sampling-deprecation** -> `LLMKitNotSupportedError` + the
  model recorded. The branch reads the RAW body to locate the
  rejected param name wherever it appears -- an intentional
  exception to the raw-body ban (that ban governs error
  messages and billing classification; an extracted-field
  fallback would lose the param name on non-JSON bodies).
- 429: billing detection is the base algorithm -- the
  structured `error.type` against the JSON `billing_codes`
  allowlist (`billing_limit_error` / `over_limit_error`) ->
  `LLMKitQuotaError`; every other 429 -> `LLMKitRateLimitError`
  (fail-toward-retryable). The mid-stream SSE path sources the
  same allowlist.
- 401 -> `LLMKitAuthError`; 403 rides billing detection (a billing
  signal -> `LLMKitQuotaError`, else `LLMKitAuthError`); 402 ->
  `LLMKitQuotaError`; everything else routes through the base
  mapping -> `LLMKitProviderError`.

## Model listing

- `list_models()`: live `GET /v1/models`, sorted, deduplicated.
  The list rotates and varies by account (previews, partner
  deployments, regions) -- the live API is the source of truth;
  a hard-coded list was the wrong shape and is gone.
- `list_models_full()`: the full entries (id, display_name,
  token limits, API-declared capabilities) from the same paged
  walk, as PARTIAL live rows. The walk is bounded: the provider
  caps it at 100 pages and raises ``LLMKitProviderError`` when
  the server never clears ``has_more`` (a broken listing endpoint
  must not loop forever). The provider does not cache composed
  rows -- transport memoization only; the client passes the
  live rows through `resolve()` and owns the
  resolved-row cache.
- Single-model fetch IS declared
  (`ProviderCapabilities(reasoning=True, reasoning_text=True,
  supports_model_info_fetch=True, supports_model_list=True)`,
  the one declaration object): `fetch_model_info(id)`
  is one `GET /v1/models/{id}`. The server resolves aliases
  (`claude-haiku-4-5` -> `claude-haiku-4-5-20251001`), so the
  returned row carries the dated id. 404 -> `None` (honest
  negative, the ladder continues to JSON); any other HTTP error or
  transport failure RAISES (the ladder degrades loudly). Transport-level memoization per requested id on the instance
  (bounded at 256, single-flight; a 404 honest negative is NOT
  memoized -- a later call re-checks; not the client's resolved-row cache). The CLIENT owns the
  resolved-row cache; a row degraded by a transport failure is
  cached by NOBODY -- the next call retries.

## Streaming

`sse.py` is the streaming event machinery:

- `SSEEventResult` dataclass: no-op defaults; a handler with
  nothing to contribute returns `SSEEventResult()`.
- Per-event handlers behind a thin dispatch
  (`_process_anthropic_stream_event`): content-block lifecycle,
  text deltas, tool_use accumulation, message lifecycle, errors.
- **Tool calls:** `partial_json_buffer` accumulates per
  tool_use block; `content_block_stop` parses it via
  `partialjson` (defensive -- max_tokens cutoffs emit
  incomplete JSON; unparseable -> `LLMKitProviderError` naming the raw
  buffer). An empty buffer yields `{}`. `partialjson` is an
  optional extra: streaming WITH tools requires it (deferred
  import raises, naming the capability).
- **Usage:** `message_start` nests input tokens under
  `message.usage` (unlike `message_delta`'s top-level usage);
  values are cumulative -- later events supersede.
- **Truncation:** a stream that ends without `message_stop` and
  no typed error builds the `truncated=True` final chunk
  carrying any buffered tool calls (the lifecycle's
  `truncated_final_chunk`); on a `length` stop that DOES reach
  `message_stop`, the message-stop step marks every pending
  tool call `truncated=True` (the executor sees the truncation).
- **Malformed payloads and absent indices:** every wire slot the
  handlers read refuses typed when unreadable (a non-object
  content_block/delta/message payload, a boolean or non-integer
  index that would silently address open block 1, a non-string
  text/thinking/partial_json fragment ->
  LLMKitMalformedResponseError). An event arriving without an
  index still carries its block: the next free slot is
  synthesized with a WARNING log (the block is never silently
  dropped; a fully index-less wire degrades to that warning
  face).
- Sync and async loops share sse.py; the template methods
  (`stream_template`/`astream_template`) own the loop. The
  per-event handlers carry the error-body context the SSE faces
  stamp (the SSE faces' provider_key parameter).

## Usage and cache observability (response side)

`_anthropic_response_to_chat` extracts:

- `input_tokens` -- Anthropic reports
  `input_tokens` as the FRESH delta only on cached calls; the
  prefix rides `cache_read_input_tokens` + `cache_creation_
  input_tokens` separately. The canonical seam's semantics
  (OpenAI/Ollama: the prompt total INCLUDES cached) are
  restored at ALL THREE extraction sites (non-streaming
  convert + both streaming sites) via `_fold_input_tokens`:
  input_tokens = fresh + cache_read + cache_creation. Consumers
  (meters, gauges, window fit-verifies) keep their meaning by
  construction; without the fold a cached call's package would read as a
  fraction of its real size. No cache fields -> passthrough.
- `cache_read_input_tokens` -> `cached_input_tokens` (the
  labeled subset)
- `cache_creation_input_tokens` -> `cache_creation_input_tokens`

## Prompt caching

The provider sends explicit `cache_control` breakpoints. The
top-level (automatic) form places the breakpoint on the LAST
cacheable block: with a varying tail, that block changes every
call, the 20-block lookback finds no matching prior write, and a
caller pays write premiums forever with zero reads. Explicit
breakpoints (placed where the structure is known) avoid the trap.

**Cache order and the marks:** the prefix hierarchy is tools ->
system -> messages; everything up to a breakpoint must be
byte-identical. Three of the four breakpoint slots:

1. **The head mark.** `system` is sent as a block list with
   `cache_control: {"type": "ephemeral"}` on the block -- caches
   the whole turn-stable head (tools + charter/contract). When
   system is absent but tools exist, the last tool carries the
   mark. Always on.
2. **The history mark.** The provider instance remembers the
   previous request's messages and marks the LONGEST COMMON
   PREFIX with the current request. Append-only conversations
   (the agent shape) mark exactly at the last old message every
   call. No
   previous state -> no mark (a first call pays no write
   premium on messages). The prefix is the run from index 0:
   the first divergence ends it -- a head edit or a trim yields
   no history mark (one miss, then re-prime); a mid-list edit
   keeps the shared head marked, which the server cache still
   holds.
3. **The safety mark.** The PREVIOUS history-mark position stays
   marked for one more request. The lookback window is 20
   positions per breakpoint; a heavy tool turn (>20 positions)
   can push the prior write out of the window -- the safety
   mark guarantees the read anchor. Three slots used, one
   spare.

**State law:** per-instance, one slot, written under the
provider lock at payload build. The named limitation: two active
conversations interleaving on ONE provider instance re-prime on
every swap (the common prefix collapses) -- the same economics
as a trim, acceptable, and hosts running concurrent
conversations use per-conversation clients anyway. Mark
application is best-effort economics: a failure in the caching
seam NEVER fails the call.

**TTL economics (the caveats, all named):**

- 5-minute TTL, measured from request START -- generation time
  counts against it; a single long thinking call can expire its
  own cache. Occasional re-writes at 1.25x are steady-state
  noise, not failure. The 1-hour TTL (2x write price) stays
  PARKED as the knob until a real 5-min bleed is measured.
- Writes 1.25x base input; reads 0.05-0.2x (model-dependent).
  Write-heavy patterns lose; append-only history is the ideal
  shape and is exactly what the harness sends.
- Minimum cacheable prefix (1024-2048 tokens, model-dependent)
  is irrelevant at our sizes.
- All active Claude models support caching -- no capability
  gate, no metadata row (absent metadata is never a claim, and
  none is needed).

**Observability:** nothing new to parse -- the usage fields
above already flow; consumer cache cells go real the day this
lands.

**Non-goals:** no top-level auto cache_control; no public
kwargs in v1; no config knob for the TTL. The caller-placed
explicit override stays parked until a consumer needs it; the
TTL knob waits until a real bleed is measured.

## The empty-text wire law

Anthropic rejects an empty text block when it rides inside an
ASSISTANT turn carrying tool_use: `400 messages: text content
blocks must be non-empty` (the recurring route failure). A text-only turn's own empty content passes the API --
the rejection is route-scoped, not blanket. The trap:
pure tool_use emissions carry NO text (normal for this route),
so a caller that echoes the raw empty text back into history
poisons every subsequent request -- one empty assistant
message bricks the whole session. OpenAI/Ollama accept empty
strings; the bug was route-only and hid for weeks.

**The fix lives at the transcript seam, never the provider.**
The consumer-side fix guards the echo at the one home (the
brokered context's text -- `text or "(native call)"`; the
registry seam already carried it; the degenerate ladder owns
genuinely empty emissions before any dispatch). The provider
reports the server's verdict unchanged -- the loud 400 was the
diagnostic that found the bug, and a translated error adds
nothing.

The converter implements the BESIDE-TOOL-USE strip: an ASSISTANT
turn carrying tool_use blocks rides no zero-length text block
(Anthropic 400s 'text content blocks must be non-empty',
poisoning every subsequent call on the session). Whitespace passes,
real prose passes; the strip never rewrites a text-only turn --
such a turn's empty content passes the API and needs no strip.

## What this provider does NOT do

- No embeddings (above).
- No seed (rejected, typed).
- No legacy sampling params on the 4.7+/5.x line (pre-flight
  rejects; the cache self-learns).
- No blanket empty-text rewrite -- the strip is BESIDE-TOOL-USE
  scoped (the law paragraph above); a text-only turn's empty
  content rides unchanged.