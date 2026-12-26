# 113 — Ollama Provider

## The law

Ollama is the local-first wire: the provider's own native NDJSON HTTP
API against a possibly-loopback server (`/api/chat`, `/api/embed`,
`/api/tags`, `POST /api/show`), not an OpenAI-compat subclass. The
OpenAI-compat *shapes* (the tool_choice grammar, the sampling names)
agree with the family by design, but the wire, the payloads, and the
parse are Ollama's own — the honest distinction from spec 115's
family base (OpenAI-grammar tenants inherit by subclass; this wire
implements the ABC directly and composes the listing mixin). The
provider rides no auth by default; a Bearer token rides only when
`OLLAMA_API_KEY` is set, and the scheme law refuses insecure
non-loopback hosts unless `allow_insecure_http` says otherwise.

## Module layout

    src/llmkit/providers/ollama/
        __init__.py    -- the package face (the registry's import point)
        provider.py    -- OllamaProvider (the ABC override set + preflight
                          gate family + _http_error + exact_tokens)
        models_api.py  -- the OllamaModelsApi mixin: list_models_full's
                          /api/show fan-out (bounded concurrency), the
                          single-model live fetch, per-id TTL caches
        payload.py     -- chat/complete/embed payload builders, the
                          response parsers, the NDJSON stream-line parser
        tool_calls.py  -- the wire-side tool-call law (message -> ToolCall
                          extraction + argument normalization; the leaf
                          module both payload.py and convert.py import)
        convert.py     -- _format_schema_to_ollama, content-block
                          conversion, the tool-name index/lookup

## Endpoints, auth, construction

- `POST {base_url}/api/chat`, `POST /api/embed`, `GET /api/tags`,
  `POST /api/show` (single-model metadata + the fan-out),
  `POST /api/generate` (exact_tokens' probe face).
- Env: `OLLAMA_BASE_URL` (default `http://localhost:11434`),
  `OLLAMA_API_KEY` (unset = unauthenticated).
- Headers: only when the key rides — `Authorization: Bearer <key>`.
  The local-trust default: no auth headers on the plain local face.
- Construction rejects unknown kwargs (typo at construction, never at
  first call). Stream fences: `stream_timeout` (900s mid-stream gap),
  `stream_connect_timeout` (5s connection+header fence).
- `show_concurrency` sizes the `list_models_full()` /api/show
  fan-out's worker pool (`OLLAMA_SHOW_CONCURRENCY` as the env face).

## Capabilities

Declared provider-wide: `complete` (chat), `embed`, `list_models`
(+ `list_models_full`); `supports_model_info_fetch=True` and
`supports_model_list=True` (the resolution ladder's live faces both
declared); `structured_output_override=True` (the consumer's tested
assert) and `api_capabilities_exhaustive=True` (the `/api/show`
capabilities array is authoritative AND complete). `reasoning=True`
and `reasoning_text=True` at the class level — Ollama servers
genuinely serve thinking text through `message.thinking`; the
per-model truth is data, never code.

## The preflight gate family (spec 105's cloud face)

`_complete_preflight`/`_stream_preflight`/`_embed_preflight` are the
omission-proof seam: the four complete/stream variants pass through
their preflight, so the cloud structured-output gate rides by
construction — a new caller cannot skip it (the gate beats any later
error, first statement on all four). `_embed_preflight` carries the
transport wiring only: embed takes no `format_schema`, so no gate
applies on that face.

- The gate (`_check_cloud_structured_output` in provider.py) names
  the wire's cloud law: on a Cloud model (`model:cloud`, the live
  tag convention; the older `-cloud` suffix the legacy fallback)
  `format_schema` is gated at the provider boundary; capability is
  PER-MODEL via the resolution ladder's live step / the bundled
  rows, and the `structured_output=True` per-call override is the
  consumer's tested assertion.
- `run_gate=False` exists for the async twins only: their loop-safe
  preamble awaits the gate's async twin off the loop — the sync
  read would block the event loop on the same cold resolve. The
  twins keep their sync/async `_do_*` calls and the per-twin
  reasoning strip.

## format_schema (spec 105)

`_format_schema_to_ollama` maps onto Ollama's `format` field's two
real wire semantics: strict=True -> the schema dict (grammar-
enforced); strict=False / a plain dict -> the loose `"json"`
free-form mode. The map's shape is the wire's own face — not the
OpenAI response_format translation family's.

## Translation

- The canonical `Message` list maps to Ollama's
  `{"role": "user", "content": "...", "images": [...]}` shape.
- ImageBlocks ride the `images` array; TextBlocks fold into
  content.
- Tool calls in history carry only ids on this wire: the tool-name
  index/lookup in convert.py recovers names from history because
  tool results ride id-only.

## Tool calling

- Tools ride the flat function shape; `tool_choice` rides
  OpenAI-compatible shapes (`auto`, `none`, `required`, the
  function object) forwarded via `_build_chat_payload`.
- Streaming-with-tools is supported, with the honest caveat: live
  testing (Qwen 3.6, Kimi K2.7 cloud) showed Ollama writes tool
  calls as TEXT deltas rather than structured `ToolCall` events in
  StreamChunk. Structured extraction is a model-level behavior,
  not a code-level error — the wire-side law
  (`tool_calls.py`) handles the message-face extraction; the
  stream caveat is a model truth, stated here so callers plan.

## Streaming

- The native NDJSON stream parser rides `payload.py`; the shared
  SSE-pump doctrine does not apply (this wire's chunks are one
  JSON object per line, not SSE).
- The reasoning-deltas face is this wire's own: think deltas ride
  `chunk.reasoning` whenever `include_reasoning` is not False —
  the consumer sees the model's thinking stream instead of a
  silent stall. A non-string `message.thinking` refuses typed
  (malformed face, not a text lie). Ollama's own
  `include_reasoning` ask: the NON-STREAM complete twins stamp the
  strip note via the `_apply_include_reasoning` shared helper; the
  stream twins thread the per-chunk param into the step parser.
  The degrade note never applies on either path — this wire really
  returns the text (115's law inverted).

## Error mapping (`_http_error` override)

Ollama Cloud returns non-standard billing status codes (402, 403,
or 429 depending on config): 402 is always `LLMKitQuotaError`
(HTTP semantics, base-routed), 403: the override checks the shared billing
signals FIRST and lands `LLMKitQuotaError` on a match before
delegating; the base runs billing detection on 403 the same as on 429
(the shared errors.py contract), so the check is idempotent -- the
mirror simply owns the decision before any base arm (phrase-based;
Ollama carries no billing codes).
429s ride the base billing-detection algorithm. Message hygiene:
the exception message sources from the extracted error-message
field, never the raw body; one `_error_code_and_message` extract
is reused for both the 403 billing check and the returned message.

## Model listing

- `list_models()`: the single `GET /api/tags` call (the sparse
  name list).
- `list_models_full()`: the /api/show fan-out with bounded
  concurrency — one targeted `POST /api/show` per model id (N+1
  calls by design for N models: the show detail IS the point of
  the full listing), served through the listing build cache under
  `_listing_lock`. The per-id TTL-bounded transport caches (300s)
  and single-flight locks belong to `fetch_model_info` —
  model absent -> `None` (the honest negative), transport failure
  -> raises (the ladder degrades to JSON-only, never "couldn't
  check" masquerading as "not there"). The CLIENT owns the
  resolved-row cache and never caches a degraded row.

## exact_tokens

The server-bound opt-in tier: a real `POST /api/generate` call
with `num_predict=1` against a loaded model; the response's
`prompt_eval_count` is the model's own tokenizer count. `model` is
REQUIRED (providers are model-agnostic routers — a None model
raises `LLMKitConfigurationError`); transport/OS faces land typed
(`LLMKitProviderError`); a bool-typed `prompt_eval_count` refuses
(JSON bool is an int subclass — the 1/0 lie the check kills).

## Verification doctrine

Every face above carries a pin in its test home; the homes:

- `test_ollama_provider.py` — the wire's base surface
- `test_ollama_provider_pins.py` — the structural pins
- `test_ollama_format_schema_gate.py` — the cloud gate family
- `test_ollama_gate_error_faces.py` — the gate's error faces
- `test_ollama_show_mock_callable.py` — the /api/show fan-out
- `test_ollama_stream_reasoning_deltas.py` — the deltas face

## What this provider does NOT do

- No OpenAI-compat subclassing: the wire is native; the grammar
  agreement is a stated design harmony, not an inheritance.
- No media doors (the media contract, 117, is the gemini/mock
  territory in 1.2).
- No video-output intent (117's non-goals spirit).

## See also

- [115 — OpenAI Provider](115_openai_provider.md) — the family
  base and the grammar it shares
- 040 — the per-provider seam map; 105/110/104/093/095/096/097 —
  the shared-layer specs this wire implements
