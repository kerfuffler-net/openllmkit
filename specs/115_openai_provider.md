# 115 — OpenAI Provider (the Chat-Completions wire)

## The law

`openai` is the library's default wire and the house workhorse: Chat
Completions stays THE default after the Responses arc (the 12-12
ruling — the Responses wire lands additive; the default never moves).
The provider is also the family base: the Responses-wire provider
SUBCLASSES `OpenAIProvider` (spec 116, the import seam at
`providers/openai_responses/provider.py`), vLLM honors the same
OpenAI-compatible grammar through its own identity (spec 112), and
Ollama's OpenAI-compat shapes agree by design (spec 040). Changes
here are family changes and are reviewed at that weight. The four
chat faces are the family's: subclasses specialize ONLY through
the declared hook seams (`_chat_callables`, `_reasoning_face`,
`_chat_response_post_face`, `_chunk_final_face`,
`_stream_prepare_kwargs`, `_stream_step_kwargs`); a body copy in
a family member is the drift trap, flagged at its def line by
the family-bodies pin.

## Module layout

    src/llmkit/providers/openai/
        __init__.py      -- the package face (the registry's import point)
        provider.py      -- OpenAIProvider (the ABC override set)
        convert.py       -- payload builders, option validation, _default_max_tokens
        convert_parse.py -- response parsing (the ChatResponse face)
        profile.py       -- ProtocolProfile (+ the profile constants)
        sse.py           -- the wire's stream steps (prepare/step/final)

## Endpoints, auth, construction

- `POST {base_url}/v1/chat/completions`, `POST /v1/embeddings`,
  `GET /v1/models`.
- Env: `OPENAI_API_KEY` (required), `OPENAI_BASE_URL` (default
  `https://api.openai.com`).
- Headers: `Authorization: Bearer <api_key>`, `content-type`;
  optional `OpenAI-Organization` header value.
- Capabilities declared: `complete` (chat + vision), `embed`,
  `list_models`; `reasoning=True`, `reasoning_text=False`,
  `supports_model_list=True`.
- The base_url face is what makes the grammar re-hostable: vLLM
  points it at its own server (112); the shared import seam and
  credential faces are how 116 rides the family without a copy.

## Translation

- Roles map one-to-one (OpenAI's taxonomy is the canonical one).
- `TextBlock` -> `{"type": "text", "text": ...}`; `ImageBlock` ->
  `{"type": "image_url", "image_url": {"url":
  "data:<media_type>;base64,..."}}` (data URLs).
- `AudioBlock` has no chat arm on this wire in 1.2: audio input
  rides the transcription-style doors (spec 117); a chat
  audio-in face is a future need, not a current one.

## Payload assembly (the shared template)

The wire rides the shared orchestration template
(`_do_complete`/`_aop_complete`/`_do_acomplete`); the builder is
`convert._build_payload`, validation is `_validate_options`
(fail-closed: unknown options refuse typed), `stop` values face
`_validate_stop_value`.

The always-send output cap (040/050): the CLIENT injects
`output_cap` only when it holds a resolved row; the builder names
the token key by model class:

- reasoning models (`_is_reasoning_model`: the RESOLVED row's
  reasoning field, else a resolve through the bundled catalog on
  the same ids the ladder reads — never a code-baked model list)
  carry
  `max_completion_tokens`; the legacy `max_tokens` name rejects
  with a 400 on those models;
- non-reasoning models carry `max_tokens`;
- a caller's own `max_tokens`/`max_completion_tokens` option
  replaces the injected cap ("The default cap is always sent; a
  caller's max_tokens replaces it"); the conflicting-caps
  metadata faces pin at `test_openai_conflicting_caps_metadata.py`;
- the shared sampling set rides verbatim (`temperature`, `top_p`
  — `_OPENAI_SAMPLING_PARAMS`); a profile may carry more (112's
  top_k);
- `top_k` is NOT supported on the openai wire: typed
  `LLMKitRequestError` (the per-call caller-input taxonomy) with
  the unsupported-option hint, never a silent drop.

## Tool calling

- Tools ride the NESTED envelope (`{"type": "function",
  "function": {...}}`); `tool_choice` rides `auto`/`none`/
  `required` or the nested function object (`_tool_choice_to_openai`).
- Parallel tool calls ride OpenAI's native face (the GPT-6
  generation emits parallel tool calls; the parser lifts them all
  onto the response's tool_calls).
- The grammar is the one vLLM honors (112) and ollama's
  OpenAI-compat stream forwards (040).

## The normalized reasoning surface (spec 110)

`reasoning=True|False` resolves the normalized ladder to
`reasoning_effort`; native dicts ride the passthrough. The honest
degrade is a DECLARED class truth:
`capabilities.reasoning_text=False` — chat completions never
returns thinking text, so `include_reasoning=True` DEGRADES with a
named note (the effort still rides, never a refusal); the note
rides `raw["degraded_reasoning"]` on the response (sync and async)
and the final chunk's raw (streaming). The trio:

- `_degraded_reasoning_note` — the frozen seam (the class
  declaration is the read);
- `_with_reasoning_note` — the sync/async response stamp;
- `_noted_final` — the stream stamp.

## Structured outputs (spec 105)

- `ResponseSchema(strict=True)` -> `response_format={"type":
  "json_schema", "json_schema": {..., "strict": true}}` with
  `additionalProperties: false` injected client-side on every
  object (the spec 093 walker; OpenAI's strict-mode requirement).
- `strict=False` (or a plain dict) -> `{"type": "json_object"}`;
  the schema body does NOT ride in non-strict mode (OpenAI's
  json_schema mode is strict-only), so the library does not
  validate the output against the supplied schema — the honest
  warn face the two openai wires share.

## Error mapping

`_http_error` is NOT overridden: the composed base
(`llmkit.provider_errors`) maps the statuses and reads OpenAI's
`error.code`/`error.type` through the shared extractor. The
billing allowlist rides the bundled JSON
`error_taxonomy.billing_codes` (`insufficient_quota`,
`credit_balance_exhausted`, the org/project spend- and
usage-limit codes). No billing identifier is hardcoded (spec 090;
the per-provider rows stay in 040's shared section).

## Model listing

- `list_models()`: the single cached `GET /v1/models` call
  (`supports_model_list=True`; the ladder's live-list source).
- `list_models_full()`: full `ModelInfo` entries from the same
  call. OpenAI's listing is sparse, so the translate returns only
  the fields the API declares and the CLIENT resolves the rest
  through the one ladder (spec 050: exact row -> family list ->
  defaults, `data/openai_models.json`). A new OpenAI family is a
  DATA edit in the catalog; the one code face is the tokenizer
  routing tuple (`_O200K_MODEL_PREFIXES`).
- The Responses provider shares this catalog through the
  construction-point alias — the `_DATA_KEY_ALIASES` row in
  `model_info.get_lookup` (spec 116); no bundle copy, no symlink.

## Streaming

- The wire's stream steps (`_openai_stream_prepare`/`_step`/
  `_final`) ride `sse.py` over the shared SSE line pump
  (`llmkit.stream_pump`); the shared stream template drives it
  under the batch-1 twins ruling (the dedicated stream twins never
  fall back to an inherited chat stream under this provider key).
- Partial-text and the read-timeout face ride specs 096/095; the
  pump's dedup face pins at `test_openai_stream_dedup.py`.

## Embeddings

- `POST /v1/embeddings` via the shared embed template
  (`_do_embed`). The door's `input_type` signature rides for
  cross-provider parity, but the OpenAI builder sends `model` +
  `input` only — the wire carries no query/document field (the
  drop-vs-refuse call parks beside the parks list).
- No image-embed face on this wire (image embeddings are the ONNX
  provider's, spec 106).

## exact_tokens

OpenAI publishes its tokenizers, so `exact_tokens` is a LOCAL
tiktoken encode — free and instant. Encoding selection is
boundary-safe through `llmkit.model_info.bundled_prefix_matches`
(o200k for the current generation, cl100k for the 4/3.5 line; an
empty/unset model id reads o200k, a matched id reads its
generation's encoding, an unmatched non-empty id reads cl100k). A
non-str text refuses typed; a
missing tiktoken package raises `LLMKitNotSupportedError` naming
the pip install.

## Verification doctrine

Every face above carries a pin in its test home; the homes:

- `test_openai_provider.py` — the wire's base surface
- `test_openai_wire_cures.py` — the payload/validation law
- `test_openai_include_reasoning.py` — the degrade trio
- `test_openai_thinking_arc.py` — the reasoning-effort ride
- `test_openai_output_limits_wire.py` — the cap/aliasing law
- `test_openai_conflicting_caps_metadata.py` — the
  conflicting-caps faces
- `test_openai_stream_dedup.py` — the pump's dedup face
- (the Responses wire's own pins: `test_openai_responses_provider.py`,
  spec 116's doctrine)

## What this provider does NOT do

- No media endpoints: the OpenAI media adapter is 1.3's shape per
  spec 117's non-goal (image via the Responses tool face, TTS/STT
  via their endpoints — no reshape of the client surface).
- No Responses-only faces (`response_id`, `previous_response_id`,
  the encrypted replay): they ride spec 116's doors.
- No video-output intent: the response face needs nothing for a
  future intent; parked to design (117's non-goals spirit).

## See also

- [116 — OpenAI Responses Provider](116_openai_responses_provider.md) —
  the sibling wire, the subclass seam
- [112 — vLLM Provider](112_vllm_provider.md) — the grammar's other
  tenant
- 040 — the per-provider seam map; 105/110/104/093/095/096 — the
  shared-layer specs this wire implements
