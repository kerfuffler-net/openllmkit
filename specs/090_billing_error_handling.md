# 090 -- Billing Error Handling

When a provider rejects a request because the account is out of funds,
llmkit must surface that as a **billing error** so the caller can
distinguish "run out of money" from "hit a rate limit" and act
accordingly.

The providers use different error shapes and different billing signals.
A dedicated billing classifier (`is_billing_signal` +
`_classify_billing_error`) classifies; the composed `LLMProvider`
(the provider-error extraction mixin) extracts the error
primitives ONCE (`_error_code_and_message` ->
`_code_and_message_from_body`) and routes the status codes through
`_map_http_error(status=, code=, message=)` -- the internal
delegation helper operating on pre-extracted primitives (providers
override `_http_error` for status routing, may delegate here). Provider overrides
(`_http_error`) read the body once and delegate to the SAME
`_map_http_error` on the extracted primitives, which is what makes
"extraction exactly once" structural: Ollama's 403 branch and
Gemini's prompt-block check both classify on `(status, code,
message)` without re-parsing `resp.json()`. The model-info data
supplies the signals; the per-provider *data* (which structured
codes and which phrases mean "billing" for that provider) lives in
the bundled JSON provider file's `error_taxonomy` block (spec 050,
"error_taxonomy block" section). No billing identifier is hardcoded
in provider code.

## The shared type: `LLMKitQuotaError`

`LLMKitQuotaError` is exported on the public surface.
It inherits `LLMKitProviderError` so existing `except LLMKitProviderError` handlers
continue to work, but callers that want to distinguish billing from
rate limits can catch `LLMKitQuotaError` directly.

```python
class LLMKitQuotaError(LLMKitProviderError): ...
```

## Design principle: fail toward retryable

A 429 that cannot be confidently classified as billing is
`LLMKitRateLimitError`, never `LLMKitQuotaError`. The failure modes are
asymmetric:

- **False billing** (a transient 429 classified as `LLMKitQuotaError`): the
  request is dropped permanently. Retrying could not fix a billing
  condition, so no backoff saves it.
- **False rate-limit** (a billing 429 classified as `LLMKitRateLimitError`):
  the request fails fast after a *bounded* retry budget, with the
  provider's billing message still visible to the caller.

Every ambiguous case resolves to the recoverable outcome. A broad
substring scan over the whole body is rejected: it false-positives on
transient 429s whose message mentions "quota" or "credit" and then
silently drops the request.

## Detection algorithm (one algorithm, three collaborating modules)

On a non-2xx HTTP response, `LLMProvider._http_error()` classifies:

1. **401 (Unauthorized)** -> `LLMKitAuthError`.
2. **403 -> billing detection** (the same classifier as 429, below):
   a match -> `LLMKitQuotaError`, else -> `LLMKitAuthError`.
3. **402 (Payment Required)** -> `LLMKitQuotaError` unconditionally, for
   every provider. (Ollama Cloud is the current 402 emitter; the rule
   is HTTP-semantics-driven, not provider-driven.)
4. **429 -> structured code check.** The provider's field extractor
   (below) yields the structured error identifier, if the body carries
   one. It is compared **exactly** (case-insensitive) against the
   provider's `error_taxonomy.billing_codes` list from the bundled
   JSON. A match -> `LLMKitQuotaError`. This is the primary signal:
   structured codes are machine-readable and cannot false-positive on
   free-form phrasing.
5. **429 -> exact phrase check.** The provider's error-message field
   (never the raw body) is compared against the provider's
   `error_taxonomy.billing_phrases` list (case-insensitive substring,
   phrases must be tight, specific phrases -- no bare words). A match
   -> `LLMKitQuotaError`. This catches providers that emit free-form bodies
   without a structured code (Ollama).
6. **Everything else 429** -> `LLMKitRateLimitError`.

A 429 that matches neither stage is logged at debug level so new
billing wording degrades visibly instead of silently; the logged message is the
extracted message field, truncated to 200 chars.

### Provider field extractor

Body shapes differ per provider (OpenAI nests the code under
`error.code`, Anthropic under `error.type`, Google exposes no billing
code at all, Ollama's `error` field is a bare string). The base class
therefore calls a small protected hook on the provider:

```python
def _error_code_and_message(
    self, resp: "httpx.Response"
) -> tuple[str | None, str]:
    """Extract (structured_code, error_message) from a provider error
    body. Return (None, message) when the provider has no structured
    error code or the body is not a recognized shape."""
```

- The **base default** handles the common shapes: JSON object body
  with an `error` object (read `code` then `type`) or an `error`
  string. Providers whose body deviates override it. The base
  also exposes `_response_body(resp)` and
  `_code_and_message_from_body(body, status)` so an override that
  already parsed the body once can delegate without re-parsing
  (Gemini and Ollama use them). No provider currently overrides
  `_error_code_and_message` itself -- the base shape handling
  covers every provider; the per-provider ``_http_error`` overrides
  (Anthropic, Gemini, Ollama) route through the shared face.
- The extractor is *extraction only* -- it contains no billing
  classification logic. Classification (every billing-detection stage)
  stays in the base class against the JSON data.

### What the scan may and may not touch

- **Structured code**: the provider's documented code/type field only.
- **Phrases**: the provider's error-message field only
  (`error.message`, the `error` string, the `message` top-level field
  where the provider documents it).
- **Never the raw response body** (`resp.text`). Full-body substring
  scanning is a banned technique: Azure-style providers echo the
  request in validation errors, and a prompt mentioning "billing" or
  "credit" would otherwise classify an unrelated 429 as billing
  exhaustion.

The extracted error message itself is capped: every provider error
message is truncated at `MAX_ERROR_MESSAGE_CHARS = 2000` (the cap applies at construction;
the extracted read goes through the shared `_code_and_message_from_body`
helper) -- with an
`"... [truncated N chars]"` marker naming how many were cut (the
marker rides INSIDE the cap, so the returned string keeps the
bound). A
hostile or buggy multi-megabyte `error.message` cannot ride the
exception object (or every retry log line built from it).

## Per-provider signals (data)

The canonical values ship in
each provider's bundled JSON `error_taxonomy` block; the JSON is the
single runtime source of truth.

### OpenAI

`error.code` exact-match allowlist (OpenAI Help Center, 429
troubleshooting):

- `insufficient_quota` -- legacy billing-exhausted code; OpenAI notes
  billing-related errors "can still use the broader error.type value
  insufficient_quota"
- `credit_balance_exhausted`
- `organization_usage_limit_exceeded`
- `organization_spend_limit_exceeded`
- `project_spend_limit_exhausted`

Phrase list: `["check your plan and billing details"]` (the canonical
`insufficient_quota` message wording; retained for pre-code bodies and
proxies that strip the code field).

OpenAI's official SDK does no keyword logic at all -- `LLMKitRateLimitError`
is status-driven and the billing distinction is left to the caller
reading `error.code`. Our structured-code table is the
library-level version of that same contract.

### Anthropic

`error.type` exact-match allowlist: `billing_limit_error`,
`over_limit_error`. (Anthropic's documented error-type taxonomy:
`invalid_request_error`, `authentication_error`, `permission_error`,
`not_found_error`, `request_too_large`, `rate_limit_error`,
`overloaded_error`, `api_error` -- only the first two of these are
billing.)

Phrase list: `[]`.

### Ollama

No documented error taxonomy. Signals:

- Status-driven: 402 -> `LLMKitQuotaError`; 403 + billing phrase ->
  `LLMKitQuotaError` (the base dispatch runs billing detection on
  403 the same as on 429); 429 + billing phrase -> `LLMKitQuotaError`;
  a 429 that matched no billing face -> `LLMKitRateLimitError`
  (fail-toward-retryable).
- `billing_codes`: `[]`.
- Phrase list: `["insufficient credit", "insufficient credits"]`
  (Ollama Cloud's documented free-form wording).

### Gemini

**No billing structured code exists in Google's consumer API.**
`RESOURCE_EXHAUSTED` is a *rate-limit* status (RPM/TPM quota,
free-tier exhaustion, billing-disabled) and Google's own guidance
treats 429 `RESOURCE_EXHAUSTED` as retryable. Therefore:

- `billing_codes`: `[]`.
- Phrase list: `[]`.
- Effect: Gemini 429s are always `LLMKitRateLimitError` under the current
  data. If Google introduces a distinct billing identifier, it is a
  data edit (add the code to the JSON), not a code change.

`resource_exhausted` is not a billing code in any set; Gemini 429s
route through the base algorithm and fall to `LLMKitRateLimitError`.

## Provider-specific overrides

### `openai` — `OpenAIProvider._http_error()`

No `_http_error` override exists on `OpenAIProvider`. All
detection is data-driven in the base class; the shared extractor
reads `error.code` (then `error.type`). The base default handles
OpenAI's error shape by construction.

### `anthropic` — `AnthropicProvider._http_error()`

Checks `error.type` via the shared extractor (base default already
reads `type`); the 429 billing match is the JSON
`billing_codes` allowlist. The override retains its
sampling-deprecation 400 handling (`LLMKitNotSupportedError`); that is a
behavioral mapping, not billing detection.

**Streaming parity:** the SSE error handler
(`providers/anthropic/sse.py`) maps the same two billing types
(`billing_limit_error`, `over_limit_error`) mid-stream. The
allowlist is sourced per event family via
`_sse_billing_codes(provider_key)`, which reads the shared
per-provider lookup singleton (`get_lookup(provider_key).billing_codes()`)
-- a stateless frozenset, so sharing the singleton across streams is
safe; a second hardcoded copy of the billing type names is banned.
(Mid-stream Anthropic error events carry the same `error.type`
taxonomy as non-streaming bodies.)

### `ollama` — `OllamaProvider._http_error()`

- **402:** `LLMKitQuotaError` unconditionally (base algorithm step 3).
- **403:** `LLMKitQuotaError` when the billing-phrase check matches the
  `error` string field (the base arm runs the same classifier; the
  intercept is idempotent); otherwise `LLMKitAuthError`.
- **429:** base algorithm (Ollama has no billing codes, so this is
  phrase-only).

### `gemini` — `GeminiProvider._http_error()`

429 routes to the base algorithm. The override retains 401 ->
`LLMKitAuthError` (403 rides the base billing arm) and the
prompt-safety-block check; none of those are billing.

## Edge cases

### Streaming errors

Mid-stream billing errors come through the SSE/error-event path, not
`_http_error()`. Per provider:

- **Anthropic:** SSE `error` events carry `error.type`;
  `billing_limit_error` / `over_limit_error` -> `LLMKitQuotaError` (same
  JSON-sourced allowlist as non-streaming).
- **OpenAI:** mid-stream errors are HTTP errors surfaced in the SSE
  stream; they flow through `_http_error()`.
- **Ollama:** mid-stream errors are parsed from the stream body and
  routed through `_http_error()`.

### Transport failures

Connection refused, DNS failure, timeout -- these bypass the provider
entirely and are raised as `LLMKitProviderError` by the transport helpers.
No billing signal is possible.

### Non-billing 429s

429s that are **not** billing-related raise `LLMKitRateLimitError` --
including every 429 for providers whose `error_taxonomy` is empty
(Gemini today), and every 429 whose body lacks a structured code and
whose message lacks a phrase match. This is the fail-toward-retryable
default, not an exception path.

### Non-dict / unparseable bodies

A body that fails JSON parsing, or parses to a non-dict value (bare
string/array/number from a proxy or gateway), simply yields
`code=None` from the extractor; detection degrades to the phrase check
on the extracted message, then to the `LLMKitRateLimitError` default. A
malformed body never raises out of `_http_error()`.

## Error hierarchy

```
LLMKitError
└── LLMKitProviderError
    ├── LLMKitAuthError (401; 403 when no billing signal)
    ├── LLMKitRateLimitError (429, not confidently billing -- incl. all ambiguous)
    ├── LLMKitQuotaError (402, or 429/403 with a confident billing signal)
    ├── LLMKitStreamError (mid-stream failure carrying partial_text;
    │   LLMKitStreamTimeoutError extends it)
    └── LLMKitMalformedResponseError (truncated/malformed 200 body -- the
        retryable typed face; JSONDecodeError is its raw twin)
└── LLMKitRequestError (caller/input faults -- never retried)
    └── LLMKitStreamTextOverflowError (the max_stream_text caller-policy
        abort, carries partial_text)
```

`LLMKitAuthError`, `LLMKitRateLimitError`, `LLMKitQuotaError`,
`LLMKitStreamError`, and `LLMKitMalformedResponseError` are children
of `LLMKitProviderError`. `LLMKitStreamTextOverflowError` (the
max_stream_text caller-policy abort, never retried -- the retry
policy still names it) subclasses `LLMKitRequestError` instead: a
caller-policy abort is fixed by the caller (raise the cap), not by
the wire. A handler that caught `LLMKitProviderError` to absorb
stream aborts must catch `LLMKitStreamTextOverflowError` (or its new
parent) separately; callers that want to distinguish billing from
rate limits catch `LLMKitQuotaError` directly. Retry classification follows spec 091:
`LLMKitQuotaError` is non-retryable, `LLMKitRateLimitError` is retryable.

## CLI behavior

Unchanged: the CLI displays the exception message; a `LLMKitQuotaError`
shows the provider's billing message. No CLI changes needed.

## Testing

Per provider, the required test matrix:

- A billing response raises `LLMKitQuotaError` (OpenAI: `insufficient_quota`
  body; Anthropic: `billing_limit_error` body; Ollama: 402 body and
  403 + "insufficient credit" body).
- A non-billing 429 raises `LLMKitRateLimitError` -- **including** a 429
  whose message contains the bare words "quota" or "credit"
  (regression for the false-positive class this spec closes) and a
  429 whose echoed body (request included) contains "billing".
- Gemini: a 429 with `code: RESOURCE_EXHAUSTED` raises
  `LLMKitRateLimitError`, not `LLMKitQuotaError` (regression for the
  `resource_exhausted` misclassification).
- Anthropic streaming: a mid-stream `billing_limit_error` event raises
  `LLMKitQuotaError`, and the allowlist is the JSON-sourced one (test swaps
  the taxonomy and asserts behavior follows the data).
- Base: 402 on any provider raises `LLMKitQuotaError` regardless of body.
