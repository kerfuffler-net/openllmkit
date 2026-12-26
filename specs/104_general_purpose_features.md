# 104 -- General-Purpose Provider Features

Promote three features from `options` passthrough to
first-class parameters on `LLMClient.complete()` /
`complete_stream()` and the provider `complete()` surface. These
are the features supported by 3+ providers with portable semantics
where passthrough is painful enough that consumers build workarounds.

## Motivation

LLMKit's value is a canonical interface. Features earn first-class
status when:

1. At least 2-3 providers support them.
2. The semantics are portable (same meaning across providers).
3. Passthrough via `options` is painful — different providers use
   different option keys, or the feature is common enough that
   every consumer reaches for it.

Three deferred features meet this bar:

- **`seed`** — deterministic sampling. OpenAI, Ollama, Gemini all
  support it. Anthropic doesn't (clean `LLMKitNotSupportedError`). The
  semantics are identical: pass an integer, get reproducible output.
  Critical for evals, testing, and debugging.

- **`stop`** — stop sequences. OpenAI, Anthropic, Ollama all support
  it. Gemini maps to `stopSequences`. The semantics are identical:
  pass a list of strings, the model stops generating when it hits
  any of them.

- **Extended usage** — richer token accounting. Every real
  provider returns more than `input_tokens` / `output_tokens`:
  OpenAI has `reasoning_tokens`, Anthropic has
  `cache_creation_input_tokens` / `cache_read_input_tokens`, Gemini
  has `thoughtsTokenCount` (folded below), Ollama cloud
  reports `prompt_eval_cached_count`, openai-responses carries
  `reasoning_tokens` and `cached_input_tokens` (its detail blocks),
  and vLLM rides OpenAI's usage family. Consumers doing cost analysis
  or debugging need these. The `usage` dict is
  `{"input_tokens", "output_tokens"}` plus the extended keys below —
  everything else is lost unless the caller digs into `raw`.

Features that do NOT meet the bar stay as `options` passthrough
(see "Explicit non-goals" below). Per-call `options["timeout"]` is
also refused typed (`LLMKitRequestError`, `validate_option_types`):
timeouts are provider/client constructor knobs, never per-call.

## Design

### 1. `seed: int | None` parameter

Added to `LLMClient.complete()`, `complete_stream()`,
`AsyncLLMClient.acomplete()`, `acomplete_stream()`, and the
provider surface as fields of `CompletionRequest`.

```python
def complete(
    self,
    messages: list[Message],
    *,
    model: str | None = None,
    options: dict | None = None,
    format_schema: dict | ResponseSchema | None = None,
    tools: list[Tool] | None = None,
    tool_choice: ToolChoice | str | dict | None = None,
    seed: int | None = None,            # NEW
    stop: list[str] | None = None,      # NEW
    retries: int | None = None,
    retry_budget: float | None = None,
    retry_backoff: float | None = None,
) -> ChatResponse:
```

**Provider translation:**

| Provider | API field | Behavior |
|----------|-----------|----------|
| OpenAI | `seed` | Top-level request body field |
| Ollama | `options.seed` | Inside the `options` sub-object |
| Gemini | `generationConfig.seed` | Inside generationConfig |
| Anthropic | — | Raises `LLMKitNotSupportedError` if `seed` is not None |
| Mock | — | Accepted, stored on `CallRecord.seed` for assertion |

Anthropic does not support `seed`. If a caller passes `seed=42` to
`anthropic/claude-*`, the provider raises `LLMKitNotSupportedError` with
a hint: "Anthropic does not support deterministic sampling; use
openai/ or ollama/ models for reproducible output."

A `seed` smuggled through `options` is rejected IDENTICALLY: the
Anthropic converter promotes an options-path `seed` to the
first-class parameter and lets the uniform check
fire — the options-path does not slip past the `LLMKitNotSupportedError`.

This is consistent with how `embed` is handled on Anthropic — the
capability doesn't exist, so the provider says so clearly.

### 2. `stop: list[str] | None` parameter

Added to the same signatures as `seed`.

**Provider translation:**

| Provider | API field | Behavior |
|----------|-----------|----------|
| Anthropic | `stop_sequences` | Top-level request body field; the canonical `options["stop"]` maps to it too (a first-class `stop` pops both option keys) |
| OpenAI | `stop` | Top-level request body field |
| Ollama | `options.stop` | Inside the `options` sub-object |
| Gemini | `generationConfig.stopSequences` | Inside generationConfig |
| Mock | — | Accepted, stored on `CallRecord.stop` for assertion |

All four real providers support stop sequences, with one
documented era rule on OpenAI: on a reasoning-model request a
WELL-FORMED `stop` refuses typed -- ``LLMKitRequestError``, raised
by the payload builder before any HTTP traffic (reasoning era
requests cannot carry the parameter; the wire answers it with a
400, so the library refuses first). The value is validated
first on every spelling -- a malformed `stop` refuses typed
at the OpenAI builder regardless of era. The rule is a builder
gate, not a capability refusal: no
`LLMKitNotSupportedError` is raised.

Gemini already maps `stop` → `stopSequences` in `_OPT_MAP`, so the
translation is a one-liner: pop `stop` from the new parameter and
feed it into the existing generation-config builder.

### 3. Extended usage fields

No new parameter on `complete()`. The `ChatResponse.usage` dict and
`StreamChunk.usage` dict gain optional keys. This is a backward-
compatible extension — existing consumers reading
`usage["input_tokens"]` and `usage["output_tokens"]` are unaffected.

**New optional keys in the `usage` dict:**

| Key | Type | Providers | Source |
|-----|------|-----------|--------|
| `reasoning_tokens` | `int \| None` | OpenAI, openai-responses, Anthropic, Gemini | OpenAI `completion_tokens_details.reasoning_tokens`; openai-responses `output_tokens_details.reasoning_tokens`; Anthropic `output_tokens_details.thinking_tokens`; Gemini `thoughtsTokenCount`. ALWAYS the thinking SUBSET of `output_tokens`; None when the provider does not report it |
| `cached_input_tokens` | `int \| None` | Anthropic, OpenAI, openai-responses, Gemini, Ollama-cloud | Anthropic `cache_read_input_tokens`; OpenAI `prompt_tokens_details.cached_tokens` (automatic cache); openai-responses `input_tokens_details.cached_tokens`; Gemini `usageMetadata.cachedContentTokenCount` (explicit context cache); Ollama CLOUD `prompt_eval_cached_count` top-level |
| `cache_creation_input_tokens` | `int \| None` | Anthropic | `cache_creation_input_tokens` |

Ollama LOCAL has no extended usage fields beyond
`prompt_eval_count` / `eval_count` (already mapped to
`input_tokens` / `output_tokens`); cloud models additionally
report `prompt_eval_cached_count` (mapped above).
Mock returns `None` for all extended fields.

**Key naming rationale:** We use descriptive names, not
provider-native names. `cached_input_tokens` is clearer than
`cache_read_input_tokens` (what does "read" mean to a consumer who
doesn't know Anthropic's cache architecture?). `reasoning_tokens`
matches OpenAI's terminology because it's self-explanatory.
**One usage rule for every provider.**
`output_tokens` is ALWAYS the billed total (reasoning included);
`reasoning_tokens` is ALWAYS the thinking subset of it. Gemini's
`candidatesTokenCount` excludes thoughts, so Gemini reports
`output_tokens = candidates + thoughts` and
`reasoning_tokens = thoughtsTokenCount`. The Gemini-only
`thoughts_token_count` key was deleted (no shim); `compute_cost`
bills `output_tokens` once.

**Per-provider extraction:**

Anthropic (`_anthropic_response_to_chat`):
```python
usage = {
    "input_tokens": _fold_input_tokens(u),   # fresh + cache_read + cache_creation
    "output_tokens": u.get("output_tokens"),
    "cached_input_tokens": u.get("cache_read_input_tokens"),
    "cache_creation_input_tokens": u.get("cache_creation_input_tokens"),
    "reasoning_tokens": _thinking_tokens(u),  # output_tokens_details.thinking_tokens
}
```

OpenAI (`_openai_response_to_chat`):
```python
usage = {
    "input_tokens": u.get("prompt_tokens"),
    "output_tokens": u.get("completion_tokens"),
    "cached_input_tokens": None,   # from prompt_tokens_details.cached_tokens
    "reasoning_tokens": None,
}
if "completion_tokens_details" in u:
    details = u["completion_tokens_details"] or {}
    usage["reasoning_tokens"] = details.get("reasoning_tokens")
if "prompt_tokens_details" in u:
    details = u["prompt_tokens_details"] or {}
    usage["cached_input_tokens"] = details.get("cached_tokens")
```

Gemini (`_parse_gemini_response`):
```python
usage = {
    "input_tokens": um.get("promptTokenCount"),      # honest None when absent
    "output_tokens": _gemini_output_total(um),          # candidates + thoughts
    "cached_input_tokens": um.get("cachedContentTokenCount"),
    "cache_creation_input_tokens": None,                # Gemini reports no such bucket
    "reasoning_tokens": um.get("thoughtsTokenCount"),
}
```

Ollama (`_ollama_usage`, shared by the non-streaming parse and the
streaming final snapshot): `input_tokens` = `prompt_eval_count`,
`output_tokens` = `eval_count`, `cached_input_tokens` =
`prompt_eval_cached_count` (cloud models report it top-level; local
models omit it -> honest `None`), `cache_creation_input_tokens` =
`None`, `reasoning_tokens` = `None`. A response carrying neither
token count yields `usage = None`.

Mock: returns `None` for all extended fields.

**Streaming usage:** The streaming parsers (`_extract_usage` on
Anthropic, the Gemini streaming handler, the OpenAI chunk handler)
apply the same extraction. The `StreamChunk.usage` dict gains the
same optional keys.

### Interaction with `options` passthrough

When `seed` or `stop` is passed as a first-class parameter AND the
same key exists in `options`, the first-class parameter wins. This
is the same precedence rule the library already uses for
`max_tokens` (first-class default vs. `options["max_tokens"]`).

```python
# In each provider's _build_chat_payload:
if seed is not None:
    opts.pop("seed", None)  # first-class wins
    # ... set provider-native field
if stop is not None:
    opts.pop("stop", None)
    # ... set provider-native field
```

### What `ChatResponse.usage` looks like after this spec

Before:
```python
{"input_tokens": 1234, "output_tokens": 567}
```

After (Anthropic example, cached call):
```python
{
    "input_tokens": 1234,          # the folded total: fresh + cache_read + cache_creation
    "output_tokens": 567,
    "cached_input_tokens": 1024,   # the labeled cache-read subset (None when absent)
    "cache_creation_input_tokens": None,
    "reasoning_tokens": None,      # thinking_tokens when the model thought
}
```

After (OpenAI o-series example):
```python
{
    "input_tokens": 500,
    "output_tokens": 1200,
    "reasoning_tokens": 800,
    "cached_input_tokens": None,   # prompt_tokens_details.cached_tokens when cached
    "cache_creation_input_tokens": None,
}
```

All extended keys are always present (with `None` when the provider
doesn't report them). This lets consumers do `usage.get("reasoning_tokens")`
without caring about which provider was called. The mechanism is
named: `types.py` defines `CANONICAL_USAGE_KEYS` + `empty_usage()` —
every extractor starts from (or normalizes to) the full canonical
shape, so a consumer reading a specific key never hits a
`KeyError` (the one-home rule keeps the extractors in lockstep;
the Anthropic family's shape home is `_canonical_usage` in
`convert_parse.py`).

### `TokenUsage` accumulator

`TokenUsage` (on `LLMClient`) gains optional fields for the
extended usage. These are accumulated across calls, same as
`input_tokens` and `output_tokens`.

```python
@dataclass(frozen=True)   
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    # NEW: extended usage (0 when the provider doesn't report)
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    # Cost (computed from the model's pricing table; None when no
    # pricing entry exists; cost_tracking=False disables the
    # computation but usage is still tracked) and a per-model
    # breakdown: by_model[model] = (input_tokens, output_tokens,
    # cost_usd), for cost-by-model reports.
        cost_usd: float | None = None
    # Calls whose tokens accumulated but whose spend could not be
    # priced (no pricing row, or cost_tracking=False); zero means the
    # cost total is complete, nonzero under-reports by exactly those calls.
    unpriced_calls: int = 0
    # Read-only: frozen to a MappingProxyType at construction -- a
    # consumer cannot mutate the breakdown.
    by_model: Mapping[str, tuple[int, int, float | None]] = ...
```

`embed()` / `embed_images()` do NOT accumulate usage: the provider
embed API returns only vectors (no usage report), so the engine
has nothing to record — embed token cost is not tracked.

Ollama's output cap (the `max_tokens` → `num_predict` mapping,
payload.py) resolves with the precedence: caller `num_predict` >
caller `max_tokens` > the engine-passed `output_cap` > the
model-info `default_output_cap` > fallthrough (the cap ladder).

Accumulation happens via `accumulated()` (frozen):
it returns a NEW instance with per-field sums; there is no
`_mutate`. Providers' usage extractors read the per-call usage
dict with `or 0` fallback (since `None` means "not reported").

## Explicit non-goals

These features stay as `options` passthrough. They are either
single-provider, have non-portable semantics, or passthrough works
fine:

- **`n` (multiple choices)** — OpenAI only. Would require returning
  `list[ChatResponse]`, a fundamental shape change. NOT admitted
  by the provider's options allowlist: passing it refuses typed.
- **`user` (abuse monitoring)** — OpenAI only. String tag. NOT
  admitted by the provider's options allowlist: passing it
  refuses typed.
- **`stream_options.include_usage` configurable** — Hardcoded True
  is what everyone wants. (The provider sets the default True;
  a caller who passes `stream_options` explicitly in options
  sees it replace the default verbatim, so the value is overrideable
  in practice — this row records the intended default, not a
  wire-level prohibition.)
- **`cachedContent` (Gemini) / `cache_control` (Anthropic)** — Prompt
  caching has fundamentally different access patterns per provider.
  Gemini requires a separate API call to create the cache. Anthropic
  uses per-message-part `cache_control` blocks. Forcing a shared
  interface would be a leaky abstraction.
- **`serviceTier` (Gemini/Anthropic)** — Different enum values and
  semantics. Low value.
- **`num_ctx` (Ollama)** — Model-loading parameter, not a request-
  time parameter. Doesn't generalize.
- **Code execution tool (Gemini)** — One provider, niche.
- **`metadata` / `user_id` (Anthropic)** — Abuse monitoring tags.
- **Extended model info from Ollama `/api/show`** — Niche.
- **`format: "json"` simple mode (Ollama)** — Already handled by
  `ResponseSchema(strict=False)` translation; provider-internal.


## Test plan

### Extended usage

- `test_anthropic_usage_has_cached_tokens` — response usage dict
  contains `cached_input_tokens` and `cache_creation_input_tokens`
  from a fixture response.
- `test_openai_usage_has_reasoning_tokens` — o-series model
  response contains `reasoning_tokens` from
  `completion_tokens_details`.
- `test_gemini_usage_folds_thoughts_into_reasoning_tokens` — Gemini
  `output_tokens` = candidates + thoughts; `reasoning_tokens` = thoughts.
- `test_ollama_usage_cloud_cached_tokens` — cloud usage carries
  `cached_input_tokens` from `prompt_eval_cached_count`; local
  usage reports honest `None` for it.
- `test_mock_usage_no_extended_fields` — same for mock.
- `test_token_usage_accumulates_extended` — `TokenUsage` totals
  reflect extended fields across multiple calls.
- `test_streaming_usage_has_extended_fields` — streaming chunks
  with usage carry extended fields (Anthropic, Gemini).

### `stop` parameter

- `test_stop_in_payload_anthropic` — `stop_sequences` set in
  Anthropic payload when `stop=["END"]`.
- `test_stop_in_payload_openai` — `stop` set in OpenAI payload.
- `test_stop_in_payload_ollama` — `options.stop` set in Ollama
  payload.
- `test_stop_in_payload_gemini` — `stopSequences` set in Gemini
  generationConfig.
- `test_stop_overrides_options` — first-class `stop` wins over
  `options["stop"]`.
- `test_stop_none_omitted` — `stop=None` doesn't add the field
  to any provider's payload.
- `test_mock_call_record_stop` — Mock stores `stop` on
  `CallRecord`.

### `seed` parameter

- `test_seed_in_payload_openai` — `seed` set in OpenAI payload
  when `seed=42`.
- `test_seed_in_payload_ollama` — `options.seed` set in Ollama
  payload.
- `test_seed_in_payload_gemini` — `generationConfig.seed` set
  in Gemini payload.
- `test_seed_not_supported_anthropic` — `LLMKitNotSupportedError`
  raised when `seed` is not None on Anthropic.
- `test_seed_overrides_options` — first-class `seed` wins over
  `options["seed"]`.
- `test_seed_none_omitted` — `seed=None` doesn't add the field
  to any provider's payload (and doesn't raise on Anthropic).
- `test_mock_call_record_seed` — Mock stores `seed` on
  `CallRecord`.
