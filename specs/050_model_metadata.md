# 050 -- Canonical Model Metadata

The library exposes a single, provider-agnostic shape for model
information via `llmkit.model_info.ModelInfo` (canonical home; also
re-exported from the package root as `ModelInfo`). A consumer asks for
model X on provider Y and gets ONE normalized `ModelInfo`. Consumers read
the canonical shape and never branch on provider.

The rationale: without a canonical shape, consumers would need to know the
differences between providers' native responses -- Anthropic's
`/v1/models` has a nested `capabilities` block, Ollama's `/api/show` has
GGUF-derived `model_info` plus `details` plus `parameters`, and the OpenAI
response is sparse. That would defeat the abstraction.

## The shape

```python
@dataclass
class ModelInfo:
    id: str                                # "claude-haiku-4-5-20251001"
    provider: str                          # "anthropic" | "ollama" | "openai" | ...
    family: str = ""                       # "claude" | "llama"
    display_name: str = ""                 # "Claude Haiku 4.5"
    context_window: int | None = None      # max input tokens
    max_output_tokens: int | None = None   # max output tokens
    default_max_tokens: int | None = None  # library's chosen default output cap
    reasoning_model: bool | None = None    # tri-state: None = no rung declared it
    sampling_deprecated: bool | None = None
    reasoning_profile: str | None = None
    capabilities: dict[str, bool] = ...    # canonical flags
    pricing: ModelPricing | None = None    # per-million rates (ladder field, no live rung)
    tier: str = ""                         # "flagship" | "mid" | "mini" | ...
    deprecated: bool = False
    source: str = ""                       # provenance: highest contributing rung
    fetched_at: str | None = None          # ISO 8601 when a live fetch contributed
    field_sources: dict[str, str] = ...    # per-field provenance: field name -> supplying rung or merge face (merged/default)
    api_caps: dict[str, bool] | None = None  # live API's capability verdict (a composed row carries None)
    api_caps_exhaustive: bool = False      # True = the verdict replaces the bundled ladder (mode B)
    consumer_reasoning_block: dict = ...   # RUNTIME-ONLY stamp: the files' merged block when a consumer rung supplied the row; never parsed from files
    raw: dict = ...                        # provider-native payload (verbatim)
```

Behavioral flags that drive wire-format decisions (OpenAI reasoning-model
marker, Anthropic `sampling_deprecated`, the reasoning mapping and
`reasoning_text` of spec 110/112, `structured_output`) are ordinary row
fields. `reasoning_model` drives OpenAI/vLLM
`max_completion_tokens`; `sampling_deprecated` drives Anthropic's
sampling refusal. Read via
`ModelInfoLookup.flag(id, name)`: exact row, else longest family row, else False; an unknown flag NAME is refused loud (`LLMKitRequestError`
naming the known flags). Every request-time
fact is read from the resolved row; no module reads bundled data directly.

`source` is the highest rung that contributed any field: `"live"` |
`"bundled-exact"` | `"consumer-exact"` | `"bundled-family"` |
`"consumer-family"` | `"bundled-row"` (a direct `ModelInfoLookup.lookup()`
read of a bundled row -- the reader stamps every bundled-file row
`SOURCE_BUNDLED_ROW`) | `"bundled-defaults"` (capabilities only --
`SOURCE_BUNDLED_DEFAULTS` is the set's constant, but compose()
stamps the top-level `source` as the highest rung;
"bundled-defaults"
rides `field_sources["capabilities"]` when the trust fallback fills
the flags). A family or bundled-defaults
contribution is a claim about a SIBLING or a trust fallback, not
the id itself; consumers that must not act on guesses check `source`.

`capabilities` has a fixed vocabulary of boolean flags
(`CAPABILITY_FIELDS` in the library):

- `completion` -- chat / text generation
- `vision` -- accepts image input
- `embedding` -- produces embeddings
- `embed_images` -- local image embeddings (onnx provider, spec 106)
- `transcription` -- audio -> text (onnx provider, spec 106; ONNX's
  original spelling -- the CLI grades it beside `audio_transcribe`)
- `tool_use` -- supports function / tool calling
- `thinking` -- supports extended thinking / reasoning
- `code_execution` -- can execute code
- `structured_output` -- JSON-mode / schema-constrained output
- `audio_transcribe` -- audio input -> text (the transcribe door)
- `audio_speak` -- audio output (the speak/synthesis door)
- `pdf` -- PDF input
- `image_output` -- generated-image bytes on the response face (spec 117)

Every field is always present in the `capabilities` dict (defaults to
`False`), so consumers can query `info.capabilities.get("vision", False)`.
The audio keys name a model's audio DIRECTION (`audio_transcribe`:
input; `audio_speak`: output). Which endpoint serves a direction is
the provider's wire fact: the CLI grades door support from these keys,
and a wire that does not serve the direction refuses the call.
New fields are added to `CAPABILITY_FIELDS`; providers translate their
native flags to the canonical name.

## The `raw` escape hatch

Anything a provider offers that the canonical shape does not capture goes
in `ModelInfo.raw`. Consumers should not depend on `raw` for portability.
Promotion of a field from `raw` to canonical is a deliberate, library-level
decision.

## Providers only translate

A provider's `list_models_full()` / single-model fetch translate the native
API payload into a PARTIAL live row: only the fields the API declared, plus
the capability-verdict fields (an `api_caps` overlay set, and
`api_caps_exhaustive` marking a COMPLETE capability set). A
translate function never reads bundled data, never takes a consumer
argument, and never fills a gap. Missing means absent; the client's
`resolve()` fills it.

- **Anthropic:** `GET /v1/models` returns a `capabilities` block (nested
  `{"supported": bool}` dicts). Mapping: `image_input` -> `vision`,
  `thinking` -> `thinking`, `code_execution` -> `code_execution`,
  `structured_outputs` -> `structured_output`, `pdf_input` -> `pdf`.
  Context window from `max_input_tokens`; max output from `max_tokens`.
  The block is not exhaustive: `completion` and `tool_use` are filled by
  the ladder.
- **Ollama:** `GET /api/tags` then `POST /api/show` per model. The
  `capabilities` array maps `completion`, `vision`, `embedding`,
  `tools` -> `tool_use`, `thinking`, `insert` -> `completion`,
  `audio` -> `audio_transcribe` (the audio-INPUT face; Ollama has no
  speak wire, so `audio_speak` is never set from its payloads). When
  the payload carries a non-empty
  `capabilities` array the row is marked `exhaustive`: a flag the array does
  not list is genuinely absent (embedding-only models stay
  `completion: False`). An EMPTY array stays non-exhaustive (the
  translated row keeps the default capability ladder). With no `capabilities` field the row is not
  exhaustive. Context window from `model_info[<arch>].context_length`;
  family from `details.family` (architecture if missing or empty).
  `max_output_tokens` is absent (Ollama does not expose it).
- **OpenAI:** `GET /v1/models` returns `id`, `object`, `owned_by`. The live
  row carries no capabilities and no limits; everything else comes from the
  ladder's bundled rungs.
- **Gemini, vLLM:** translate their list payloads the same way
  (vLLM's `max_model_len` is a live context-window field).
- **ONNX, mock:** no live API; their rows ride the ladder like every
  other provider (ONNX from bundled rows; the mock declares a live-style
  exhaustive capability verdict on its served rows).

Each provider DECLARES in `ProviderCapabilities` whether it has a live
source for the ladder (`supports_model_info_fetch` for single-model fetch;
a live list call otherwise).

## THE RESOLUTION LADDER

`resolve()` (module-level, `llmkit.model_resolve`) is the ONE place model
facts merge. It is called by the client only. The rungs, highest first:

1. **Caller table** -- pricing only: the `ClientConfig.pricing` table is an
   explicit top rung for the `pricing` field. The ladder itself carries no
   pricing-table parameter: the engine reads the table at cost time
   (``_pricing_for`` -- caller-pricing wins before the resolved row is
   consulted), so a consumer corrects a stale price without editing data
   files while ``compose()`` stays the one merge.
2. **Provider live row** -- the partial row the provider translated.
   Its `api_caps` field carries the live API's capability merge and
   its `api_caps_exhaustive` field marks mode B (both promoted out
   of the legacy raw convention; `raw` keeps the provider payload
   verbatim, so consumers reading `raw` see exactly what the
   provider sent). `compose()` reads both fields; a legacy
   `raw`-carried copy is popped before the merged row is stored,
   never read as a verdict. Provenance: in mode B `field_sources["capabilities"]`
   stamps `live`; the non-exhaustive overlay stamps the
   `api_caps_overlay` provenance entry as `live` (the overlay face,
   not to be confused with the `api_caps` field: the composed row
   carries None there).
   An `api_caps_exhaustive` verdict without its `api_caps` frame is a
   malformed translation: `compose()` refuses typed instead of
   silently falling back to the bundled ladder.
3. **Bundled exact** row (`models` key).
4. **Consumer exact** row (consumer-provided data, same schema).
5. **Bundled family** -- boundary-safe longest prefix from the one ordered
   family list (rides the `bundled-family` provenance stamp like its
   sibling rung).
6. **Bundled family, base id** -- for a colon-tagged id, the bundled EXACT
   row of the base id (the part before the colon).
7. **Consumer family** (same matcher).
8. **`defaults`** -- capabilities only: the explicit trust fallback.

The merge is FIELD BY FIELD: the first rung that declares a field wins; a
field no rung declares stays `None` / absent. Rungs 5 and 6 are ordered
family-first for a colon-tagged id: the boundary-safe longest-prefix match
is the more specific face, and `compose()` appends it before the base-id
exact row (the scalar and capability merges both read that order). Three
rules refine this:

- An `exhaustive` live capability set REPLACES everything below it for
  capabilities: absence means absence, the lower rungs and `defaults` are not
  consulted for that dict.
- `deprecated` is OR'd across all rungs: any rung that declares it
  true wins true (one deprecated family sibling marks the model).
  NO rung can clear it -- the merge reads typed bools, `any()` wins,
  and the provenance entry names the `merged` face, not a rung;
  unmarking a model is a data edit, not a merge output.
- `defaults` never supplies anything but capability flags (absent flags are
  `False`). A model with no row at any rung and no live row resolves to
  `None` -- never a guess.

Seams and honesty:

- Provenance rides every result (`ModelInfo.source`, `fetched_at`,
  `field_sources`). `source` is the headline: the highest rung that
  contributed anything. `field_sources` is the detail: each scalar field a
  rung declared maps to that rung (`live`, `bundled-exact`, `consumer-exact`,
  `bundled-family`, `consumer-family`). A field nobody declared has no
  entry -- except the two merge-decision faces: `deprecated` always reads
  `merged` (the OR across rungs is its own face) and a display_name no
  rung declared reads `default` (the request's id standing in).
  `capabilities` has ONE entry naming the rung that supplied the block
  (`bundled-defaults` when none did; `live` when an exhaustive live set
  replaced the ladder), and `api_caps` reads `live` when API-declared flags
  were overlaid. The provider's own listing builds the `api_caps` contract:
  a live row carries the `api_caps` field (+ `api_caps_exhaustive`)
  -- an exhaustive set replaces the capability ladder, otherwise it
  overlays it key by key; the row's `raw` stays the provider
  payload verbatim. `fetched_at` stays row-level. A consumer deciding
  whether a
  value is a live claim (a context window, say) reads `field_sources`, never
  `source`: a live row can carry a bundled context window.
- `ModelInfoLookup` is data access only (below); rung selection and field
  merging live in `resolve()` and nowhere else.
- **Failure honesty, two states.** A live-fetch failure raises from the
  provider's hook; the resolution ladder catches the typed
  transport/decode net on that call (the provider/transport error
  family plus the httpx/decode wire faces; one home,
  `_TRANSPORT_DECODE_NET`), logs a WARNING, and resolves from the
  remaining rungs -- degrading only true outage faces. The
  remaining typed faces (configuration, request, lifecycle,
  json-parse, not-supported) propagate from the
  boundary: the caching caller logs them at ERROR and serves the
  bundled composition on that request (never failing the completion),
  and a degraded row is marked to the caching caller and NOT cached:
  the next call retries the live fetch. Programming-shaped errors
  propagate bare (a hook bug is not a transport failure). A `None`
  from the provider is the server's honest negative ("not there") and
  the ladder continues; it is cached as a normal result. A hook raising
  its own `BaseException` (the kill-switch face) propagates.
- The library may fetch over the network on the first resolve of a model.
  Request time goes through the same ladder (spec 092: the async client uses
  `aresolve_model_info`, which runs the one sync implementation in a worker
  thread). The engine passes the resolved `ModelInfo` to payload builders as
  the `model_info` keyword. A payload builder or pre-flight hook called
  WITHOUT a row (direct provider use) calls `resolve()` itself: still the one
  ladder, never a bundle read. A metadata failure never fails a completion:
  the request proceeds on the bundle-composed row, which is not cached, so the
  next call retries the fetch.
- **Single door, pinned.** `model_info` and `model_resolve` call
  `get_lookup` (`model_read` is the parser the door runs,
  not a lookup caller). A conscious allowlist (pinned by
  `tests/test_single_door_pin.py`) holds the bundle-level reads: the
  provider-level fallthrough output cap (`output_cap.py`), Anthropic error
  billing codes (`anthropic/sse.py`), and the
  CLI `sampling_deprecated` check (`cli_helpers/model_parsing.py`; the CLI
  layer may not import `model_resolve`). The door's public module-level read
  helpers ride the same allowlist: `bundled_model_ids(provider)`,
  `bundled_prefix_matches(provider, prefix, model_id)`,
  `billing_vocabulary(provider)`, and `bundled_model_row(provider,
  model_id)` (the per-model fact read outside the ladder -- the
  CLI capability check's bundled-verification rung). Adding to
  the list needs the maintainer's explicit approval.

### Cache ownership

The CLIENT owns the resolved-row cache: per (provider, model id) on the
client instance, single-flight so concurrent first calls pay one round
trip, successful (non-degraded) results only. Providers hold only
transport-level memoization (an HTTP fetch cache, bounded, single-flight);
they never cache a resolved or merged row.

A degraded (outage) resolution caches nothing by design: the
resolve-once law admits successful, non-degraded results only, so
every call during an outage retries the live fetch (pinned).

### Consumer data (`ConsumerModelData`)

Consumer-provided files use schema 4 and the same strict loader as the
bundled files; a file with any other `schema_version` (schema 2 included)
fails LOUD at construction with an error naming the version found and the
version required. Consumer data is per-instance (two clients, two
datasets); multiple files per provider, file order = precedence. A consumer
file's exact rows, family rows and `models` participate in the ladder at
rungs 4 and 7; a consumer file need not declare `defaults` (the bundle's
`defaults` stays the one trust fallback; a present-but-malformed consumer
`defaults` still fails loud). A consumer row never overrides a bundled
EXACT row for a field the bundled row declares.

Consumer files may declare their own top-level ``reasoning`` block
(schema 4; the strict loader validates it). The blocks are captured
per file and ``ConsumerModelData.reasoning_block()`` returns them
merged in file order — later files win shared profile names and
other top-level keys; the merged face is a fresh dict sharing
nothing with the instance. Runtime law: ``compose()`` stamps the
merged block (``ModelInfo.consumer_reasoning_block``, a
RUNTIME-ONLY field — never parsed from a file: the strict loader's
key allowlists do not carry the name, so a file declaring it fails
loud; bundled-only answers carry None) when a consumer rung heads
the merge, or when a consumer rung supplied the row's
``reasoning_profile`` — an advertised profile always carries its
own block, or resolve would refuse what the merge itself declared;
pure gap-fill merges stay bundled answers. ``_profile_for`` resolves
profiles against the stamped block overlaid on the shipped block —
consumer profiles SHADOW shipped names of the same key; the shipped
block stays the fallback for anything the consumer files leave
undeclared, including ``default_profile``. The load-time guard
mirrors the runtime law: a consumer row's ``reasoning_profile``
validates against the file-local profile names OR the shipped
bundle's names, so a drop-in row can reference a shipped profile
without embedding the shipped block. A provider with no shipped
reasoning block still refuses at resolve (the shipped-block-first
law is unchanged). The shipped face is load-shaped and
file-scoped: it is consulted only when a row actually names a
profile outside the file's own set, at most once per file (the
rows and family guards share one memo). Cross-file consumer
references refuse at load: a drop file stays self-sufficient even
when two consumer files would merge at runtime.

**WHY THE JSON EXISTS:** to account for provider variability and missing
pricing APIs -- which is also why consumers must be able to specify their
own JSON. The files are snapshots; the ladder makes the API the living
source and the JSON the floor, never the ceiling.

## Pricing

Pricing is an ordinary field of the ladder with NO live rung (no provider
exposes prices). `resolve()` returns `ModelInfo.pricing` using the same
rung order as every other field, with the caller's `ClientConfig.pricing`
table as the explicit top rung (a consumer can correct a stale price
without editing files). Table rows normalize at the boundary via
`coerce_pricing()` (one home): the canonical `ModelPricing` passes the
typed rate gate; legacy hand-written `(input, output[, cached])`
tuple overrides convert once there; anything else refuses loud
(non-finite/negative rates never ride the sums).

`ModelPricing` carries the per-million rates: the base block
(`input_per_million`, `output_per_million`, `cached_input_per_million`,
`cache_write_per_million`) plus two optional axes -- `tiers` (per-request
long-context cliffs over `over_prompt_tokens`) and `rate_steps` (effective
dates). `ModelPricing.complete` is the membership law.

`compute_cost` is pure: it takes a `ModelPricing`, a usage record and the
date, and nothing else -- no table, no consumer lookup, no id matching. It
selects per-request CLIFFS (the last tier whose threshold the prompt
package exceeds re-prices the whole request), selects the last `rate_steps`
entry whose `effective_from` has arrived, and bills
`cached_input_tokens` / `cache_creation_input_tokens` as SUBSETS of the
canonical `input_tokens` package, each at its own rate. A model whose
resolved row has no pricing costs `None` (not 0, not a guess).
`record_usage` costs from the resolved `ModelInfo.pricing`.

### Pricing provenance (2026-09-19 data sweep)

The bundled JSON is the pricing source llmkit SHIPS, a **snapshot, not live
rates**:

- **No provider exposes pricing via API.** Verified 2026-09-19: OpenAI
  `GET /v1/models` returns `id`/`object`/`owned_by`/`created` only;
  Anthropic `GET /v1/models` returns capabilities and token limits but no
  prices; Gemini `models.list` returns token limits but no prices. Pricing
  exists only on each provider's public pricing page (HTML). There is no
  runtime re-verification path; the data is as fresh as the last manual pass.
- **What the numbers are:** documented standard-tier rates in USD per 1M
  tokens as of the file's `verified_at` date. For OpenAI, "standard tier" is
  the short-context (<=272K) column; long-context rates are higher where
  documented (per-entry `_note`; known cliffs live in `tiers`, published
  date steps in `rate_steps`). Gemini output prices include thinking tokens.
- **Staleness is expected.** A cost is a reference estimate, not billing
  truth; surface the snapshot date when feasible.
- **Verification is manual and batch.** Each provider file carries a `_meta`
  block (below). Per-entry `_note` records verified / stale / unverified
  status. The 2026-09-19 pass is documented in
  `research/2026-09-19-model-data-verification.md`.
- **Refresh is a non-goal for now.** Refresh = another manual research sweep
  that updates the JSON and bumps `verified_at`.

### `_meta` block (top-level, loader-tolerated)

The loader does not read `_meta`; it exists so the provenance promise is in
the data file itself. Convention (not enforced):

- `source` (str): the URLs fetched, with the fetch date.
- `verified_at` (str, ISO date): the most recent manual verification pass.
- `pricing_promise` (str): what the stored tier means for this provider;
  absent for pricing-less providers (ollama, onnx).
- `notes` (str, optional): file-level caveats.
- `refresh` (str, optional): how the file is kept current.

Per-model verified status lives in the free-form `_note` key:
`"Verified <date> ..."`, `"... (unverified)"`, or `"UNVERIFIED: ..."`.

## The default output cap

EVERY provider always sends a max-output cap, whether or not its API
requires one. It is computed in one place, `llmkit.output_cap`, from the
RESOLVED row only, in this order: (1) the row's explicit
`default_max_tokens` (deliberate exceptions only); (2) calculated:
`min(max_output_tokens if known, max(floor, min(32768, 10% of
context_window)))`, capped at half the window, where floor is 4096 and
16384 for `thinking: true` rows (thinking tokens count against the cap
on OpenAI, Gemini and Ollama); (3) the provider's top-level
`fallthrough_max_tokens` (a positive int per provider file), used when the
row or its window is unknown; when a file declares none (onnx today) the
last-resort constant `LAST_RESORT_TOKENS = 8192` applies. The result is an
`int` plus a source stamp (`bundle` / `calculated` / `fallthrough` -- `bundle`
means the RESOLVED row declared `default_max_tokens`, whichever rung
supplied it; there is no direct bundle read). Caller
`options` always override. Wire names: OpenAI `max_tokens` /
`max_completion_tokens` (reasoning models), Anthropic `max_tokens`, Gemini
`generationConfig.maxOutputTokens`, Ollama `options.num_predict` (the
canonical `max_tokens` option maps to it). `max_output_tokens` is the
model's hard limit; a cap above it is refused by OpenAI and Anthropic, so it
clamps the calculation.

The client engine resolves the model on every call (cache hit after the
first), computes the cap and the per-message byte cap from the resolved row,
and passes the row to the payload builder. There is no bundle fallback
inside a builder: a model that resolves to `None` is handled by the engine
(refusal or the provider's documented unknown-model trust, spec 040).

The context window is taken as the source reports it. Ollama's configured
`num_ctx` is not visible to its API; a consumer who sets one should also
pass a matching cap in `options`.

## JSON file format (schema 4)

**Scope: the bundled provider file is the canonical home for all
llmkit-bundled provider metadata** -- exact model rows, ordered family
rows, the capability `defaults`, and provider-level error knowledge
(`error_taxonomy`). Anything llmkit bundles about a provider that is
curated data rather than logic lives in this file.

```json
{
  "schema_version": 4,
  "provider": "openai",
  "defaults": { "completion": true, "tool_use": true },
  "families": [
    { "prefix": "whisper", "capabilities": { "completion": false, "audio_transcribe": true }, "complete": true },
    { "prefix": "o1", "capabilities": { "tool_use": false, "thinking": true } }
  ],
  "error_taxonomy": {
    "billing_codes": ["insufficient_quota", "credit_balance_exhausted"],
    "billing_phrases": ["check your plan and billing details"]
  },
  "models": {
    "gpt-4.1": {
      "context_window": 1047576,
      "capabilities": { "completion": true, "tool_use": true, "vision": true },
      "pricing": { "input_per_million": 2.00, "output_per_million": 8.00 },
      "display_name": "GPT-4.1",
      "tier": "flagship",
      "deprecated": false
    }
  }
}
```

Field contract:

- `schema_version` (int, required): the loader enforces `SCHEMA_VERSION = 4`.
  Any other value (older schemas, the legacy flat shape) raises
  `ValueError` at load time naming the version found and the version
  required. An ABSENT bundled file warns once and surfaces as an empty
  cache (retryable -- the next lookup re-attempts) for
  stub-declared providers only; a non-stub implemented provider with
  no bundle is a broken install and fails typed
  (`LLMKitConfigurationError`) beside a corrupt file;
  a file that EXISTS
  but is corrupt JSON or schema-invalid RAISES `LLMKitConfigurationError`
  (a broken install fails loud, never silently degrades);
  `ConsumerModelData` wraps load failure into `LLMKitConfigurationError`
  at construction. There is no compatibility shim for older schemas;
  consumer files must be migrated.
- **Strict key allowlists**: the loader rejects unknown keys at every level,
  naming the offender (`openai/gpt-5.6-sol: unknown key(s)
  ['contect_window']`; the loader names `{provider}/{model_id}`, never the
  filename). Rationale: the bundled JSON ships in the same wheel as the
  loader, and a typo'd key (`context_widnow`, `prcing`) must not load
  silently. Allowed keys are module constants in
  `model_info_parse.py` (the reader imports them upward):
  - top-level: `schema_version`, `provider`, `_meta`, `defaults`,
    `fallthrough_max_tokens`,
    `minimum_output_cap` (route-keyed floors, spec 116), `families`,
    `error_taxonomy`, `reasoning`, `models`
  - row fields: `default_max_tokens`, `max_output_tokens`,
    `capabilities`, `pricing`,
    `display_name`, `tier`, `deprecated`, the behavioral row fields
    `reasoning_model` and `sampling_deprecated` (both optional bool,
    tri-state: absent means no rung declared it; `reasoning_profile` is an optional string naming a profile in the file's top-level `reasoning` block (templates + named profiles + optional `default_profile`, ollama only); absent means no rung declared it, and a reasoning request on such an
id is refused. A profile's off/on/max rungs follow spec 110's
rung-selection law: medium when the row lists one; else the
next-lowest level; when the row has no true off, off rides the lowest
face and on the next-highest above it; max the vendor's highest. `structured_output` stays a capability flag and `reasoning_text` stays a vllm-only row key; neither folds into a separate field), `_note`, `verified_at` (strict YYYY-MM-DD),
    `source` (a string)
  - family row additionally: `prefix` (required), `complete`
  - pricing: `input_per_million`, `output_per_million`,
    `cached_input_per_million`, `cache_write_per_million`, `tiers`,
    `rate_steps`, `verified_at`; tier rows: `over_prompt_tokens` (positive
    int, strictly ascending) + the four rate members (input/output
    required); step rows: `effective_from` (strict YYYY-MM-DD, strictly
    ascending) + the four rate members + optional `tiers`
  - error_taxonomy: `billing_codes`, `billing_phrases`
  - provider extras: a per-provider allowlist of additional row keys. `onnx`
    allows `task`, `io`, `task_config` (spec 106); they are carried on the
    resolved row for the onnx provider and are allowed in no other
    provider's file.
    `_meta` and `_note` are plain known keys. The `capabilities` sub-dict is
  validated against `CAPABILITY_FIELDS`: an unknown capability key
  is REFUSED AT LOAD (`ValueError` naming the known set -- the
  loader is the enforcement point, not the CI test;
  `test_bundled_json_schema.py` additionally asserts the canonical
  vocabulary on the shipped data).
- `provider` (str, optional, defaults to the filename prefix). A declared
  value that disagrees with the load key is a hard load error: the
  per-provider extra-key allowlist depends on the load identity.
- `defaults` (dict[str, bool], required in bundled files): the capability
  flags an UNKNOWN model gets when no rung declares them. An explicit trust
  decision, not data. Absent keys default to `False`.
- `families` (ordered list of rows, optional): rows applied by model-id
  prefix to ids with no exact entry. Every `models` key is also a prefix row
  for its own tagged and dated variants (the id's own exact row answers for
  itself; capability and flag fallback read `families` rows only, so a model
  key's capabilities never leak onto its variants). A family row may carry ANY row field,
  including `capabilities` and `complete`. `complete: true` makes the row's
  capability set exactly `capabilities` (absent flags `False`) so a row
  cannot leak `defaults` into a non-chat family (whisper/tts/dall-e);
  otherwise the row overlays. Matching is longest-prefix with the boundary
  rule below; among equal prefixes the first row in file order wins; there
  is no merge across family rows.
- **Boundary rule:** a prefix matches only when the next character after it
  is `-`, `.`, `/`, or `:`, or the id ends exactly at the prefix. `gpt-5`
  matches `gpt-5.5-...` and `gpt-5`, NOT `gpt-50-...`; `o1` does NOT match
  `o10`. The boundary set (`PREFIX_BOUNDARY_CHARS` in `model_info_parse.py`)
  lives in one place; data files never repeat it.
- `models` (dict, required): provider-native model id -> row.
- Row fields are all optional:
  - `context_window` (int): max input tokens; type mismatches raise
    `ValueError`.
  - `default_max_tokens` (positive int), `max_output_tokens` (positive int).
  - `capabilities` (dict[str, bool]): keys from `CAPABILITY_FIELDS`; non-bool
    values raise `ValueError`.
  - `pricing` (dict): the rate members above; missing keys mean the model is
    not priced.
  - `display_name` (str), `tier` (str, free-form), `deprecated` (bool,
    default `False`).
- `error_taxonomy` (dict, optional): provider-level error knowledge consumed
  by the billing-detection algorithm (spec 090). `billing_codes`
  (list[str], default `[]`): exact, case-insensitive allowlist of
  structured error identifiers that mean billing exhaustion, matched with
  equality. `billing_phrases` (list[str], default `[]`): tight multi-word
  phrases matched case-insensitively as substrings of the error-MESSAGE
  field; bare single words (`quota`, `credit`, `billing`) are banned. An
  empty list (Gemini today) means 429s are always `LLMKitRateLimitError`
  under the data. Both fields are optional.

## `ModelInfoLookup` (data access)

Lives in `src/llmkit/model_catalog.py`, sealed + re-exported by
`src/llmkit/model_info.py`. One class handles JSON file loading,
caching and validation for all providers, and exposes the rows as data. It
never merges and never selects a rung.

```python
class ModelInfoLookup:
    def __init__(self, provider: str) -> None: ...
    def lookup(self, model_id: str) -> ModelInfo | None: ...       # exact row, private copy
    def exact_row(self, model_id: str) -> ModelInfo | None: ...    # exact `models` row (no source stamp)
    def family_lookup(self, model_id: str) -> ModelInfo | None: ...  # longest-prefix family row (a COPY)
    def flag(self, model_id: str, name: str) -> bool: ...          # allowlisted behavioral flags
    def capabilities_for(...) -> ...: ...                          # capability block accessor
    def family_capabilities(self, model_id: str) -> ...: ...
    def reasoning_block(self) -> dict[str, Any] | None: ...
    def lookup_context_window(self, model_id: str) -> ...: ...
    def prefix_matches(self, prefix: str, model_id: str) -> bool: ...
    def defaults(self) -> dict[str, bool]: ...
    def iter_models(self) -> Iterator[ModelInfo]: ...
    def billing_codes(self) -> frozenset[str]: ...                 # spec 090
    def billing_phrases(self) -> tuple[str, ...]: ...              # spec 090
    def fallthrough_max_tokens(self) -> int | None: ...
    def minimum_output_cap(self) -> dict[str, int] | None: ...
    def reload(self) -> None: ...
    def load_succeeded(self) -> bool: ...
```

`provider` is the provider key; the class loads `data/{provider}_models.json`
on first access and caches it in memory (a bundled-FILE access cache,
NOT the client's resolved-row cache -- resolve() owns that, spec 050).
`family_lookup()` returns a COPY (the
shared singleton row is never mutated). `reload()` clears the cache for
tests and live edits. Only `model_info`, `model_info_parse` and
`model_resolve` read bundled rows (the parser half executes in
`model_read.py`, the sibling reader the doors import); a test pins
that no other module does.
Duplicate model ids are structurally impossible within one file: exact ids
parse into a dict (JSON object keys are unique by the reader), and a family
row's `prefix` may equal an exact id by design -- a variant-bearing base id
is both rows at once (the exact row answers the base id, the family row
answers its prefixed variants). Each provider's bundle is its own id
namespace; ids never collide across files because the loader parses one
file per provider. A duplicate JSON key rides the standard reader
(admission keeps the last value silently) -- the shipped-bundle hygiene
rider, not a runtime gate.

## `render_capabilities`

The library provides a single `render_capabilities(info)` function that
takes a `ModelInfo` and returns a human-readable string. The CLI's `/caps`
command calls this; any other consumer calls the same function. The output
is provider-agnostic because the input is canonical.
