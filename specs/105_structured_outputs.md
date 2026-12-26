# 105 -- Structured Outputs (Anthropic + Ollama)

This spec covers strict structured-output enforcement on Anthropic
and Ollama, the shared schema machinery in `llmkit.schema_utils`,
and the client-side fail-loud contract for provider schema
limitations. It supersedes the per-provider `format_schema` notes in
spec 040 and the contract section in spec 070 (which now point here).

## Shared machinery: `llmkit/schema_utils`

Two provider-shared pieces of logic, extracted so OpenAI and
Anthropic have a single source of truth:

- `inject_additional_properties_false()` -- the spec 093
  structural-key walker. Injects `additionalProperties: false` on
  every object (required by strict JSON-schema mode on both OpenAI
  and Anthropic, otherwise HTTP 400). Idempotent; recurses only into
  structural keys; metadata keys (`default`, `examples`, `const`,
  `enum`) untouched. Both OpenAI's and Anthropic's converters import
  it directly from `llmkit.schema_utils` (the one home; no
  provider-local re-export exists).
- `validate_schema_against_profile()` + `SchemaSupportProfile` --
  the fail-loud pre-flight. A provider with a restricted schema
  dialect ships a profile (banned keywords with human-readable
  reasons, `format` whitelist, `minItems` literal set); the shared
  walker rejects the first unsupported feature with an
  `LLMKitRequestError` naming the offending key at its JSON
  path (`$.properties.x`), BEFORE any HTTP traffic.

### Anthropic profile

`ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE` encodes the documented
"JSON Schema limitations" (the Anthropic structured-outputs GA doc):

- **Banned** (raise, naming the key): numeric constraints
  (`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`/
  `multipleOf`), string length constraints (`minLength`/`maxLength`),
  array constraints beyond `minItems` 0/1 (`maxItems`/
  `uniqueItems`), `oneOf`, `patternProperties`, `propertyNames`,
  `additionalItems`, `contains`, `prefixItems`, and conditionals
  (`not`/`if`/`then`/`else`).
- **`additionalProperties`** must be `false` if present (missing is
  auto-fixed by the walker; an explicit `true`/schema is rejected).
- **`minItems`** only `0` or `1`.
- **`enum`/`const`** members must be primitives or null (bools are
  rejected: the documented list is "primitives and null" and the
  engine treats booleans inconsistently).
- **`format`** whitelist: `date-time`, `time`, `date`, `duration`,
  `email`, `hostname`, `uri`, `ipv4`, `ipv6`, `uuid`.
- **`pattern`**: no backreferences, no lookahead/lookbehind, no
  `\b`/`\B` (mechanical scan; a full regex parser is deliberately not
  implemented). Backreferences are caught by a dedicated regex
  (the named spellings `(?P=name)` / `\k<name>` / `\k'name'` /
  `\k{name}` are caught too -- the same wire-unsupported feature
  spelled another way)
  (`\1`-`\99` and the `\g<n>` forms) on top of the literal marker
  scan -- the marker scan alone only saw lookahead/lookbehind/`\b`,
  so a pattern like `"(a)\1"` slipped through; the dedicated regex
closes that gap. A `\1` inside a character class (or after an
  escape) is a literal backslash-digit pair, not a backreference:
  those positions are skipped rather than rejected (the fail-loud
  contract rules real backreferences outside the masks).
- **`allOf` + `$ref`** in the same branch: rejected (the engine
  cannot compile the combination). `anyOf`/`allOf` alone,
  `$ref`/`$defs` (internal), `const`, `default`, `required`, and
  basic types are supported.

Schemas deeper than `_MAX_SCHEMA_DEPTH` (100) -- including
self-referential cycles, which are not mechanically decidable in one
pass -- raise `LLMKitRequestError` naming the depth limit
instead of a bare `RecursionError` . A genuinely cyclic
schema that stays shallow enough to terminate is the only case that
reaches the API; Anthropic 400s loudly there -- still fail-loud, just
server-side. The same escape applies to any future feature the
profile misses: the API rejects it, the
error surfaces, and the profile gets a data-edit.

**Size cap:** a serialized `format_schema` body is hard-capped at
1 MB (`_MAX_SCHEMA_BYTES`); anything larger raises
`LLMKitRequestTooLargeError` before any wire call. The cap measures
UTF-8 bytes (astral-plane characters cost up to 4 bytes each), not
characters.

## Anthropic: `output_config.format` (strict path)

- **Wire field:** `output_config.format =
  {"type": "json_schema", "schema": {...}}` -- GA, no beta header.
  The old `output_format` field + `structured-outputs-2025-11-13`
  header is the deprecated transition form and is not used.
- **Pipeline** (in `_format_schema_to_output_config`):
  canonicalize (type/size) -> validate against the profile ->
  inject `additionalProperties: false` (spec 093 walker) -> build
  the wire field. No system-prompt nudge on the strict path (the
  schema is the enforcement; a nudge would be redundant and cost
  tokens). The strict routing is enforced as a defensive invariant
  in BOTH directions (convert.py): a strict schema reaching the
  nudge raises `LLMKitNotSupportedError`, and a non-strict schema reaching
  the `output_config` path raises `LLMKitConfigurationError` —
  a routing violation is fail-loud, not silent misdelivery.
- **Model gate:** `_check_structured_output_support` reads `capabilities["structured_output"]` from the
  CLIENT-RESOLVED ModelInfo row (spec 050) before the request. A
  resolved `false` -> `LLMKitConfigurationError` hinting at the
  supported families. Unknown/new models resolve through the
  provider `defaults.structured_output: true` (schema 4, spec 050) --
  new 4.5+ line models pass without a data refresh; if the default
  is ever wrong, the API 400s loudly (fail-loud preserved,
  server-side).
- **Model compatibility** (Anthropic docs): Fable
  5/5.1, Mythos 5/5.1/Preview, Opus 4.5/4.6/4.7/4.8/5, Sonnet
  4.5/4.6/5, Haiku 4.5. Older (4.1/4.0/3.x) not supported.
- **Response path:** the guaranteed-valid JSON arrives in the text
  content block; the existing response parser handles it unchanged
  (test: strict-path text passthrough).
- **`strict=False`** is unchanged from before: the best-effort
  system-prompt nudge, with its warning that enforcement is not
  guaranteed.
- **Escape hatches** (documented, not handled): `stop_reason:
  refusal` / `max_tokens` truncation can break conformance; enum
  string casing is not guaranteed.

### Anthropic provider data changes

- `defaults.structured_output: true` (Gemini precedent: feature is GA
  across the supported line; new models resolve correctly without a
  refresh).
- No explicit `structured_output: false` rows ship today: the one
  negative row the design carried (the exact `claude-opus-4-1` entry)
  was retired from the data when the model fell off the API
  (404) -- the bundled `models` map carries only current 4.5+ line
  models, and an unknown/retired id resolves through the defaults.
  The ladder still honors an explicit per-model `false` (exact beats
  default) should one ever be needed; the gate's tests exercise the
  refusal through a stubbed lookup.
- No family-list rows (every supported model carries an exact row).
- `_meta.source` carries the structured-outputs compatibility doc +
  fetch date.
- **Consequence:** `structured_output` reads `true` for all bundled
  Anthropic models in `llmkit models` output -- a correct, intended
  change (the live `/v1/models` API declares the capability; the
  JSON fills the offline ladder).

## Ollama: strict remap + cloud gate

Ollama's `format` field has two real wire semantics: a JSON Schema
dict (grammar-enforced structured output) or the string `"json"`
(loose free-form mode). There is no separate strict flag.

- `ResponseSchema(strict=True)` -> the unwrapped schema dict
  (grammar-enforced; the schema IS the strict mechanism).
- `ResponseSchema(strict=False)` -> `"json"` (free-form mode; the
  `strict=False` contract is "falls back to a free-form JSON mode
  where supported").
- Plain dict -> `"json"` (a dict is always non-strict). The schema body is NOT sent in the non-strict case.

**Behavior change (call out in changelog):** `strict=False` /
plain-dict callers get loose `"json"`; the schema dict is not
sent on the wire.
No known real reliance; documented here.

### The cloud gate (per-model capability, not a blanket refusal)

The blanket "any cloud-tagged model + any format_schema ->
LLMKitNotSupportedError" refusal the original design carried is DEAD:
capability is PER-MODEL (a blanket refusal would gate models
the server supports; data beats a blanket refusal). The gate that ships:

- The gate rides the VARIANT bodies, first statement (the ordering
  pin: before payload building AND before the empty-messages check --
  the preflights carry only the wiring). The sync variants call
  `_check_cloud_structured_output`; the async twins call
  `_acheck_cloud_structured_output`, whose live step runs on a
  worker thread (the event loop never blocks on the /api/show
  fetch). Both faces compose the same shared helpers
  (`_cloud_gate_caps` + `_refuse_cloud_structured`) in
  providers/ollama/provider.py. The gate reads per-model facts
  through the resolution ladder's live step / the bundled rows
  (spec 110): a row WITHOUT the `structured_output` flag refuses;
  the `structured_output=True` per-call override is the consumer's
  tested assertion (the client/engine boundary check rides spec
  050).
- It fires (`LLMKitNotSupportedError` up front, before any HTTP traffic)
  only when: a `format_schema` is passed AND the model id is
  cloud-tagged AND no `structured_output=True` per-call override was
  passed.
- Cloud detection (`_is_cloud_model`): the LIVE server convention is
  the `:cloud` tag (`model:cloud` -- glm-5.3:cloud, verified live);
  the older `-cloud` suffix form is also accepted. Without a tag the
  whole id is the tag. A local model that happens to be tagged
  `cloud` is misgated -- an accepted tradeoff for a fail-loud gate.
- With the override, the call goes through: the override is the
  CONSUMER's tested assertion ("I tested this model myself"),
  riding regardless of metadata; their parse owns the result.
  `structured_output=False` = hard off (A/B drives); default None =
  metadata decides. See spec 110's "Structured output: the metadata
  + override design" section for the full ruling.

Rationale for the gate's existence: Ollama Cloud does not support
structured outputs on most routes and its failure mode is **SILENT
IGNORE** (200 OK with non-JSON text, no error -- ollama/ollama#16563,
#15260, #10937), which violates the fail-loud contract. The
`structured_output` flags on the bundled cloud model rows stay
honestly off (the silent-ignore failure mode is live-verified cloud
behavior); re-probe before ever stamping the flag on a cloud
variant.
The gate starts working automatically once Ollama ships the backend
(it is keyed off the tag convention, not a hard-coded list).

**Removed:** the `strict=True` `LLMKitNotSupportedError` (Ollama has no
strict flag, but the schema dict IS the enforcement), the
one-time best-effort warning (now a lie -- local enforcement is
documented, Cloud is gated), and the original blanket
cloud-refusal (superseded by the per-model gate above).

### prompt-grounding -- declined

Ollama's docs suggest "ideally" passing the schema as a string in
the prompt alongside `format`. We do NOT: it mutates the caller's
messages, costs tokens, and can interfere with a caller's own system
prompt. Payload-only. This is a known-but-declined alternative so a
future reviewer doesn't re-flag it; if the team ever wants it, it
should be an explicit `provider_options` opt-in, never a default.

## What is out of scope

- Strict *tool use* (`"strict": true` on a Tool) -- separate
  feature; shares the Anthropic schema limitations but a different
  wire path.
- Client-side response validation (re-parse + validate the returned
  JSON) -- the providers guarantee conformance except the documented
  escape hatches; a possible later opt-in.
- OpenAI -- already has native `response_format` strict mode (the
  walker moved to `schema_utils` but OpenAI's behavior is unchanged,
  including its own restriction set which is not validated
  client-side here).
- Gemini -- already has native `responseSchema`.

## Testing

- Shared walker: spec 093 guarantees re-asserted from
  `llmkit.schema_utils` (`test_format_schema.py::TestSharedWalker`).
- Anthropic validator: table-driven rejections (numeric, string
  length, `additionalProperties: true`, `minItems`, `oneOf`,
  `format` whitelist, complex `enum`, `allOf`+`$ref`, nested path
  naming) + clean-schema passthrough.
- Anthropic payload: strict sends `output_config.format` (schema +
  injected `additionalProperties: false`, no nudge, no system);
  the model gate's refusal is exercised through a stubbed
  unsupported-lookup (the bundled data carries no negative
  row); unsupported feature raises
  before HTTP; strict=False nudge path unchanged; stream strict
  carries the same wire field.
- Ollama: strict=True -> schema dict; strict=False / dict ->
  `"json"`; the per-model cloud gate (strict + non-strict, before
  HTTP); a cloud model with the data flag or the
  `structured_output=True` override completes; the override drives
  the call through regardless of metadata; no
  best-effort warning on local models.
- `test_models.py`: empty-capabilities Anthropic entry resolves
  `structured_output: true` via the bundled-data defaults.

Gate: full pytest green, `mypy --strict` 0 errors, pyflakes clean,
spec-drift tripwires 3/3.
