# 112 -- vLLM Provider (OpenAI-Wire Subclass: Discovery + Reasoning Text)

**Status:** implemented.

The provider uses schema-4 rows, partial live rows, and
client-side resolve().

## Protocol profile

The vllm provider hand-owns only the reasoning guard and the response
overlay (`vllm/convert.py`); the SSE machinery is openai's own,
profile-carried. The
openai and vllm wires differ only in data, carried by the frozen
`ProtocolProfile` (`providers/openai/profile.py`): provider key,
error label, reasoning-spec citation, route prefix, top_k hint, and
`reasoning_fields` (precedence order: `reasoning`, then
`reasoning_content`). `VLLM_PROFILE` is passed to the shared openai
`_build_payload`, `_validate_options`, `_is_reasoning_model`, and the
SSE `_openai_stream_step` (the framing rides
`llmkit.stream_pump`; `_process_openai_stream_line` consumes the
decoded DATA object); the profile
also carries the extra sampling params the wire accepts verbatim
(`top_k` rides the profile).
Reasoning text surfaces only when the profile has reasoning fields,
the row declares `reasoning_text` (`reasoning_declared`, default
False, fail-closed), and `include_reasoning` is not False. The
OpenAI profile has no reasoning fields. `vllm/sse.py` is deleted;
`vllm/convert.py` keeps only the reasoning guard and the response
overlay.

## Purpose

One provider (`vllm`), serving vLLM's OpenAI-compatible
chat/completions wire. The chat bodies are the FAMILY's: the
subclass rides the declared hook seams (`_chat_callables`,
`_reasoning_face`, `_chat_response_post_face`,
`_chunk_final_face`, `_stream_prepare_kwargs`,
`_stream_step_kwargs` -- spec 115's family law) and carries no
body copies; the family-bodies pin flags a body copy at its
def line. It exists for three behaviors the vLLM server
has that the real OpenAI wire does not:

1. **Discovery richness:** vLLM's `GET /v1/models` emits
   `max_model_len` per entry (the serving truth: the actual
   `--max-model-len` + rope config the server booted with).
   Real OpenAI's payload never carries it.
2. **Reasoning text on the wire:** with the server booted
   `--reasoning-parser <name>`, vLLM splits thinking out of
   `content` into a reasoning field whose SPELLING is
   server-parser-dependent (live-probed on the real server): the
   qwen3 engine parser emits `reasoning` on
   both the message and the stream delta; deepseek-style parsers
   emit the doc-standard `reasoning_content`. Either way it is
   text the real OpenAI chat-completions wire genuinely never
   returns. Extraction reads both spellings, engine field first,
   ONE home per twin (convert.py / the shared OpenAI stream
machinery), precedence documented at the site.
3. **Unauthenticated serving:** vLLM's common mode ignores auth
   entirely (the server only checks a key when booted
   `--api-key`).

The provider exists so those three behaviors get declared
honestly under their own provider identity (`vllm/...` model ids,
`VLLM_*` env vars) instead of silently bending the openai
provider's real-wire contracts.

## Motivation

The consumer harness routes to the house-tuned vLLM model, and
its ruling sends `include_reasoning=True` at every non-off
thinking level so the operator sees the deliberation head. The
real OpenAI wire has no reasoning-text contract, so the
capability rides the provider identity whose wire actually has it.
Precedent: the ollama provider -- an
OpenAI-ish-wire server that carries its own provider identity
because wire dialect and capability surface differ. vLLM is the
same case.

## Grounding

- `chat_template_kwargs` honored top-level: `enable_thinking
  false` -> a 4-token direct answer (no deliberation);
  `true` -> deliberation then answer. Effort levels honored per
  model vocabulary: qbb honored low/medium; qwen4 ships
  low/high/xhigh only -- medium is typed-refused, so its profile
  maps on -> effort low (the no-medium shape).
- `max_completion_tokens` accepted (openai-compatible field set).
- Tools: requires server boot `--enable-auto-tool-choice
  --tool-call-parser qwen3_coder`; then structured tool_calls
  parse clean on the wire. The model emits engine-format calls;
  the hermes-aliased `qwen3_json` does NOT parse them.
- Reasoning text: with `--reasoning-parser
  qwen3` booted: the sync message carries `"reasoning": "The user
  asks for 17*23..."` with `usage.completion_tokens_details.
  reasoning_tokens: 52`, and the stream delta carries the field
  token-by-token (`{'reasoning': 'We'}`, `{'reasoning': ' need'}`).
  The qwen3 engine parser emits `reasoning` -- NOT the
  doc-standard `reasoning_content` the first design assumed;
  the mismatch was caught live and both extraction sites read
  both spellings, engine first.
- `GET /v1/models` emits per-entry `max_model_len: 524288`

## Design

### The inheritance cut

`VllmProvider(OpenAIProvider)`. The four completion methods
ride the base bodies through the declared hook seams (spec 115's
family law; the include_reasoning guard and the vllm parse face
ride the hooks -- the vLLM wire runs the OpenAI payload under its
own provider identity). Inherited unchanged:
embed/aembed, transports, headers, the payload-builder bodies (the
dispatch specializes through `_chat_callables`), retry/error mapping, normalized reasoning
resolution (off/on/max -> `chat_template_kwargs`
natives as ordinary schema-4 row fields on the vllm model
rows; resolve_reasoning reads the CLIENT-RESOLVED row only, so
resolution never crosses into openai's).

Overridden -- the identities below plus the six hook seams
(`_chat_callables`, `_reasoning_face`, `_chat_response_post_face`,
`_chunk_final_face`, `_stream_prepare_kwargs`,
`_stream_step_kwargs` -- spec 115's family law); nothing else:

1. `provider_key = "vllm"`; `ProviderCapabilities(reasoning=True,
   reasoning_text=True, supports_model_list=True)` -- the cached list
   call is the live source for the ladder.
2. Constructor env resolution: `VLLM_API_KEY` /
   `VLLM_BASE_URL` (below).
3. `list_models_full` translation: a PARTIAL live row --
   `max_model_len` read when present -> `context_window`; no
   bundled fallback (the client's resolve() ladder composes).
4. The include_reasoning guard + reasoning extraction (below).
5. `exact_tokens` counts via the server's own tokenizer: the
   `POST /tokenize` route (`{prompt, model, add_special_tokens: false}`
   in, `{count, max_model_len, tokens, token_strs?}` out) --
   mounted on every serve deployment in 0.32 and 0.35 alike.
   ``model=`` is REQUIRED (per-model, like Anthropic's
   count_tokens tier) and rides the wire VERBATIM -- vLLM-served
   org-slash ids like ``Qwen/Qwen3-8B`` stay whole.
   ``add_special_tokens=False`` keeps the count
   a raw-text count, comparable to the openai tier's tiktoken
   semantic. The malformed-payload gate refuses a non-int count
   typed; HTTP errors ride the inherited typed mapping.

No public-signature changes anywhere on the call chain (the
spec-102/110 seam-kwargs law holds: `include_reasoning` and
`reasoning=` already ride the chain; the subclass changes the
guard's behavior, not the shape).

### Env resolution (kwarg wins, env defaults)

- `api_key`: kwarg -> `VLLM_API_KEY` -> **default `"EMPTY"`** (the
  sentinel is a plain placeholder string to the cleartext gate --
  no magic escape: an unauthenticated non-loopback http deployment
  names the risk with `allow_insecure_http=True`; a server booted
  `--api-key` answers 401 itself).
  Divergence from openai's fail-closed, on record: vLLM's
  common mode is unauthenticated (the server only checks a key
  when booted `--api-key`), so a missing key is not a
  misconfiguration; an authed deployment that forgets both
  gets the server's own loud 401 at call time. Not a silent
  fallback -- the wire's real modes.
- `base_url`: kwarg -> `VLLM_BASE_URL` -> **fail loud, no
  default**. vLLM has no canonical endpoint, so a baked-in default
  would be the silent-wrong-server class. The constructor error
  names both the kwarg and the env var.
- Both land as constants in `llmkit.constants`
  (`VLLM_API_KEY`, `VLLM_BASE_URL`), mirroring the anthropic pair.

### Data: `data/vllm_models.json` (schema 4)

Same schema-4 shape as every provider file (exact `models`
rows, one ordered longest-prefix family list, the
capabilities-only `defaults` block, `fallthrough_max_tokens`,
`_meta`). Ships the
qbb-3.8-27b row:
context_window 524288, max_output_tokens 65536, capabilities
{completion: true, tool_use: true, thinking: true, vision:
false}, the levels list, off/on/max -> `chat_template_kwargs`
natives, `_note`. Plus one vllm-only row
field:

- **`reasoning_text: true`** -- a row-level extra kept in the raw
  dict (`PROVIDER_EXTRA_MODEL_KEYS` admits it; unlike the promoted
  `max_output_tokens` it is NOT a dataclass field -- the guard reads
  `info.raw["reasoning_text"]`), NOT a `capabilities` block key.
  Reason: `CAPABILITY_FIELDS` is the pinned canonical
  vocabulary (the schema test fails on invented keys), and
  reasoning-text-return is a serve-time behavior that depends
  on the server's boot flag (`--reasoning-parser`), not on the
  model alone. The row field is the flag the guard reads.

Also: the reasoning mapping is a named profile in the vllm bundle's
top-level `reasoning` block (off/on/max -> `chat_template_kwargs`
natives; qbb profile exact), selected by the row's `reasoning_profile`.
`resolve_reasoning("vllm", ...)` reads the resolved row, so it
never reads openai's rows. The vllm row is the model's single
reasoning home; an openai-route consumer pointing at a vLLM server
declares its own rows.

### Context window (the client's one ladder)

No provider-local claims ladder. The translate returns a PARTIAL
live row; the client's resolve() composes:

- **API `max_model_len` = serving truth** for context_window
  when present (it reflects the actual boot: model config,
  `--max-model-len`, rope scaling); the resolved row is stamped
  by the client (`source=SOURCE_LIVE` + `fetched_at` ISO date) so
  consumers distinguish serving truth from bundle truth by the
  structured fields.
- Every field the live row does not carry (caps,
  max_output_tokens, pricing, display name, context_window when
  `max_model_len` is absent) is filled by resolve() from the
  bundled schema-4 rows (exact, then family) and the
  capabilities-only defaults -- first rung declaring a field
  wins.

### Capabilities resolution

No new mechanism. vLLM's `/v1/models` declares no capability
set, so the partial live row carries none and every capability
comes from the client's resolve() ladder over the
schema-4 rows: exact `vllm_models.json` row, then the ordered
family list, then the capabilities-only defaults. The qbb caps
are data, resolved by the client.

### include_reasoning + reasoning extraction

The guard (`_check_include_reasoning` behavior, overridden):

- Row has `reasoning_text: true` -> accept; extraction wired.
- Row absent/False -> the same loud LLMKitNotSupportedError, hint
  teaching the cause: requires a server booted
  `--reasoning-parser` and a data row declaring it
  (fail-closed; the refusal names the row field and the boot
  flag).
- ONE declaration home: `_reasoning_declared` (vllm convert)
  step's `reasoning_declared` kwarg (default False) alike -- no path
  can surface reasoning text for an undeclared model, including
  the response side (an undeclared model's server-sent reasoning
  field is dropped, honest None).
- The route prefix `vllm/` is stripped by the guard, the routing,
  and the declaration read alike -- a prefixed id behaves exactly
  like the bare id.

Extraction (the spec-110 twin-drift rule: both extraction
sites swept together, one pass, the fold home):

- Sync: `choices[0].message` reasoning field (engine spelling
  `reasoning` first, doc-standard `reasoning_content` second)
  -> `ChatResponse.reasoning`
  (`str | None`).
- Stream: the delta's reasoning field (same two spellings,
  one home) yields per-delta on `StreamChunk.reasoning` under
  the STRIP LAW, twin-consistent with the sync path: surfaced
  when the row declares `reasoning_text` unless
  `include_reasoning is False`; `None` NEVER strips (the strip is
  gated on the call kwarg, not on the truthiness of the reasoning
  value). The step takes a REQUIRED `reasoning_declared` kwarg
  (default False) so the row's declaration, not the call kwarg,
  keeps the gate shut (the provider passes it on every shipped
  path; the signature default stays False -- omission
  surface-flops to reasoning-off, the safe floor). Content deltas
  stay byte-identical;
- Absent field -> honest None (a thinking-off turn returns no
  `reasoning_content`; nothing is faked).
- The strip law is inherited unchanged: `include_reasoning=False`
  returns a NEW response with `reasoning=None` even when text came
  back (the caller rebinds; shared references keep their own
  reasoning text); None never strips.

### Registry and public surface (spec 060 + 020)

- One `_REGISTRY_IMPORTS` line; lazy population unchanged.
- Fail-closed constructor (unknown kwargs refused, no
  `**kwargs` swallowing).
- No new public symbols beyond the provider class itself
  (`VllmProvider` registers through the existing registry API;
  nothing new through the package root; spec 020 gains the
  provider-count line only).
- `list_models_full` overrides translate `max_model_len` into
  `context_window` on partial live rows (the Overridden list,
  item 3); `list_providers` works unmodified.

## Rejected alternatives

1. **Conditional include_reasoning in the openai provider**
   (if the base_url looks like vLLM...): rejected -- two
   behaviors behind one if, the exact dual-path shape the
   no-fallbacks law exists to prevent; also breaks: the openai
   wire genuinely never returns reasoning text, so a
   vLLM-pointed openai provider would be half-declared.
2. **Blanket provider-level reasoning-text support** (drop the
   per-model row field): rejected (per-model data declaration) -- the behavior depends on the
   SERVER's boot flag, so declaration is per-model data,
   fail-closed without it.
3. **`reasoning_text` in CAPABILITY_FIELDS**: rejected --
   vocabulary churn across every provider's False-fill for a
   behavior one wire has; the canonical-key schema pin would
   also fail it (invented key).
4. **Generic `openai_compat` provider**: rejected per the
   no-speculation ruling -- a second real
   case does not exist; when one does, the subclass pattern
   repeats per server family, riding the declared hook seams
   (the family-bodies audit pin guards the pattern).

## Out of scope

- vLLM's non-OpenAI surfaces (completions-legacy, pooling,
  scoring endpoints): not consumed by any current consumer;
  nothing speculates them. `POST /tokenize` is consumed -- the
  exact_tokens tier (the Overridden list, item 5).
- A `/v1/models`-based pricing/caps discovery: vLLM exports
  neither; bundled rows stay authoritative.
- Multi-node / tensor-parallel serving semantics: transparent
  to the client wire; the provider does not model them.
- Speculative decoding client-side knobs: server-side
  (`--speculative-model`); invisible to this provider.

## Test impact

New tests (module `tests/test_vllm_provider.py`), no existing
test changes:

- Registry: vllm listed by `list_providers`; lazy import
  resolves; constructor fail-closed on unknown kwarg.
- Env resolution: kwarg > env > `"EMPTY"` for the key; base_url
  kwarg > env > loud refusal (no default), the error naming
  both.
- max_model_len translate: entry with the field -> the partial
  live row carries context_window; entry without it -> the
  live row carries nothing and resolve() fills from the
  bundled rows.
- Reasoning: `resolve_reasoning` over the resolved qbb row,
  off/on/max exact; levels honored.
- The guard: `reasoning_text: true` row accepts
  include_reasoning=True (payload unrefused); absent row
  refuses loud with the teaching hint.
- Extraction twins: sync `reasoning_content` ->
  `ChatResponse.reasoning`; stream delta accumulation into the
  final snapshot; absent field -> None; strip law (False ->
  None even with text).
- Data shape: `vllm_models.json` schema-4 parse; a schema-2
  file fails loudly (canonical caps keys, the existing shape
  pin pattern, per-provider).
- no-internal-names and schema pins extend naturally (they
  walk the data files); qbb's `_note` wording already passes.

Existing suite: designed-change re-targets only, never
weakened -- any provider-count pin re-targets 6 -> 7 in the
same change (the count being the designed delta); surface-doc
amendments (spec 040 provider count, 060 registry, 070 env
table +2 rows, 020 import block) ride the same commit.

## Acceptance criteria

1. Suite green with the new module (gate: pytest, mypy --strict
   diff vs baseline, pyflakes src-only -- llmkit-gate
   receipts in the commit).
2. Live bracket on the real server (lmtune:8001 booted
   `--reasoning-parser qwen3`):
   a. thinking-on completion returns reasoning text in
      `ChatResponse.reasoning` through the vllm route;
   b. thinking-off returns None (honest absence);
   c. `list_models_full` shows context_window 524288 from
      `max_model_len`;
   d. the consumer harness's actual thinking-on turn completes
      without refusal.


## See also

- [040 -- Providers] (the OpenAI wire the subclass inherits)
- [050 -- Canonical Model Metadata] (the one resolve() ladder,
  schema 4)
- [060 -- Provider Registry] (the one-line registration)
- [070 -- Configuration] (env-var rows; spec's table +2)
- [110 -- Normalized Reasoning] (off/on/max resolution over the
  resolved row; the twin-drift rule, "BOTH extraction sites swept
  together")
- [111 -- Anthropic Provider] (the reasoning-text consumer
  precedent: include_reasoning/strip-law semantics in place)
