# Spec 110: Normalized Reasoning (The Thinking Capability)

**Status:** LANDED.
Landed: `resolve_reasoning` + `ResolvedReasoning`
(`llmkit.reasoning`), per-model reasoning mappings (named profiles in each bundle's top-level `reasoning` block; a row's `reasoning_profile` selects one),
`ReasoningInfo` on `ChatResponse`
and (final chunk) `StreamChunk`, and the string surface --
off / on / max plus the explicit native layer -- with degradation
never silent.

## Purpose

One concept — REASONING: the model deliberates before answering —
expressed ONE way at the client surface, translated per provider at
the adapter seam. Every provider speaks its own dialect today:

- **ollama**: `think: bool` — a TOP-LEVEL request field (like
  keep_alive; inside `options` it is silently IGNORED -- the gap
  this spec closes); thinking returns in a separate
  `message.thinking` field (live-verified on a self-hosted Ollama
  endpoint: think=true -> the thinking field carries the
  deliberation, content stays clean). The options-borne twin rides
  the same law as tool_choice: with no first-class `reasoning`,
  an `options["think"]` rides the top-level field in its place;
  with first-class reasoning set, the twin is consumed
  (first-class wins) -- it never leaks into `options` and never
  nests inside them.
- **anthropic**: `thinking` — a structured object
  (`{"type": "enabled", "budget_tokens": N}`), top-level, already
  wired in convert.py.
- **gemini**: `thinkingConfig` inside generationConfig
  (`thinkingBudget` etc.), already wired.
- **openai**: model-prefix-gated reasoning models; the knob is
  `reasoning_effort`; reasoning returns in a separate field the
  provider already routes.
- **onnx / mock / stub**: NO reasoning -- deterministic or fake;
  the honest answer is refusal.

## The client surface (normalized, provider-agnostic)

```
complete(..., reasoning="off" | "on" | "max"        # portable layer
                         | {"effort": "<native level>"}   # explicit layer
                         | {"budget_tokens": <int>})      # explicit layer
             (unset = None = send nothing, provider default)
complete(..., include_reasoning=True | False)   # response side
```

TWO ORTHOGONAL AXES:

1. **`reasoning`** -- the REQUEST: do the thinking, at a level.
   Strings only; the bool form is gone, no shim. The dict forms are the
   explicit layer (effort for dialects that scale by trying, budget
   for dialects that scale by tokens): provider-native values, each
   refused if the model's row does not list it.
2. **`include_reasoning`** -- the RESPONSE: surface the thinking
   text. DEFAULTS: **True non-streaming, False streaming** (the
   flood-of-think-deltas problem is real; the consumer opts in
   per-call, orthogonal to asking for thinking at all -- a consumer
   wants deliberation without the transcript; a diagnostics tool
   wants both).

## Normalized levels

Evidence: live probes, 3 samples per level, token counts in the
reasoning plan's evidence artifacts.
Every accepted level was a measurable knob on the probed models,
so the levels below are real, not placebos.

- **unset (Python `None`)**: send nothing; the provider's default
  (the tri-state law). Never the string "none" -- that collides with
  OpenAI's native level "none" (off on gpt-6-sol).
- **"off"**: no reasoning where the model can truly turn it off;
  otherwise the LOWEST level it offers, flagged DEGRADED. Never a
  typed error.
- **"on"**: the model's medium, taken from the model's row. When
  the row lists no medium, "on" takes the next-lowest level (e.g.
  `low`). When the row has no true off (so "off" already borrows
  the lowest level), "on" takes the next-highest level above that
  floor instead -- the ladder never maps "on" onto the same value
  "off" rides. On a no-medium model the default-effort setting is
  materially more expensive than `low` (the shipped shapes:
  gemini-3.1-flash-image off=minimal, on=high where high is the
  only rung above the floor; qwen4 on=effort low -- its
  default-effort draw spent 14-37k reasoning tokens per call
  against low's 3.8-7.7k).
- **"max"**: the highest level the model's row lists. Cost guard
  required where the highest setting is a token budget.

DEFAULTS DIFFER and are not normalized: unset behaves like medium
on gpt-5, gpt-6-sol and Claude 5.x, and like off on haiku-4-5.

### The per-model row (data, not code)

Each model's row maps off / on / max to the native setting, lists the
native levels (the explicit layer's allow-list), and marks which
mappings are exact. The mappings are named profiles in the bundle's top-level `reasoning`
block; a row's `reasoning_profile` field selects one (`reasoning_rows.json`
is gone). There is no guess rung: an id with no profile is refused with
LLMKitNotSupportedError, except ollama, whose block declares a
`default_profile`. `resolve_reasoning` reads the CLIENT-RESOLVED `ModelInfo` row:
its reasoning fields were composed by the ONE ladder (spec 050:
live -> bundled-exact -> consumer-exact -> bundled-family ->
consumer-family -> `defaults`, first rung declaring the field wins;
an exhaustive live capability set replaces everything below it) --
no second ladder. The response reports
which rung answered.
A provider rejection of a guessed level surfaces as a typed
error naming the knob and the missing row; it is never swallowed.

Mappings from the probes (off / on / max):

- gpt-5: minimal (0 reasoning tokens) / medium / high.
- gpt-6-sol: none / medium / xhigh.
- claude-opus-5: thinking disabled / adaptive + effort medium / effort max.
- Claude models that cannot disable thinking (fable-5 class): lowest
  effort, DEGRADED / adaptive + medium / max.
- claude-haiku-4-5 and 4.x (no effort parameter): omit thinking /
  enabled + budget 4096 / larger budget cap from the row.
- gemini-3.5-flash: thinkingLevel minimal / medium / high.
- qwen4 (vLLM, Qwen/Qwen4-35B-A3B-FP8): enable_thinking off /
  effort low (the no-medium shape) / effort xhigh. On such models
  the default-effort setting is materially more expensive than
  `low` (the default-effort draw spent 14-37k reasoning tokens
  per call against low's 3.8-7.7k).
- gemini-3.8-flash: thinkingLevel low (DEGRADED: not zero --
  thought tokens still emit; budget 0 and 128 also think;
  minimal is refused)
  / medium / high.
- ollama: think bool, unchanged semantics.
- onnx / mock / stub: any non-None level raises LLMKitNotSupportedError.

### Response fields

Every response reports the requested level, the native setting
actually sent, an exact/degraded flag, the resolution rung, and the
reasoning token count where the provider reports one (OpenAI
completion_tokens_details.reasoning_tokens; Gemini
usageMetadata.thoughtsTokenCount, absent = zero; Anthropic
usage.output_tokens_details.thinking_tokens). A degraded "off" also
logs a warning.

## The response surface

`ChatResponse.reasoning: str | None` -- the thinking text where
the provider returns it, honest None where it doesn't (never a
faked empty). Streaming: think deltas ride a `reasoning` field on StreamChunk
whenever `include_reasoning` is not False (None preserves -- the
caller did not opt out; explicit False strips; True includes);
content deltas stay byte-identical to today. With the gate off,
think deltas are skipped exactly as today (the parser's existing
skip IS the off path).

## The adapter contract (translation at the seam)

- Each provider maps the normalized form to its dialect in its
  payload builder. ollama: `think` extracted to TOP-LEVEL
  (beside keep_alive -- never inside options). anthropic:
  thinking object. gemini: thinkingConfig. openai: effort +
- **Fail loud, never silent**: asking for reasoning on a
  provider/model that does not support it raises
  LLMKitNotSupportedError naming the provider. A silently-ignored
  `think` inside options was the bug class this spec kills; the
  ollama options TWIN is the one deliberate exception -- a raw
  dialect escape hatch for the single top-level field the server
  would otherwise silently ignore (no capability check; the caller
  owns the model knowledge), while the first-class `reasoning`
  surface always resolves or refuses.
- BOTH extraction sites swept together (the twin-drift rule):
  the non-streaming response parser AND the streaming final
  snapshot/extractor carry `reasoning` in the same change.
- The effort/budget translation is adapter CODE (genuinely
  algorithmic); capability flags are DATA (the model metadata
  files declare which models reason).

## Build order

OLLAMA FIRST: top-level `think` extraction + `reasoning` on
ChatResponse + the stream skip (already present) + the
include_reasoning toggle + a live pin against the real route.
The other providers follow when the ollama shape proves out --
same surface, per-dialect translation, no client-visible change.

## Rejected alternatives
- Per-provider options passthrough resolving capability
  (`options={"think": True}` resolving against model rows):
  retracted by the ollama twin's shipped law -- the twin is a RAW
  dialect escape hatch (the caller owns the model knowledge; no
  capability check rides it), NOT a capability resolver.
- Constructor-level reasoning config: not per-call; a consumer's
  chat/run defaults differ turn by turn.
  tokens and floods streaming; the consumer decides, per call.

## Acceptance

- ollama: `reasoning="on"` -> wire shows top-level `think: true`
  (pinned); `reasoning="off"` -> `think: false`; ChatResponse.reasoning
  carries the thinking text; include_reasoning=False -> reasoning is
  None, content clean; streaming off -> zero think deltas,
  byte-identical content.
- Refusal: any non-None reasoning ("off"/"on"/"max" or a dict) on
  onnx/mock/stub -> LLMKitNotSupportedError, provider named. A bool
  `reasoning` anywhere -> typed error.
- Per-model rows (v2): "off"/"on"/"max" resolve to the native setting
  in the model's row; an "off" that cannot be exact is flagged
  DEGRADED on the response and logs a warning; the response reports
  the requested level, native setting sent, exact flag, resolution
  rung, and the provider's reasoning token count where reported.
  Each pinned per provider (anthropic, openai, gemini, ollama).
- Gate: suite green; the pins above present; live validation
  numbers in the spec's grounding section when they land.

## Structured output: the metadata + override design

THE PROBE (live, all 7 chat models on a self-hosted Ollama endpoint, strict
JSON schema via ollama's top-level `format` field): glm-5.3:cloud
ACCEPTED, minimax-m3:cloud ACCEPTED, kimi-k2.7-code:cloud
ACCEPTED (clean schema-conformant JSON); glm-5.2:cloud,
kimi-k3:cloud, gemma4:31b-cloud RAN but fence-wrapped (ignored
the constraint, did not reject); qwen3.5:397b-cloud HTTP 410
(pulled). CONCLUSION: the cloud-route blanket refusal
(_check_cloud_structured_output) is too broad -- capability is
PER-MODEL, and the metadata will always lag the server.

A later re-probe with the structured_output=True override forcing
the call through saw glm-5.3:cloud, minimax-m3:cloud, AND
kimi-k2.7-code:cloud return plain prose under the identical probe
(the silent-ignore failure mode returned on all three routes;
proxy behavior had changed between the probes). The qwen3.8/qwen3.5
rows still pass. The data flags stay honestly off on all three;
the override's contract (the consumer's own tested assertion) is
unchanged. Re-probe before ever stamping the flag on a cloud
variant.

THE DESIGN (one metadata authority + one per-call override axis):
- MODEL METADATA: the `structured_output` field of the
  CLIENT-RESOLVED `ModelInfo` row -- the LIBRARY's promise
  (tested, versioned, defaults safe). The guard reads it:
  declared yes -> format
  rides; declared no or ABSENT -> refusal with the override
  taught in the error.
- THE CONSUMER OVERRIDE: `structured_output=True` on the call --
  the CONSUMER's assertion ("I tested this model myself"), riding
  regardless of metadata; their parse owns the result.
  `structured_output=False` = hard off (A/B drives). Default
  None = metadata decides. Per-call, like spec 110's axes (same
  conditional-pass rule: the field rides only when metadata says
  yes or the consumer forced it).
- CONTRACT BOUNDARY: metadata flag = the library's promise;
  override = the consumer's risk, per-call, visible in the
  record. Never a global always-send config.

BUILD ORDER: llmkit (flag data + guard + axis + pins), then the
downstream consumer (its answer schema rides format on declared
models; the fence-wrappers keep the parse ladder as fallback).

## Stream-side uniformity

- **Streams carry `reasoning_info`.** A stream opened with a reasoning
  level stamps `StreamChunk.reasoning_info` (same `ReasoningInfo` as the
  non-streaming response) on its FINAL, non-truncated chunk. `tokens` comes
  from the final usage's `reasoning_tokens` (always the thinking subset of
  `output_tokens`); None when the provider reports none. Unset
  level -> never stamped.
- **Thinking text beyond Ollama.** Whenever a level is set, the request
  asks for the text: Anthropic sends `thinking.display = "summarized"` (adaptive
  thinking returns empty blocks without it);
  Gemini sends `thinkingConfig.includeThoughts = true`. `ChatResponse.reasoning`
  carries it; `include_reasoning=False` strips it. Streams surface it on
  `StreamChunk.reasoning` only when `include_reasoning=True` (streaming default
  False). Gemini `thought: true` parts never enter the answer text. Redacted
  thinking is not surfaced. OpenAI chat completions hides reasoning: honest None.

