# 108 -- Density: Universal Token Estimation

The estimator is implemented in `llmkit.density`
(and re-exported at the package top level); this spec describes the
shipped system. The estimator is named **density**.

## Problem

There is no universal "token count of this text." Actual counts for the
same sample vary **16% median / up to 149%** across six tokenizer
families we measured (cl100k, o200k, Claude, Qwen, GLM, Kimi, Gemma).
Yet pre-flight decisions -- context-window guards, budget caps, cost
previews, truncation strategy -- need a number for a *specific* model
without an API round-trip, and two major providers (Anthropic
especially) publish no local tokenizer at all.

The existing public surface, `count_tokens`, is exact only for the
OpenAI family and quietly wrong for everything else. It is REMOVED by
this spec (see "Surface changes").

## Thesis (validated)

A tokenizer is a compressor: token count tracks text redundancy, not
language. So estimation factorizes into two layers:

1. **Complexity signals** (one metric, all languages, no regex tables):
   char-frequency entropy, zlib compression ratio, n-gram repetition,
   composition ratios (alpha/ws/digit/nonascii/CJK), words-per-char,
   plus nonlinear terms.
2. **Per-model density rows** (scale calibration): tokens-per-char
   density is class-dependent and tokenizer-dependent; each model gets
   a fitted row. Cross-model spread is the honest floor/ceiling for
   uncalibrated (unknown-model) estimates.

Validated across 8 models / 4 vendors (29-sample stratified set each,
uncalibrated transfer from the cl100k-fit row): Kimi 10.5%, GPT-5
10.5%, GPT-4o-mini 10.8%, GLM 12.7%, Qwen 14.6%, Claude Haiku 16.7%,
Gemma 17.0%, Opus-5 34.7% median -- the last proving per-MODEL rows are
required even within a vendor (Opus-5 ratio 1.49 vs Haiku 4.5's 1.14).
With per-model rows fit from the captured validation data, every model
lands in the 5-15% band.

## Architecture

### Layer 0 -- Mechanical pass (deterministic, not learned)

Replicates tokenizer mechanics for inputs statistics cannot fit:

- **Run compression:** long single-char runs collapse to dedicated
  mega-tokens (cl100k: 128 spaces -> 1 token; punct runs ~3 chars ->
  1 token; newline runs ~8 -> 1).
- **Byte-fallback:** chars outside common vocabularies (emoji, rare
  blocks) cost ~2-3.5 tokens each (UTF-8 bytes, few merges). Per-row
  parameter: families WITH emoji vocab (Gemma) cost ~1x.
- **Digit chunking:** long digit runs split to <=3-digit chunks.
- **Single-unit repeats:** a long single-CHARacter run (a "wall":
  whitespace/punct/newline at >= 8 repeats) collapses to mega-tokens
  -- that is the shipped mechanical rule. The BROADER "entire text is
  N repeats of a multi-char unit" shape from the original sketch was
  NEVER BUILT: multi-char repeats ride the
  density regression like ordinary text (alternating units estimate
  at their measured density -- the zlib/w2 repeat features see them).
  Building the unit-repeat rule would be a new mechanical rule
  needing fitted ground truth; noted as not-implemented rather than
  spec'd.

Mechanical tokens are computed on a pre-pass, stripped from the
remainder, and added back. Bounds do NOT apply to the mechanical
portion (it is arithmetic, not statistics).

### Layer 1 -- Density model (continuous, no cliffs)

Ridge regression (11 features + intercept) predicting tokens-per-char
DENSITY of the post-mechanical remainder. Soft-blend design per
The no-cliff constraint: class signals
(CJK ratio, alpha ratio, ws ratio, ...) are FEATURES, never a hard
router. Estimate = density * remainder_len + mechanical.

Features: entropy, zlib, w2 (word-bigram repeat), alpha, ws, dg,
nonascii, cjk, words_per_char, entropy^2, cjk^2.

### Layer 2 -- Per-model scale rows

Each row: the Layer-1 coefficients are shared (one universal fit);
a row is just a **density_scale** number (the flat `models` map in
`data/token_families.json`). The mechanical parameters
(byte-fallback cost, rare-symbol cost, run chunks, digit chunk) are
shared at the file level, not per-row. Rationale: Opus-5 vs
Haiku proved per-model scale is required; per-bucket ratio tables are
fitting input, NOT shipped surface.

### Uncertainty bounds (class-conditional, empirical)

From the 8-model validation matrix. Bounds apply to the density-model
portion only:

- Western prose/code/JSON: **0.9x floor / 1.3x ceiling**
- CJK-heavy: **0.5x / 1.3x**
- Emoji/exotic-Unicode: **0.4x / 1.3x**

Ceiling matters most (context overflow is the failure mode). Known
model -> tight bounds around its row; unknown -> wide class bounds.

## Public surface (v1.0)

Three tiers:

1. `estimate_tokens(text, model=..., density_scale=None) -> TokenEstimate`
   Universal, offline, milliseconds (about 2 ms for a 1.3K-character prompt). `TokenEstimate` dataclass:
   `tokens, low, high, confidence` where confidence is
   `"model" | "universal"` (honesty flag:
   unknown models are estimated and say so) -- a per-model row, a
   caller-supplied `density_scale`, or a learned scale reports
   `"model"`; everything else reports `"universal"` (no other tier
   is emitted). Lives in
   `llmkit.density`; `TokenEstimate` / `estimate_tokens` /
   `estimate_request` are re-exported at the package top level (the
   learning-surface functions below are public in `llmkit.density`
   but NOT re-exported at the root).

   `density_scale`: CALLER-SUPPLIED
   per-model scale override. When present, replaces the bundled
   row's scale (or the universal 1.0) and lifts confidence to
   the `"model"` tier. Precedence: the argument > the bundled
   JSON row > 1.0. Purpose: a consumer realizes an
   automatically adjusting token estimation -- feeding its own
   observed actual/estimated ratios back into the scale --
   WITHOUT implementing the estimator internally (the
   calibration flywheel's first-class hook; the audit record's
   estimate/actual pairs are the natural feed). Validation at
   the door, no coercion: positive finite number required; typed
   ``LLMKitRequestError`` for bad values (non-numbers and
   zero/negative/non-finite alike; bool rejected explicitly).

   `bundled_scale(model)` is the public read
   companion: the bundled row's scale for a model, a pure read that
   never consults the learner (unknown models return the universal
   1.0). In the intended learner path the bundled row acts as the
   fading prior, so a consumer needs this only when driving the
   estimate manually via `density_scale`.

   Short inputs and clamps: a post-mechanical remainder under 40
   chars (below the density regression's reliable range) rides the
   `_short_rule` calibration instead of the regression; the
   regression output is clamped by the data's `density_clip`
   bounds; empty text short-circuits AFTER the confidence resolution
   and returns `(0, 0, 0, resolved-tier)` -- the tier names the
   provenance of the estimate, not its size, so empty text with a
   caller-resolved per-model scale rides `"model"`, not
   `"universal"`; the final token count floors at 1. When confidence
   is `"universal"`, the bounds are widened
   pick (the honest wide-tier bounds).

2. `provider.exact_tokens(text) -> int`
   Opt-in, only where a REAL mechanism exists: OpenAI (tiktoken, free,
   local), Anthropic (count_tokens API round-trip), Ollama (loaded
   model), vLLM (the server's own ``POST /tokenize`` route,
   ``add_special_tokens=False`` raw count). `LLMKitNotSupportedError` elsewhere (same doctrine as embed/
   transcribe on the ABC). Never a silent approximate path. On
   Anthropic, `model=` is REQUIRED (the count_tokens endpoint is
   per-model): calling without it raises `LLMKitConfigurationError`.

3. **Reported usage from real responses stays authoritative** for
   billing (unchanged doctrine). Every exact_tokens call for
   non-local tokenizers logs an (estimate, actual) pair as a
   calibration data point -- the estimator learns from traffic without
   depending on it.

### Removals

- `count_tokens` (public top-level): REMOVED pre-1.0. Exact for one
  family, quietly wrong for the rest; the name promised a count.
  Known consumer: a downstream reviewer tool (fix its call site to
  `estimate_tokens` or `provider.exact_tokens`). Anything else found
  in the sweep gets fixed the same way.

## Data files

All calibration data lives in ONE shared file,
`data/token_families.json` -- there is NO `token_estimator` block in
any provider data JSON, and no family indirection at the model
level. The file's shape:

```json
{
  "version": 1,
  "features": ["entropy", "zlib", "w2", "alpha", "ws", "dg",
               "nonascii", "cjk", "words_per_char", "ent2", "cjk2"],
  "universal": {"family": "bpe-modern-v1", "mu": [...], "sd": [...],
                 "coef": [...], "intercept": ..., "density_clip": [0.01, 3.0],
                 "validation": {"median_pct": ..., "p90_pct": ...}},
  "models": {
    "claude-haiku-4-5": 1.193,
    "claude-opus-5": 1.527,
    "gpt-5": 1.006,
    "gpt-4o-mini": 1.095,
    "qwen3.8-27b": 1.133,
    "glm-5.3": 1.112,
    "kimi-k2.7": 1.09,
    "gemma4-31b": 1.176
  },
  "bounds": {"western": [0.9, 1.3], "cjk": [0.5, 1.3],
              "emoji": [0.4, 1.3]},
  "mechanical": {"space_run_chunk": 128, "newline_run_chunk": 8,
                 "punct_run_chunk": 3, "byte_fallback_cost": 3.5,
                 "rare_symbol_cost": 2.0, "digit_chunk": 3}
}
```

- `models` is a per-model map: a value is a plain `density_scale`
  number or a {"scale": N} dict (the dict form rides `scale` with
  a 1.0 default at the row read). A model either has a row there
  (confidence "model") or resolves to the `universal`
  row (confidence "universal"). Models may be absent entirely ->
  universal row, confidence "universal".
- `universal` holds the shared Layer-1 fit (coefficients, intercept,
  clip) and its measured validation error; `bounds` holds the
  class-conditional floor/ceiling pairs; `mechanical` holds the
  Layer-0 parameters.

Rows fitted from: a 493-sample corpus (~70% real, ~30% seeded
synthetic) + the captured 8-model validation sets; the Anthropic
ground truth was verified exact against the count_tokens endpoint
(0.00% divergence from reported usage).

## Gates
- Production module mypy --strict clean; no `type: ignore` additions.
- Tests: unit (mechanical rules, bounds, JSON loading, fallback
  ladder) + golden estimates pinned per captured model (the
  validation samples) + drift guard on the corpus regeneration seed.
- Error documentation: each row ships its measured median/p90; the
  docstring states bounds honestly (estimate, never count).

## Learning estimator

- THE LEARNING ESTIMATOR (the flywheel).
  `estimate_tokens` is NOT A PURE FUNCTION when learning is on (OFF by default: opt-in via `set_learning(True)`, process-wide): the
  scale it applies for a model can change as real usage arrives. RAM only, process-wide, one lock,
  nothing written to disk (persistence is the consumer's business). Module `llmkit.learning`;
  public surface in `llmkit.density` (NOT re-exported at the package root):
  `record_actual(model, raw_estimate, actual_tokens)`,
  `seed_scale(model, scale, weight=10)`, `learned_scale(model)`, `reset_learning()`,
  `set_learning(bool)` (the off switch: ignores the learner, records nothing, keeps state),
  `reload_families()` (re-reads + re-validates the calibration file atomically).
  - Pairs are (RAW estimate, actual input tokens), where the raw estimate is `estimate_tokens(text)`
    with no model (scale 1.0). Dividing by the raw estimate makes the
    window ratio the scale itself, with no feedback loop.
  - Window: the most recent 50 pairs, ratio of sums, clamped [0.5, 2.0]. Pairs with a non-finite,
    non-positive, bool or tiny (<20 raw tokens, framing-dominated) value are skipped.
  - Prior: the bundled row (or a consumer seed, which replaces it) counts as PRIOR_WEIGHT=10
    pseudo-pairs that fade as real pairs arrive (no cliff). No prior at all: nothing is applied
    until 25 pairs, then the window ratio.
  - Keyed by the matched density row, so dated and variant ids share one scale (the `_row_scale`
    law); a model with no row learns under its own normalised id.
  - Precedence in `estimate_tokens`: explicit `density_scale` > learned > bundled row > 1.0;
    a learned scale lifts confidence to "model".
  - Client hook: after a successful `complete()`/`acomplete()`, and at the clean
    end of `complete_stream()`/`acomplete_stream()` when the last chunk carries usage, the engine records
    (raw estimate of the WHOLE request via `estimate_request`, usage input_tokens). Message text, tool-use
    input with its provider_data, tool-result text, message roles, tool call ids, tool definitions
    with their provider_options, and the response schema all count; `input_tokens` is the
    TOTAL input on every provider (cache buckets are folded at the provider seam), so cache usage does not
    skip a pair. A request containing an ImageBlock ANYWHERE is skipped whole (the
    estimator cannot see images, so the whole request's pair is dropped, not just the image), as are missing
    usage, learning off, or an empty request. A cancelled, truncated or errored stream feeds nothing. A
    learner failure never breaks the call.
  - `estimate_request(messages, *, tools, format_schema, model, density_scale)` in `llmkit.density` is the
    front door: the engine uses it for its feed, and consumers use the same function for their own
    `record_actual` pairs. A learned scale biases toward the consumer's request mix; that is intended.
  - `record_actual` records nothing while learning is off, so enabling later starts empty.
  - Tests must call `reset_learning()` (tests/test_learning*.py do, via an autouse fixture).