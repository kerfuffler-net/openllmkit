# 265 -- `llmkit estimate`

This spec documents only the CLI shape.

## Purpose

Estimate the token count of a prompt for ANY model -- fully
offline by default, no provider client, no network, milliseconds.
The one command where "which model?" changes the answer by up to
2x, so the model is a first-class input and the output always
carries the calibration tier.

## Usage

```
llmkit estimate [PROMPT] [--file F] [--model M]
                [--provider P] [--exact] [--json]
```

Text source: the PROMPT argument, `--file`, or stdin. When both
PROMPT and `--file` are given, `--file` wins (the CLI checks
`--file` first); stdin is the last resort; empty input is a
usage error naming all three sources.

Tiers and flags:

- Default tier: the universal density estimator. Known
  models (a captured density row in `token_families.json`) get
  the `model` tier and tight bounds; unknown models are estimated
  with the universal row and HONESTLY flagged.
- `--model`: the estimation TARGET -- `provider/model` or a bare
  model id (estimate-context help; NOT a client default;
  `LLMKIT_MODEL` feeds the default model axis -- the
  same flag-or-env shape every other consumer uses -- so a
  chat-scoped `LLMKIT_MODEL` selects that model's density tier
  here too). The
  env-var-backed provider config (base URLs) is included for the
  `--exact` tier only; the default estimate path is fully offline
  and ignores it. `--exact` without a configured provider is a
  usage error with a clear hint (set LLMKIT_PROVIDER), never a
  confusing mock-provider failure.
- `--exact`: the opt-in provider tier -- local tiktoken (OpenAI),
  the Anthropic count_tokens API round-trip, a loaded Ollama
  model, or the vLLM server's own /tokenize route
  (add_special_tokens=False raw count). Requires a configured provider client
  (`LLMKIT_PROVIDER`) and a `--model` target -- exact counting is
  tokenizer-specific; the model is refused loud before any provider
  round-trip when absent. It raises
  LLMKitNotSupportedError where no real
  mechanism exists. There is no silent approximate path on this
  flag.
- `--json`: `{tokens, low, high, confidence}` (or
  `{tokens, exact: true}` with `--exact`).

## Output

Human mode always shows the range and (for unknown models) the
calibration note, so an estimate is never mistaken for a count:

```
$ llmkit estimate "The quick brown fox..."
10 tokens (est. range 9-14)  [universal calibration: unknown model]
```

## Non-goals

- No conversation templating: the estimate is for the given text
  as-is (provider chat templates add a roughly constant overhead
  that belongs to the provider, not the estimator).
- Never a bare count without the confidence tier.
