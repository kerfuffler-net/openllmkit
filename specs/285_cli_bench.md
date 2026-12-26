# Spec 285 — CLI Bench Command

**Status:** implemented.

**Consumed by:** the CLI only. NOT a
library feature: bench uses the public client API exactly as a
consumer would, so its numbers are the numbers a real caller
gets — no synthetic tight loop that flatters the runtime.

---

## What bench is (and is not)

`llmkit bench` — a measurement harness over one or more models
running the same task(s) N times, reporting REAL numbers:
latency, TTFT (streaming), throughput, token accounting, cost,
and cache impact.

The comparison axis is MULTIPLE MODEL
STRINGS:

- model vs model: `llmkit bench anthropic/claude-opus-5 ollama/qwen3.8-27b`
- local vs cloud for one model family: two full
  `provider/model` strings on the same provider

No special modes. Each `provider/model` string is one axis
point. (Two routes of the SAME provider type with different
base URLs are not expressible from `llmkit bench` today: the
CLI builds one config entry per provider TYPE; that comparison
needs a routes-file mechanism that does not exist yet.)

**Is not:** a benchmark *suite* runner, a prompt-sweep framework,
a significance tester, or a plotter. One prompt set, N models,
N runs, honest numbers. Everything beyond is earned by use.

## The command surface

```
llmkit bench <model>... [--runs N] [--stream] [--parallel K]
              [--prompt TEXT] [--prompt-file PATH] [--prompt-dir PATH]
              [--json] [--no-warmup] [--seed S]
              [+ the shared provider flags (base URLs,
              --stream-timeout; no --model — the positional
              model strings own that role)]
```

- `<model>...` — one or more `provider/model` strings (required,
  at least one).
- `--runs N` — per (model, prompt) pair; default 5.
- `--stream` — measure streaming calls (enables TTFT). Default:
  non-streaming.
- `--parallel K` — concurrent in-flight calls per model.
  Default: 1 (sequential) — concurrency measures server
  contention, a different thing; the honest default is
  single-flight. NO WARNING when >1: the
  help text documents the semantics; a warning nags exactly
  the expert who chose it. If contention produces timeouts,
  the failure-count column reports it honestly -- that IS the
  measurement. The worker pool caps at 32 across the whole ring
  (the JSON config echoes `effective_parallel` per model and the
  human table shows the worker count); a wider --parallel queues
  within the bound.
- `--no-warmup` — include the first call in stats as an
  ordinary cell (no cold-start marker; see warmup).
- `--seed S` — passed through to calls that accept it
  (deterministic sampling where supported); omitted from the
  request where the provider rejects it. Transport of the
  knob, no enforcement.

## Prompt sources

- `--prompt TEXT` — one inline prompt.
- `--prompt-file PATH` — THE ENTIRE FILE IS ONE PROMPT. No
  blank-line splitting, no one-per-line: a file is a prompt,
  exactly as written, exactly as a caller would send it.
- `--prompt-dir PATH` — one prompt PER FILE, file by file (the
  directory is a prompt LIST; each file is one prompt under the
  file rule above). Only `.txt`/`.md` files load (case-insensitive) — other files are silently skipped, and a
  directory with NONE raises `LLMKitConfigurationError` naming the
  directory.
- No source flags: a small built-in default prompt (so
  `llmkit bench model` Just Works; the default is
  a small built-in prompt).

The result is ONE LIST of prompts from any source; bench runs
every (model, prompt, run) cell of the cross product.

## Execution order

ROUND-ROBIN INTERLEAVE, the default and only mode: cell k of
model A, then cell k of model B, round-robin across models
within each (prompt, run) step. Transient server conditions
(load spikes, rate-limit windows, network weather) hit every
model evenly, so the DIFFERENCE between models is the model,
not the clock. No non-interleaved mode exists -- it would
exist only to produce worse numbers. All warmup calls complete
before any measured cell fires (cache state equalized at
measurement start). `--parallel` fans out within this
scheduling; it changes what is measured (client-side
contention), never the interleave fairness.

## What is measured (the real-numbers doctrine)

Per (model, prompt, run):

- LATENCY: wall time, end to end.
- TTFT [streaming only]: time to first chunk. TTFT is reported
  ONLY under `--stream` — mixing measurement modes in one
  report muddies what was measured. Non-streaming reports total + throughput only.
- THROUGHPUT: output tokens / WHOLE-CALL wall time
  (`end_to_end_tokens_per_s` — includes prompt processing and
  queueing; a generation-only rate is not shipped
  because the window cannot subtract it honestly. From the provider's
  reported usage — never chars/sec).
- TOKEN ACCOUNTING: the provider's reported usage —
  prompt/completion/reasoning tokens as reported.
- COST: computed via the pricing table (the library's existing
  data; the same numbers `estimate` and the client use). The cost
  face resolves OUTSIDE the measured window: a pricing-resolver
  error is never a call failure -- the call keeps its ANSWERED
  outcome and reports no cost; the aggregation counts it in
  `unpriced_calls` (never a guessed zero).
- CACHE: cached_input_tokens / cache_creation_input_tokens from
  TokenUsage, reported as a CACHE-HIT RATIO
  and an EFFECTIVE COST (with the provider's cache discounts
  applied) vs the NAIVE COST — closing the loop on "what is
  my caching strategy actually saving" in one number.
  Provider honesty: Anthropic reports explicit read/write
  counts; OpenAI reports automatic-cache hit tokens; Gemini
  reports its explicit context-cache count; Ollama reports
  nothing (transparent KV cache) — the column renders "-" for
  a silent provider, never a guessed zero.
- OUTCOME: answered / error type. A model that 400s 2 of 10
  runs REPORTS that; failures are results, not crashes. The
  run records the error class (the typed error hierarchy),
  and stats report the failure count per cell. Exit code: 0 when
  every cell answered, 1 when any cell failed
  (`EXIT_OK` / `EXIT_PROVIDER_ERROR`).

## Aggregation honesty (distributions, not means)

Per (model, prompt) and per model (across prompts):

- MEDIAN + P10/P90 for latency and throughput — one warm run
  lies (cache warmth, cold start, server load); the spread is
  the truth. The mean rides the --json face
  (the human table renders median + p10/p90 only).
- TTFT stats only when every contributing run was streaming.
- Cost and cache are SUMS over runs (they are money and hits,
  not latencies).

## Warmup

One warmup call per (model, prompt) before the measured runs —
the first call pays connection/TLS/model-load and would poison
the distribution. The warmup call is EXCLUDED from stats and
marked as warmup in --json. `--no-warmup` turns it off (the
cold-start measurement is sometimes what you want). NOTE:
warmup runs 2+ of a repeated prompt are exactly when provider
caching shows up — bench demonstrates cache impact by design.

## Output

- HEADER: per-prompt density estimates:
  one line per prompt -- "~2,340 tokens (estimated, universal
  tier)" via the bundled estimator (no new machinery; it
  demos the estimator to the CLI user).
  Context for the numbers: a huge TTFT is often just a huge
  prompt. Lands in both human and JSON output.
- HUMAN (default): a table — one row per (model, prompt)
  cell: median latency, p10/p90, tokens/sec, TTFT (stream
  only), the effective cost (cost_usd), the cache-hit ratio,
    failures. A per-model summary rollup follows (the rollup
  carries `implied_density_scale` = actual/estimate, the
  calibration knob the density estimator takes (the
  naive-vs-effective cost comparison appears in --json's
  `cost_usd` / `naive_cost_usd` pair, not in the table).
  Readable in a terminal.
- `--json`: the full record — every run's raw numbers
  (latency, ttft?, usage, cost breakdown, cache fields,
  outcome), the aggregates, warmup flags, and the bench
  environment (llmkit version, timestamp, run config). This is
  what kills the every-time hack-together script: the JSON is
  consumable by anything.
- ESTIMATE/ACTUAL PER RUN: each
  run's record carries the density estimate of its prompt
  AND the provider's actual input tokens, side by side --
  so the bench report IS the estimator's calibration row:
  sum(actual) / sum(estimate) = the density_scale (the
  estimator's calibration knob). No manual matching, no re-estimating;
  bench measures the model, the JSON tunes the estimator,
  the estimator sharpens the next bench's header.

## Non-goals

- Prompt sweeps / benchmark suite files.
- Statistical significance testing between models.
- Plotting (the JSON is the input to whatever plots you want).
- Server-side concurrency benchmarking (the `--parallel` flag
  measures client-side contention effects only).
- Any library-surface addition: bench is implemented on
  public API only.

## Error handling

Fail loud with readable messages, consistent with the shared CLI
error handling (empty model list, missing prompt-dir/file).