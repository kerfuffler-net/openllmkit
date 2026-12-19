# CLI tutorial

The `llmkit` command is the library's reference consumer — it uses
only the public API, exactly like your own code would. It is a
diagnostic and scripting tool, not a chat product.

**What it's for:**

- **Smoke-testing a provider/model** — "does this key work, does
  this model exist, what can it do" in one command, no script needed.
- **Ad-hoc completions in pipelines** — prompt on argv (or images
  by path), text on stdout, status on stderr: composable with
  `grep`/`jq`/shell scripts.
- **Model catalog inspection** — which models an account can see,
  and each one's capabilities, context window, and pricing.
- **Interactive REPL iteration** — multi-turn conversation with
  streaming, slash commands, usage/timing readouts; faster than a
  notebook for quick prompt iteration against a live provider.

## Commands at a glance

```
llmkit version                 # version string
llmkit providers               # registered providers (impl vs stub)
llmkit models [PROVIDER]       # model catalog + capabilities/pricing
llmkit complete PROMPT [IMG..]  # one-shot completion (print or JSON)
llmkit embed TEXT...           # embeddings (JSON vectors or --text table)
llmkit embed-images IMG...     # local ONNX image embeddings
llmkit estimate PROMPT         # offline token estimate (any model)
llmkit transcribe AUDIO...     # local ONNX whisper transcription
llmkit speak TEXT              # local ONNX speech synthesis -> WAV
llmkit bench MODEL [MODEL..]   # performance: latency, TTFT, cost, cache
llmkit chat                    # interactive REPL
```

Global flags (before the subcommand): `--log-level {debug,info,
warning,error}` for library diagnostics, `--debug` for full
tracebacks, `-V/--version`.

## Use case: provider smoke test

```
$ export ANTHROPIC_API_KEY=sk-...
$ llmkit complete "Say OK" --model anthropic/claude-sonnet-4-5-20250929
OK
```

If the key is wrong you get a one-line `LLMKitAuthError` and exit code 1.
`--debug` shows the full traceback. API keys are read from env vars
only — there are deliberately no `--api-key` flags (they leak into
shell history).

## Use case: model catalog + capabilities

```
$ llmkit models anthropic
```

Lists the live `/v1/models` catalog with context windows and
capability tags. Per-model capability detail is available from the
`chat` REPL's `/caps` (below). Use `llmkit providers` to see what's
registered and what's a stub.

## Use case: structured output in a script

```
$ llmkit complete "List 3 colors as JSON: {colors:[...]}" \
    --model openai/gpt-5.6-sol \
    --format-schema schema.json --json | jq -r '.text'
```

`--json` prints the full `ChatResponse` (text, usage, finish
reason) as JSON on stdout — one object, machine-readable; status
lines (usage/timing) go to stderr so pipes stay clean.

## Use case: vision check

```
$ llmkit complete "What's broken in this screenshot?" screenshot.png \
    --model ollama/llava
```

Up to 4 image paths after the prompt; the CLI loads, validates, and
size-caps them (20 MB each).

## Use case: reproducibility + retry tuning

```
$ llmkit complete "Roll a d20" --seed 42 --retries 6
```

`--seed` passes through to providers that honor it (Ollama,
best-effort OpenAI). `--retries N` overrides the client's default
retry count for flaky providers; transient failures (5xx, 429)
back off exponentially, auth errors do not retry.

## Use case: streaming with a stall guard

```
$ llmkit complete "Long story" --stream --stream-timeout 120 --show-usage
```

`--stream` prints deltas as they arrive. `--stream-timeout S`
bounds the gap between stream events — default 900s (a
safety net above legitimate tool-use pauses); a stalled stream
raises `LLMKitStreamTimeoutError` with the partial text. `--show-usage` /
`--show-timing` print post-call metadata to stderr.

## Use case: OpenAI-compatible servers (vLLM)

```
$ export VLLM_BASE_URL=http://vllm-host:8001
$ llmkit complete "What is the capital of France?" \
    --model vllm/meta-llama/Llama-3.1-8B-Instruct
Paris.
```

`vllm` speaks the OpenAI-compatible wire format against any vLLM
server. `VLLM_BASE_URL` is required (there is no canonical endpoint;
the `--vllm-base-url` flag on the provider-supporting subcommands —
complete, chat, embed, embed-images, models, estimate — overrides
the env); `VLLM_API_KEY` defaults to `"EMPTY"` per vLLM convention —
set it when the server demands real auth.

## The chat REPL

```
$ llmkit chat --model ollama/llava --system "You are terse." --show-usage
```

Type messages, get responses. The useful parts:

- **Streaming**: start with `--stream`, toggle with `/stream on|off`.
- **Session schema**: `--format-schema schema.json` applies a
  JSON Schema to every model reply for the session.
- **Per-turn retries**: `--retries N`.
- **Slash commands**: `/model` (switch mid-session, keeps history),
  `/models`, `/providers`, `/caps` (capabilities of the current
  model), `/ping` (provider health check), `/usage` + `/cost`
  (token/cost totals), `/temperature`, `/max-tokens`, `/image PATH`
  (queue an image for the next turn), `/system`, `/history`,
  `/clear-history`, `/copy`, `/help`, `/quit`.

Images queued at startup via `--image PATH` (repeatable, max 4);
each turn consumes the queue.

## Shell completions

Bash (once per shell):

```
eval "$(register-python-argcomplete llmkit)"
```

zsh needs the shim first: `autoload -U bashcompinit && bashcompinit`,
then the same `eval`. Requires the `cli` extra (`argcomplete`).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | provider error (HTTP failure, auth, quota, unsupported) |
| 2 | usage error (bad flags, missing file, embed-only model) |
| 3 | internal error (unexpected non-LLMKit exception) |
| 130 | interrupted (Ctrl-C) |

Stable for scripting: `llmkit complete ... && echo done` and
`case $? in ...)` patterns are supported surface.
