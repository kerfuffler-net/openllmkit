# 200 -- CLI Overview

`llmkit` ships with a reference CLI as an optional install extra.
The CLI is the canonical way to drive the library for ad-hoc
debugging, A/B testing, and one-off scripted use. Library code
(`llmkit.LLMClient`, providers) is not affected; the CLI is a thin
wrapper around the public API. The CLI is for humans talking to
models, not for systems talking to models: production code calls
`llmkit.LLMClient` directly.

This spec documents what the CLI is and what each subcommand
does.

## Install

```bash
pip install "openllmkit[cli]"
```

This pulls in `prompt_toolkit` for the REPL (history, multi-line
edit, clean signal handling). The base install has no CLI deps;
`llmkit` imports cleanly without the extra.

## Entry point

`pyproject.toml` registers a `llmkit` console script:

```toml
[project.scripts]
llmkit = "llmkit.cli:main"
```

After install, `llmkit --help` works system-wide.

The module form runs the CLI from the current interpreter without
the console-script step: `python -m llmkit --help` (the test
suite drives the CLI this way).

## Subcommands

The CLI is a single binary with a subcommand per capability. One
subcommand per public method on `LLMClient`, plus a couple of
introspection commands.

| Command           | Purpose                                          |
|-------------------|--------------------------------------------------|
| `llmkit chat`     | Interactive multi-turn REPL                      |
| `llmkit complete` | One-shot completion, prints response, exits      |
| `llmkit embed`    | One-shot embedding, prints vectors, exits        |
| `llmkit embed-images` | One-shot image embedding (local ONNX) |
| `llmkit models`   | List models available on a provider              |
| `llmkit providers`| List registered providers (impl + stubs)         |
| `llmkit estimate` | Estimate token count for any model, offline |
| `llmkit transcribe`| Transcribe audio files (local ONNX whisper) |
| `llmkit speak`    | Synthesize speech to a WAV file (local ONNX) |
| `llmkit bench`    | Benchmark one or more models (spec 285)          |
| `llmkit version`  | Print llmkit version and exit                    |

`llmkit` (no subcommand) prints help. The global `-V, --version`
flag prints the version and exits before any subcommand
dispatch (same output as `llmkit version`); see
[210 -- Global Flags](210_cli_global_flags.md).

The subcommand specs:

- [220 -- `llmkit chat`](220_cli_chat.md) (REPL with slash-commands)
- [230 -- `llmkit complete`](230_cli_complete.md) (one-shot)
- [240 -- `llmkit embed`](240_cli_embed.md) (embed and embed-images)
- [250 -- `llmkit models`](250_cli_models.md)
- [260 -- `llmkit providers`](260_cli_providers.md)
- [265 -- `llmkit estimate`](265_cli_estimate.md)
- [270 -- `llmkit version`](270_cli_version.md)
- [275 -- `llmkit transcribe`](275_cli_transcribe.md)
- [276 -- `llmkit speak`](276_cli_speak.md)
- [285 -- `llmkit bench`](285_cli_bench.md) (measurement harness)

Cross-cutting CLI concerns:

- [210 -- Global Flags](210_cli_global_flags.md)
- [290 -- What the CLI Does NOT Do](290_cli_non_goals.md)

## Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `LLMKIT_MODEL` | `chat`, `complete`, `estimate` | Default model when `--model` is not passed (both `estimate` tiers read it). |
| `LLMKIT_EMBED_MODEL` | `embed`, `embed-images` | Default model when `--model` is not passed on the embed commands (embed-images resolves through the embed capability, spec 240). |
| `LLMKIT_TRANSCRIBE_MODEL` | `transcribe` | Default model when `--transcribe-model` is not passed. There is no implicit default transcription model. |
| `LLMKIT_SPEAK_MODEL` | `speak` | Default model when `--tts-model` is not passed. There is no implicit default synthesis model. |
| `LLMKIT_PROVIDER` | client-bearing commands, `models`, `estimate` (exact tier) | Default **provider** when `--provider` is not passed. Never applies to model strings: a prefixless name raises `LLMKitRequestError` (fail-closed, spec 070). |

### `LLMKIT_PROVIDER` routing

The CLI's `LLMClient` is constructed with
`default_provider=LLMKIT_PROVIDER or "mock"`. This means:

- A **bare model name** (no provider prefix, e.g. `llmkit chat
  --model helmsman`) is **rejected, not routed**. The client's
  `default_provider` never applies to prefixless model strings --
  the split raises `LLMKitRequestError` (per-call caller-input taxonomy) and the
  CLI exits with a usage error (rc=2). A bare name with
  `LLMKIT_PROVIDER=ollama` does NOT route to `ollama/helmsman`. The
  fail-closed contract (spec 070: "Never rescues prefixless model
  strings") governs.
- A **prefixed model name** (e.g. `ollama/helmsman`) always routes
  to the prefix's provider; `LLMKIT_PROVIDER` is unused (the model
  string's prefix is the routing authority).
- `llmkit models` resolves `LLMKIT_PROVIDER` when `--provider` is not
  passed (mock otherwise) -- the one command where `default_provider`
  selects a provider without a model string.

The primary model-bearing subcommands (`chat`, `complete`, `embed`) fail
closed when neither is set: `Error: --model is required (or set
LLMKIT_MODEL)` on stderr, exit rc=2 (embed's own message names
`LLMKIT_EMBED_MODEL` -- spec 240). The mock note remains only on
faces that build a client without a model string (e.g. `llmkit models`);
chat/complete/embed never reach it -- they fail closed at model
resolution.

## Errors and exit codes

Every command catches `LLMKitError` and prints a friendly
one-liner (exit 1), with the error's `hint` shown prominently
when present
(it is part of the typed error contract; it points the user at a
provider that does support the requested capability). Stack
traces ride only `--debug`. Non-`LLMKitError` exceptions classify
by type: `ValueError`/`OSError` (file not found, bad
JSON schema) and `LLMKitConfigurationError`/`LLMKitRequestError`
(the caller's mistake) exit 2 (usage error); `TypeError` (a shape
bug inside the library, not a usage face), `KeyError` and every
other exception exit 3 (internal error).
Ctrl-C is not an error for the one-shot commands: they print
`[interrupted]` and exit 130 (the standard SIGINT code). In the
chat REPL, Ctrl-C at the prompt ends the session ("Bye.", exit 0)
and a Ctrl-C mid-turn prints `[interrupted]` with the session
continuing. Per-command
exit details ride the subcommand specs (220/230/240/275).
