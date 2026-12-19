# 210 -- CLI Global Flags

Apply to all subcommands; come before the subcommand name:

```
llmkit [--log-level LEVEL] [--debug] <command> [args]

  --log-level LEVEL    One of: debug, info, warning, error.
                       Default: error. Affects llmkit's internal logging.
                       At error level, the CLI is quiet unless something
                       goes wrong. Use warning to see provider fallbacks,
                       info for model resolution events, debug for HTTP
                       details.
  --debug              Print full Python tracebacks on error.
                       Off by default -- errors print a one-liner
                       with a hint instead.
  -V, --version        Print llmkit version and exit.
  -h, --help           Show help and exit.
```

`--vllm-base-url URL` is a provider flag, not a global one: it lives in
PROVIDER_FLAGS and is added per subcommand (chat, complete,
embed/embed-images, models, estimate, and bench -- the
subcommand specs carry its rows, while estimate and bench
omit the flag row; transcribe and speak
take no provider flags). Pass it AFTER the
subcommand name: `llmkit complete --vllm-base-url URL ...`. Semantics
unchanged: the vLLM server base URL (OpenAI-compatible wire); also reads $VLLM_BASE_URL; no default (vLLM has no canonical
endpoint, e.g. http://host:8001).

## Shell completions

Bash/zsh tab completion for every subcommand and flag, via
`argcomplete` (optional dependency in the `cli` extra; the CLI
runs identically without it -- the hook is a guarded no-op).

One-time registration per shell:

```
# bash
eval "$(register-python-argcomplete llmkit)"

# zsh (needs bashcompinit shim first)
autoload -U bashcompinit && bashcompinit
eval "$(register-python-argcomplete llmkit)"

# persistent (bash): activate-global-python-argcomplete
```

Mechanism: `main()` calls `argcomplete.autocomplete(parser)`
before `parse_args`. It only acts when the shell exports
`_ARGCOMPLETE` + `COMP_LINE`/`COMP_POINT` (an active completion
request); otherwise it returns immediately. Candidates are
written to fd 8 per the argcomplete protocol.

No `--provider` or `--model` flag at the global level. Those are
per-subcommand because `embed` and `complete` have different
defaults and the `--model` value means different things in
different contexts.

Principle: the shared provider-flag block
(`add_provider_flags`) belongs on a subcommand exactly when that
subcommand can use it. `models`, `estimate`, and `bench` call
`add_provider_flags(include_model=False)` -- the no-model group:
env-var-backed provider config (base URLs etc.) stays, `--model`
drops (meaningless there: `models` discovers model ids, `estimate`
takes an estimate-context target of its own, `bench` takes
positional model lists); `transcribe` carries none of the shared
block (local ONNX route -- no chat client exists); `estimate`
keeps the config for the `--exact` tier. Env-var-backed
configuration is never removed -- only flags that are
semantically meaningless for the command.

The block also attaches `--stream-timeout S` to every
client-bearing subcommand that receives it (chat, complete,
embed, embed-images, models, estimate, bench): the per-event
stream read gap timeout (default 900 seconds, stream
mode only, `LLMKitStreamTimeoutError` on a stalled stream). It is
listed per-subcommand in 220/240/250/285; this spec carries the
cross-cutting statement.

## Environment variables

- `LLMKIT_PROVIDER` -- default provider for `llmkit models` (no
  `--provider`). Never applies to bare model names (no provider
  prefix) -- those raise `LLMKitRequestError` (fail-closed, spec 070). See
  [200 -- CLI Overview](200_cli_overview.md#environment-variables)
  for the full routing rules.
- `LLMKIT_MODEL` -- default model for `chat` / `complete` when
  `--model` is not passed.
- `LLMKIT_EMBED_MODEL` -- default model for `embed` when
  `--model` is not passed (the flag the embed subcommand registers;
  the `llmkit embed` usage block carries it).
