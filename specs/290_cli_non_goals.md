# 290 -- What the CLI Does NOT Do

- **No conversation save/load.** The REPL is in-memory only. Use
  shell history or copy/paste to preserve a session.
- **No multi-modal output.** The CLI prints text responses. Images
  returned by the model are not handled.
- **No HTTP server mode.** Not a CLI concern: if a future
  release wants HTTP exposure, it is a library-level server
  (not a CLI subcommand); today, wrap `LLMClient` in FastAPI
  yourself.
- **No env-var manager.** The CLI is a consumer of env vars,
  not a manager: the names it reads are documented in
  [200 -- CLI Overview](200_cli_overview.md) and
  [environment.md](../environment.md); setting them is the
  shell's job.
- **No bench statistics/suite/plotting.** `llmkit bench` (spec
  285) is a measurement harness only -- one or
  more models over a prompt set, timings/usage in a table or
  JSON. It is deliberately NOT a statistical-significance
  tester between models, NOT a benchmark-suite/prompt-sweep
  file runner, and NOT a plotter (its `--json` is the input to
  whatever charts you want; the full list lives in
  spec 285's Non-goals).

Tool calling and streaming are library-supported features. The
CLI exposes streaming (`--stream`); tool calling is reachable
through the library API (no CLI surface). The CLI does not
extend the library's capabilities; it is a thin wrapper around
them.
