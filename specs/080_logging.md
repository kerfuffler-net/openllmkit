# 080 -- Logging and Diagnostics

## Purpose

A single, structured logging surface for the `llmkit` package: the
**only** sanctioned channel for diagnostic output -- errors,
warnings, timing, usage metadata, and debug-level observability.
Diagnostic output never rides bare `print()`.

## Design

### Module: `src/llmkit/diagnostics.py`

A single module that owns the logging surface. Named `diagnostics.py`
to avoid shadowing the stdlib `logging` module on import paths and
to signal that it covers diagnostics broadly, not just logging
configuration.

### Package logger

```python
import logging as _stdlib_logging

logger = _stdlib_logging.getLogger("llmkit")
```

The logger lives at `llmkit.diagnostics` (its canonical home; it
is NOT re-exported from the package root -- `from llmkit import
logger` does not work). Library consumers can attach handlers to
this logger instance directly. See "Library consumers" below.

All diagnostic output in the package goes through `logger` or its
children. The hierarchy in practice: the root is `"llmkit"`; each
provider gets a child logger named by its `provider_key`
(`"llmkit.ollama"`, `"llmkit.anthropic"`, `"llmkit.openai"`, ... --
the base ABC builds them once at construction via
`logger.getChild(self.provider_key)`); the client uses
`"llmkit.llmclient"`. No code constructs
`"llmkit.providers.ollama"`-style names. A `NullHandler` is attached
at module import (the stdlib convention, so a handler-less logger
never warns); real handlers are attached by the CLI entry point or
by library consumers.

### Helper functions

Thin wrappers that the rest of the codebase calls instead of
`print()`. Each maps to a log level and formats the message
consistently:

```python
def log_error(msg: str) -> None:
    """Log an error message (level=ERROR)."""

def log_warning(msg: str) -> None:
    """Log a warning message (level=WARNING)."""

def log_info(msg: str) -> None:
    """Log an informational message (level=INFO)."""

def log_debug(msg: str) -> None:
    """Log a debug message (level=DEBUG)."""
```

`print_error(e: BaseException)` stays as a `print()` call -- it is
user-facing CLI output, not a diagnostic event:

```python
def print_error(e: BaseException) -> None:
    print(f"Error: {e}", file=sys.stderr)
```

`print_error` lives in `cli_helpers/cli_call.py`.

The `log_error` helper exists in `diagnostics.py` for library-layer
errors that should go through the logger (e.g. a provider module
that catches and logs an error before re-raising). CLI error
handling uses `print_error` directly.

### What goes through the logger

| Category | Level | Examples |
|----------|-------|----------|
| Warnings | WARNING | OpenAI json_object-mode schema-body warning (providers/openai/convert.py), discarded-provider close failures and async-leak warnings (llmkit.client.base), registry stub population |
| Info | INFO | `llmkit.client.base`'s two shared-instance swap/skip `self._log.info` sites; the `log_info` helper stays uncalled |
| Debug | DEBUG | retry-loop internals (retry.py), unmatched-429 billing diagnostics (message truncated to 200 chars), client-engine learning-feed skips and output-cap source stamps |

Note: CLI error messages (LLMKitError one-liners, file-read failures,
capability rejection, image cap exceeded, argument errors) are
**user-facing CLI output**, not diagnostics. They stay as
`print(..., file=sys.stderr)`. See "What does NOT go through the
logger" below for the rationale.

### What does NOT go through the logger

- **CLI error messages.** `print_error(e)`, `cli_call`'s
  `ValueError`/`TypeError`/`RuntimeError` messages, argument
  validation errors ("PROMPT is required", "too many images"),
  file-read errors ("cannot read system file", "cannot read format
  schema"), capability rejection ("does not support embeddings").
  These are user-facing output that the CLI presents directly to
  the user, not diagnostic events. They stay as
  `print(..., file=sys.stderr)` so that (a) `capsys`-based tests
  can assert on them without a logging handler, and (b) the CLI
  error surface is independent of the logging configuration.
- **Response text.** Goes to stdout (`complete`) or stderr (`chat`
  REPL). The logger is for diagnostics, not CLI output. Response
  text is the product, not a log entry.
- **Streaming chunk text.** Same reason -- that is live CLI output.
- **REPL prompt text.** Banner, model label, "Bye." These are CLI
  UX, not diagnostics. They stay as `print(..., file=sys.stderr)`.
- **Slash-command output.** `/help`, `/models`, `/cost` produce
  user-facing output. Stays as `print()`.
- **REPL streaming output.** `consume_stream`'s chunk text, the
  `[interrupted]` marker, and the non-streaming turn's response
  text are live REPL output, not diagnostics. They stay as
  `print(..., file=sys.stderr)`.
- **Timing / usage in REPL and one-shot mode.** The `timing:`,
  `usage:`, `finish:`, and `[elapsed: ...]` lines are user-facing
  metadata shown alongside the response. They stay as
  `print(..., file=sys.stderr)`.

### CLI handler setup

The `main()` entry point in `cli.py` configures the handler:

```python
# llmkit/diagnostics.py (the CLI entry point calls this)
def configure_logging(level: str) -> None:
    """Attach the stderr handler and set the level.

    Idempotent in a strong sense: on a repeated call it removes
    ONLY its own previously-attached handlers (identified via a
    dedicated _LLMKitStderrHandler subclass, not a marker
    attribute); handlers a consumer attached independently are
    never removed. An unrecognized level refuses with the typed
    configured-log level face (see the API row below); the
    valid set is {DEBUG, INFO, WARNING, ERROR, CRITICAL}.
    """
```

The `--log-level` flag controls what the user sees:

- `error` (default): only ERROR level. Clean output for normal
  use. The CLI is quiet unless something goes wrong.
- `warning`: ERROR + WARNING. Surfaces provider fallbacks and
  capability limits.
- `info`: ERROR + WARNING + INFO. Visible model resolution and
  provider lifecycle events.
- `debug`: All levels. HTTP details, cache hits/misses, streaming
  metadata. For bug reports and deep troubleshooting.

The `--log-level` flag accepts EXACTLY these four values
(`argparse` `choices=["debug", "info", "warning", "error"]`,
default `error`; an unrecognized flag value is rejected by argparse
itself). The API-level `configure_logging(level)` accepts one more:
the valid set is `{DEBUG, INFO, WARNING, ERROR, CRITICAL}`
(case-insensitive; CRITICAL is reachable only through the API,
not the flag), and an unrecognized level refuses with the typed
configured-log level error naming the valid faces (never the
stdlib ValueError).

The default is `error`: a CLI that stays quiet on normal use.

### Library consumers

When `llmkit` is used as a library (not via the CLI), the logger
has no handlers by default. This follows the Python logging
convention: a logger without handlers does not emit output.
Library consumers who want diagnostics attach their own handler:

```python
import logging
from llmkit.diagnostics import logger  # canonical home

logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
```

Library warnings go through `log_warning(...)` (e.g. the OpenAI
json_object-mode "does not enforce the schema body" warning in
`providers/openai/convert.py`). Library consumers who do not
configure a handler will not see them -- which is the correct
behavior for a library.

### Provider-layer logging

Provider modules get child loggers:

```python
# The base ABC (provider.py) sets the per-provider child logger
# once, at construction -- provider modules never call
# getChild themselves:
from llmkit.diagnostics import logger
self._log = logger.getChild(self.provider_key)   # e.g. "ollama"

# The client (client.py) builds its own logger name directly:
self._log = logging.getLogger("llmkit.llmclient")
```

Provider modules are silent at debug level: no HTTP-metadata or
capability-cache debug logging. The debug sites that exist live
in the retry machinery, the billing classifier, and the client
engine (see the table above). No debug logging in hot loops.

### Client-layer logging

`llmkit.client.base` logs at WARNING for the failure/lifecycle cases
(discarded-provider close failures, swap/`close` async-leak
warnings); the package root rides the aclose teardown errors. The client
layer's INFO face is `llmkit.client.base`'s two shared-instance
swap/skip logs (`self._log.info`, the invalidate/swap-provider
skip arms); the debug-level detail (retry decisions,
output-cap stamps, learning-feed skips) lives in
`client_engine.py` and `retry.py` on the shared
`llmkit.llmclient` logger.

## The stdout/stderr contract

The CLI's stream contract is documented with the CLI itself
([200 -- CLI Overview](200_cli_overview.md)); this table is the
logger's share of it:

| Output | Stream | Mechanism |
|--------|--------|-----------|
| Response text (`complete`) | stdout | `print(resp.text)` |
| JSON output (`complete --json`, `embed --json`) | stdout | `print(json.dumps(...))` |
| Streaming text (`complete --stream`) | stdout | `print(chunk.text, end="", flush=True)` |
| REPL response text (`chat`) | stderr | `print(..., file=sys.stderr)` |
| REPL banner / model label / "Bye." | stderr | `print(..., file=sys.stderr)` |
| Slash-command output (`/help`, `/models`, `/cost`) | stderr | `print(..., file=sys.stderr)` -- the dispatcher prints every `SlashResult.messages` entry |
| CLI errors | stderr | `print(..., file=sys.stderr)` |
| Provider warnings | stderr | via logger (WARNING level) |
| Timing / usage | stderr | `print(..., file=sys.stderr)` |
| Debug diagnostics | stderr | via logger (DEBUG level) |

The key invariant: **response text never goes through the logger.**
The logger is for diagnostics only. This keeps the stdout/stderr
pipeline contract intact: `llmkit complete "..." | jq` still works.

## Non-goals

- **No structured logging (JSON, logfmt).** The format is
  `%(levelname)s %(name)s: %(message)s`. If a consumer needs
  structured logging, they attach their own handler with their
  own formatter.
- **No log file rotation or file handlers.** The CLI handler is
  a `StreamHandler` to stderr. File logging is the consumer's
  concern.
- **No per-provider log level overrides.** One level for the
  whole package. Per-provider granularity can be added later if
  a consumer needs it (the child-logger hierarchy supports it
  via `setLevel` on the child).
- **No logging of request/response bodies.** Bodies may contain
  user prompts (PII) or API keys (in headers). Only method, URL,
  status code, and elapsed time are logged at DEBUG level.
- **Retry logging** rides
  [091 -- Retry Policy](091_retry_policy.md): routine retries at
  DEBUG, retry-storm alerts at INFO, budget exhaustion at
  WARNING, and a success-after-retry INFO summary.
