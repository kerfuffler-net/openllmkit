"""Slash-command dispatcher for the llmkit chat REPL.

Package layout (per-domain handler submodules):

- ``llmkit.cli_slash`` (this module) -- the facade + dispatcher: the
  ``HANDLERS`` table, ``ALIASES``, and ``handle_slash_command`` (the
  only name ``cli.py`` imports). Re-exports ``HELP_TEXT`` /
  ``_HELP_ROWS`` (tests) and ``check_model_capability`` (the test
  monkeypatch target for ``_cmd_model``) for compatibility with the
  old single-module layout.
- ``llmkit.cli_slash._session`` -- session handlers: /quit, /clear,
  /clear-history, /help, /history, /system, /system-file, /image,
  /images, /copy (+ the ``_cmd_unknown`` catch-all).
- ``llmkit.cli_slash._models`` -- model/provider handlers: /model,
  /models, /providers, /caps, /ping.
- ``llmkit.cli_slash._config`` -- option handlers: /usage, /show,
  /cost, /cost-reset, /timing, /temperature, /max-tokens, /stream.
- ``llmkit.cli_slash._help`` -- ``_HELP_ROWS`` + ``HELP_TEXT``.

The per-command handler functions are dispatched through a
single table. Each handler takes a :class:`ReplState` and the argument
string, and returns a :class:`SlashResult`.
The REPL loop calls ``handle_slash_command(line, state)`` and
branches on ``result.should_quit`` (exit if True); the
``handle_slash_command`` dispatcher prints ``result.messages``
itself, so the REPL loop must not print them again.
"""

from __future__ import annotations

import sys
from typing import Callable

from llmkit.cli_helpers.capability import (
    # Re-exported (test monkeypatch target for _cmd_model, which
    # resolves the name on this module at call time).
    check_model_capability as check_model_capability,  # noqa: F401
)
from llmkit.cli_state import ReplState, SlashResult

from llmkit.cli_slash._config import (
    _cmd_cost,
    _cmd_cost_reset,
    _cmd_max_tokens,
    _cmd_stream,
    _cmd_temperature,
    _cmd_timing,
    _cmd_usage,
)
from llmkit.cli_slash._help import (
    # Re-exported for tests that import from the facade.
    HELP_TEXT as HELP_TEXT,  # noqa: F401
    _HELP_ROWS as _HELP_ROWS,  # noqa: F401
)
from llmkit.cli_slash._models import (
    _cmd_caps,
    _cmd_model,
    _cmd_models,
    _cmd_ping,
    _cmd_providers,
)
from llmkit.cli_slash._session import (
    _cmd_clear,
    _cmd_clear_history,
    _cmd_copy,
    _cmd_help,
    _cmd_history,
    _cmd_image,
    _cmd_images,
    _cmd_quit,
    _cmd_system,
    _cmd_system_file,
    _cmd_unknown,
)



# -- the dispatch table ---------------------------------------

# Each entry is (handler_function, [aliases]). The dispatcher
# does an exact-match lookup on the command name; aliases are
# pre-registered in the table so the dispatcher doesn't have
# to know about them. Adding a new command is one line.

HandlerFn = Callable[[ReplState, str], SlashResult]


HANDLERS: dict[str, tuple[HandlerFn, list[str] | None]] = {
    "/quit": (_cmd_quit, ["/exit", "/q"]),
    "/clear": (_cmd_clear, None),
    "/clear-history": (_cmd_clear_history, None),
    "/help": (_cmd_help, None),
    "/history": (_cmd_history, None),
    "/model": (_cmd_model, None),
    "/models": (_cmd_models, None),
    "/providers": (_cmd_providers, None),
    "/caps": (_cmd_caps, None),
    "/system": (_cmd_system, None),
    "/system-file": (_cmd_system_file, None),
    "/image": (_cmd_image, None),
    "/images": (_cmd_images, None),
    "/usage": (_cmd_usage, None),
    "/ping": (_cmd_ping, None),
    "/cost": (_cmd_cost, None),
    "/cost-reset": (_cmd_cost_reset, None),
    "/timing": (_cmd_timing, None),
    "/temperature": (_cmd_temperature, None),
    "/max-tokens": (_cmd_max_tokens, None),
    # /show is a true alias of /usage (same handler, one toggle
    # body -- the same alias shape as /exit and /q under /quit).
    "/show": (_cmd_usage, None),
    "/stream": (_cmd_stream, None),
    "/copy": (_cmd_copy, None),
}


# Build the alias lookup. Aliases share the same handler as
# their canonical name; this avoids an ``if cmd in
# ("/quit", "/exit", "/q")`` chain in the dispatcher.
ALIASES: dict[str, HandlerFn] = {
    alias: handler
    for handler, aliases in (HANDLERS[k] for k in HANDLERS)
    for alias in (aliases or [])
}



def handle_slash_command(
    line: str,
    state: ReplState,
) -> SlashResult:
    """Public entry point: parse ``line`` and dispatch to a handler.
    Returns a :class:`SlashResult`. The REPL loop reads
    ``result.should_quit`` (exit if True) and continues its
    next iteration; it does not branch on ``handled`` (the
    dispatcher routes every command, so there is no
    skip-to-model path) and does not print them again --
    ``result.messages`` are printed by the dispatcher.

    The dispatcher is intentionally tiny -- all logic lives
    in the per-command handlers above. The only thing the
    dispatcher does is:

    1. Split ``line`` into ``cmd`` and ``rest``.
    2. Look up the handler in ``HANDLERS`` (or ``ALIASES``).
    3. Call the handler with ``(state, rest)``.
    4. Print ``result.messages`` to stderr (one print per
       message, so multi-line output reads naturally).
    5. Return ``result``.

    Unknown commands get the standard error message; the
    REPL never falls through and sends a slash-line to the
    model.
    """
    parts = line.split(maxsplit=1)
    # Defensive guard: an empty or whitespace-only ``line`` would
    # make ``parts`` an empty list and crash on ``parts[0]``. The
    # REPL strips and skips empty lines before calling here, so the
    # guard is for callers that invoke the dispatcher directly
    # (tests, future scripts). When the guard fires, we return the
    # same shape the REPL would produce for a no-op: handled=True,
    # no quit, no messages.
    if not parts:
        return SlashResult.ok()
    cmd = parts[0]
    rest = parts[1] if len(parts) > 1 else ""

    if cmd in HANDLERS:
        handler, _aliases = HANDLERS[cmd]
    elif cmd in ALIASES:
        handler = ALIASES[cmd]
    else:
        result = _cmd_unknown(cmd)
        for msg in result.messages:
            print(msg, file=sys.stderr)
        return result

    # The dispatcher is the REPL boundary: a bug in ONE handler
    # surfaces as an error message (the loop below prints
    # result.messages), not a dead session. KeyboardInterrupt/
    # GeneratorExit propagate -- they are re-raised before the
    # catch (the REPL EOF/SIGINT contract).
    try:
        result = handler(state, rest)
    except (KeyboardInterrupt, GeneratorExit):
        raise
    except Exception as e:
        result = SlashResult.ok(
            [f"Error: {type(e).__name__}: {e}"]
        )
    # Print any accumulated messages to stderr. Handlers
    # build a list of strings; the dispatcher writes them
    # one per line so multi-line output reads naturally.
    for msg in result.messages:
        print(msg, file=sys.stderr)
    return result


__all__ = [
    "ALIASES",
    "HANDLERS",
    "HELP_TEXT",
    "_HELP_ROWS",
    "check_model_capability",
    "handle_slash_command",
]
