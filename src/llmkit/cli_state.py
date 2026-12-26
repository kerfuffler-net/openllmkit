"""REPL state types for the llmkit chat command.

Lives in its own module so the dataclasses are importable
for tests without pulling in argparse and the rest of the
CLI. A dataclass -- not a stringly-typed ``state: dict`` --
so key typos are static type errors instead of silent
runtime bugs, and so handlers mutate the state in place
with no per-iteration rebind blocks.

``ReplState`` is the single
source of truth for the REPL session; handlers mutate it
in place and the loop reads ``state.history`` /
``state.model`` etc. directly.

Also home to ``SlashResult`` (the result type every slash
handler returns), its ``ok``/``quit`` factory constructors
(the sanctioned handler spelling), and ``no_client_result``
(the shared no-client guard result).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from llmkit import ImageBlock, Message

if TYPE_CHECKING:
    from llmkit import LLMClient, ResponseSchema


@dataclass
class ReplState:
    """Mutable state held across the chat REPL loop.

    One instance per REPL session. Slash commands mutate the
    fields in place; the main loop reads them directly each
    iteration (no rebind dance). Type checkers catch
    key typos at static-analysis time.

    Fields:

    - ``history``: conversation transcript. The system
      message, if any, is the first entry. Mutated in
      place by ``/system``, ``/system-file``, ``/clear-history``,
      and the main loop (appending user + assistant turns).
    - ``image_queue``: images queued for the NEXT user turn
      only. Cleared by the main loop after a turn consumes
      them. Mutated by ``/image`` (append) and ``/clear-history``
      (clear). ``/images`` only reads.
    - ``model``: the active ``provider/model`` string. Mutated
      by ``/model``. Read by the main loop and by ``/models``,
      ``/caps``, ``/system``, ``/system-file``, etc. for
      provider inference.
    - ``show_usage``: whether to print the token-usage
      summary after each assistant turn. Toggled by ``/usage``
      and ``/show``.
    - ``show_timing``: whether to print the wall-clock timing
      for each turn. Toggled by ``/timing``.
    - ``temperature``: optional float override. ``None`` means
      "let the model pick its own default". Set by
      ``/temperature`` (or cleared with ``/temperature off``).
    - ``max_tokens``: optional int override. ``None`` means
      "no override". Set by ``/max-tokens``.
    - ``stream``: whether to use streaming for the next
      (and subsequent) turns. Toggled by ``/stream``.
    - ``format_schema``: optional strict ``ResponseSchema``
      (``chat --format-schema PATH``) applied to every
      model reply for the whole session. Built by
      ``load_format_schema`` (the file is a plain JSON Schema,
      wrapped strict). ``None`` = no schema.
    - ``client``: the ``LLMClient`` used for all calls. The
      REPL shares this client across all turns; ``/model``
      invalidates the cached provider on the client so the
      next call rebuilds for the new model. Typed
      ``LLMClient | None``: the REPL is always
      constructed with a real client, but the annotation
      acknowledges the ``None`` state the slash-command guards
      handle (and that tests construct) instead of being
      aspirational.

    The dataclass is mutable on purpose -- the REPL loop
    mutates ``history`` (append) and ``image_queue``
    (consume) directly every turn. Returning a new
    ``ReplState`` from every mutation would force the loop
    to re-bind ``state`` every iteration.
    """

    history: list[Message]
    image_queue: list[ImageBlock]
    model: str
    show_usage: bool
    show_timing: bool
    temperature: float | None
    max_tokens: int | None
    stream: bool
    client: "LLMClient | None" = None
    format_schema: ResponseSchema | None = None
    # No argparse namespace is stored on the state (that
    # would couple ReplState to argparse and let handlers
    # reach into a second object). The one flag slash
    # commands actually read -- ``debug`` -- is a first-class
    # field. Handlers that need a flag get it explicitly.
    debug: bool = False
    # The prompt_toolkit InMemoryHistory for THIS REPL session
    # (session-scoped, not process-scoped): a process-level history
    # global would persist across REPL sessions in one process, so a
    # second _cmd_chat would inherit the first session's prompt_toolkit
    # history (ghost up-arrow entries; visible to embedders/test
    # harnesses). On the state, each session gets its own history.
    # Any-typed because prompt_toolkit is an optional dependency
    # (imported inside _readline, not at module level).
    # ``None`` = not yet created.
    pt_history: Any = None


@dataclass
class SlashResult:
    """The outcome of one slash-command invocation.

    Returned by every per-command handler in
    ``cli_slash.handle_slash_command`` (and the per-command
    helper functions it dispatches to). The REPL loop reads
    this and acts on it.

    Fields:

    - ``handled``: true on every sanctioned factory result
      (``ok`` / ``quit`` / the ``require_client`` guards) --
      a slash line never reaches the model as a user
      prompt, structurally: the REPL loop dispatches every
      ``/``-line and continues, and unrecognized commands
      route to the ``Unknown command`` handler. The loop
      reads ``should_quit``, not this field; the field is
      free for direct construction (tests, embedders) and
      stays the result's data face for handlers and tests.
      ``/quit`` / ``/exit`` / ``/q``. The loop returns
      ``EXIT_OK`` when this is True.
    - ``messages``: a list of strings to print to stderr
      before the next iteration. Handlers should batch all
      their output into this list; the dispatcher writes
      them with a single ``print(..., file=sys.stderr)``
      per entry. The list may be empty for commands that
      are silent on success (e.g. ``/clear``, ``/usage``
      in the toggle-on case prints one line -- that one
      line is in the list).
    """

    handled: bool
    should_quit: bool
    messages: list[str] = field(default_factory=list)

    # Factory constructors for the two result shapes handlers
    # return (duplicates-convergence pass: 61 hand-written
    # ``SlashResult(handled=True, should_quit=False, ...)``
    # constructions across the cli_slash family collapsed onto
    # ``ok``; the one ``should_quit=True`` site, /quit, uses
    # ``quit``). ``__init__`` is unchanged -- direct construction
    # (tests, embedders) keeps working; the factories are the
    # sanctioned spelling for handlers.

    @classmethod
    def ok(cls, messages: list[str] | None = None) -> "SlashResult":
        """Handled, keep running: the standard non-quit result.

        ``messages`` defaults to no output (silent success).
        """
        if messages is None:
            return cls(handled=True, should_quit=False)
        return cls(handled=True, should_quit=False, messages=messages)

    @classmethod
    def quit(cls) -> "SlashResult":
        """Handled, and the REPL should exit (the /quit family)."""
        return cls(handled=True, should_quit=True)


def no_client_result(action: str) -> SlashResult:
    """The no-client guard's error result.

    ``require_client`` returns it when ``state.client`` is ``None``;
    the wording is the shared face the slash handlers surface.
    ``action`` is the verb phrase the message completes:
    ``no_client_result("show cost")`` -> "Error: no client; cannot
    show cost".
    """
    return SlashResult.ok([f"Error: no client; cannot {action}"])


def require_client(state: "ReplState", action: str) -> "LLMClient | SlashResult":
    """The one no-client guard body: the narrowed client, or the guard
    result to return.

    The face and wording live once here; a handler forgetting the
    call can only reach the dispatcher's friendly catch-all, never
    silence. Usage:

        resolved = require_client(state, "show usage")
        if isinstance(resolved, SlashResult):
            return resolved
        client = resolved
    """
    if state.client is None:
        return no_client_result(action)
    return state.client


__all__ = ["ReplState", "SlashResult", "no_client_result", "require_client"]
