"""Slash-command help text.

``_HELP_ROWS`` + ``_build_help_text`` + ``HELP_TEXT``.
Self-contained (no package-internal imports) so any handler
module can import ``HELP_TEXT`` without a circular dependency.
"""

from __future__ import annotations

# Help-row alignment widths: the usage column and the command-name column.
_USAGE_COL_WIDTH = 18
_NAME_COL_WIDTH = 20

# HELP_TEXT is built from the curated _HELP_ROWS table below (a
# dedicated test pins HANDLERS coverage; a missing table entry does
# not fail here). The usage/description strings live in one table;
# the /quit line is a hand-written literal -- keep its alignment in
# sync with the column widths by hand. /quit is written out of the loop because its
# visible line shows the alias set ("/quit, /exit, /q") rather than a
# single name.
_HELP_ROWS: dict[str, tuple[str, str]] = {
    "/model": ("PROVIDER/MODEL", "Switch model (keeps history)"),
    "/models": ("[PROVIDER]", "List models (active provider, or PROVIDER if given)"),
    "/providers": ("", "List registered providers"),
    "/history": ("", "Show the conversation transcript"),
    "/system": ("TEXT", "Replace the system message"),
    "/system-file": ("PATH", "Replace the system message from a file"),
    "/image": ("PATH", "Queue an image for the next turn"),
    "/images": ("", "List queued images"),
    "/usage": ("", "Toggle the post-turn usage summary"),
    "/show": ("", "Alias for /usage"),
    "/timing": ("", "Toggle the post-turn timing line"),
    "/temperature": ("FLOAT (or off)", "Set or clear the temperature override"),
    "/max-tokens": ("INT", "Set the max_tokens override"),
    "/stream": ("on|off", "Toggle streaming for subsequent turns"),
    "/ping": ("[PROVIDER]", "Health-check the active (or named) provider"),
    "/cost": ("", "Show accumulated token usage + cost"),
    "/cost-reset": ("", "Reset the usage accumulator"),
    "/caps": ("", "Show capabilities of the current model"),
    "/clear": ("", "Clear the screen (ANSI escape)"),
    "/clear-history": ("", "Wipe conversation history (keeps system msg)"),
    "/copy": ("", "Copy the last assistant reply (needs pyperclip)"),
    "/help": ("", "Print this help"),
}

def _build_help_text() -> str:
    """Render the slash-command help from the curated ``_HELP_ROWS``.

    The command SET is pinned to HANDLERS by
    ``test_help_rows_cover_every_handler`` -- adding a handler without
    a help row fails the suite, so the two cannot drift. Row order
    follows the curated layout (frequently used commands first, /quit
    last).
    """
    lines = ["Slash commands:"]
    for name, (usage, desc) in _HELP_ROWS.items():
        if usage:
            lines.append(f"  {name} {usage:<{_USAGE_COL_WIDTH}} {desc}")
        else:
            lines.append(f"  {name:<{_NAME_COL_WIDTH}} {desc}")
    # /quit last; its visible line shows the alias set rather
    # than a single name, so it is written out of the loop.
    lines.append("  /quit, /exit, /q             Exit the REPL")
    return "\n".join(lines) + "\n"


HELP_TEXT: str = _build_help_text()
