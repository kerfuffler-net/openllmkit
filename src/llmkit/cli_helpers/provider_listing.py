"""The provider-listing entry lines: one public home.

Consumed by ``cli_slash._models._cmd_providers`` (the REPL /providers,
which prepends the ``Providers:`` header) and by
``cli_commands.info.cmd_providers`` (the subcommand, which prints the
bare entries). Both consumers already import from ``cli_helpers``;
``cli_slash`` never imports ``cli.py``, so the facade's import
direction is unaffected by this home.
"""

from __future__ import annotations

from llmkit.providers import list_providers


def provider_entry_lines() -> list[str]:
    """The provider-listing loop's entry lines (one shared home)."""
    lines: list[str] = []
    for entry in list_providers():
        if entry["is_stub"]:
            reason = entry["reason"] or "not yet implemented"
            lines.append(f"  {entry['key']:12s}  stub ({reason})")
        else:
            lines.append(f"  {entry['key']:12s}  implemented")
    return lines
