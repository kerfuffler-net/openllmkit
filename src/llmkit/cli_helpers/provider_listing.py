"""The provider-listing entry lines: one public home.

Consumed by ``cli_slash._models._cmd_providers`` (the REPL /providers,
which prepends the ``Providers:`` header) and by
``cli_commands.info.cmd_providers`` (the subcommand, which prints the
bare entries). Both consumers already import from ``cli_helpers``;
``cli_slash`` never imports ``cli.py``, so the facade's import
direction is unaffected by this home.
"""

from __future__ import annotations

from typing import TypedDict, cast

from llmkit.providers import list_providers


class ProviderEntry(TypedDict):
    """One registry snapshot row: the contract ``list_providers()``
    publishes and this module renders."""
    key: str
    is_stub: bool
    reason: str | None


def provider_entry_lines() -> list[str]:
    """The provider-listing loop's entry lines (one shared home)."""
    lines: list[str] = []
    for raw_entry in list_providers():
        if not isinstance(raw_entry, dict):
            # A non-dict registry row degrades visibly like every
            # other malformed entry (a listing page is never worth
            # a traceback).
            lines.append("  <malformed registry entry>")
            continue
        entry = cast(ProviderEntry, raw_entry)
        key = entry.get("key")
        if not isinstance(key, str):
            # A malformed registry entry degrades visibly instead of
            # raising at the CLI edge (a listing page is never worth
            # a traceback).
            lines.append("  <malformed registry entry>")
            continue
        if entry.get("is_stub"):
            reason = entry.get("reason") or "not yet implemented"
            lines.append(f"  {key:12s}  stub ({reason})")
        else:
            lines.append(f"  {key:12s}  implemented")
    return lines
