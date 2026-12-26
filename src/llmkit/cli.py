"""llmkit command-line interface.

A thin reference CLI around the public ``llmkit`` API. Eleven
subcommands: ``chat``, ``complete``, ``embed``, ``embed-images``,
``estimate``, ``models``, ``providers``, ``speak``, ``transcribe``,
``bench``, ``version``.

Install via ``pip install "openllmkit[cli]"``. The ``prompt_toolkit``
dependency is required only for the ``chat`` REPL; all other
subcommands work with stdlib alone.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from llmkit.diagnostics import configure_logging
from llmkit.cli_helpers.cli_call import EXIT_INTERRUPTED, EXIT_OK, EXIT_USAGE_ERROR
from llmkit.cli_parser import build_parser
from llmkit.cli_bench import cmd_bench
from llmkit import cli_client
from llmkit.cli_options import BenchOptions, options_for
from llmkit.cli_commands.info import cmd_version, cmd_providers, cmd_models
from llmkit.cli_commands.run import cmd_speak, cmd_transcribe, cmd_estimate, cmd_complete, cmd_embed, cmd_embed_images
from llmkit.cli_commands.chat import cmd_chat


__all__ = ["main"]


def _cmd_bench(opts: BenchOptions) -> int:
    """The bench subcommand, handed the tracked client builder (cli_bench never imports this module)."""
    return cmd_bench(
        opts, cli_client.build_client_tracked,
        untracked_builder=cli_client.build_client_untracked,
    )


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """The CLI entry point: build the parser, hook shell completion,
    parse (a parse-interrupt prints ``[interrupted]`` and exits with
    the interrupt code), honor ``--version``, configure logging at
    the chosen level, and dispatch the subcommand handler. Returns
    the process exit code; the uniform ``KeyboardInterrupt`` face
    for every subcommand lives here.
    """
    parser = build_parser()
    # Shell completions (bash/zsh) via argcomplete.
    # No-op unless the shell exports _ARGCOMPLETE_COMP_WORDS (i.e.
    # completion is actively requesting candidates), and silently
    # skipped when argcomplete is not installed -- the CLI runs
    # identically either way. Registration (once per shell):
    #   eval "$(register-python-argcomplete llmkit)"
    try:
        import argcomplete
        argcomplete.autocomplete(parser)
    except ImportError:
        pass
    try:
        args = parser.parse_args(argv)
    except KeyboardInterrupt:
        # Ctrl-C during option parsing gets the same uniform face as an
        # interrupt inside a subcommand; completion-mode autocomplete
        # keeps the shell's own interrupt face.
        print("[interrupted]", file=sys.stderr)
        return EXIT_INTERRUPTED

    if args.version:
        return cmd_version(None)

    if args.command is None:
        parser.print_help()
        return EXIT_OK

    # Configure logging. The CLI cleanup stack's atexit
    # registration defers to first use (build_client_tracked
    # holds the rationale).
    configure_logging(args.log_level)

    handlers: dict[str, Callable[[Any], int]] = {
        "version": cmd_version,
        "providers": cmd_providers,
        "models": cmd_models,
        "complete": cmd_complete,
        "embed": cmd_embed,
        "embed-images": cmd_embed_images,
        "chat": cmd_chat,
        "estimate": cmd_estimate,
        "transcribe": cmd_transcribe,
        "speak": cmd_speak,
        "bench": _cmd_bench,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return EXIT_USAGE_ERROR
    try:
        return handler(options_for(args))
    except KeyboardInterrupt:
        # Ctrl-C anywhere in a subcommand (the capability check's network call,
        # bench's warmup) is user-initiated, not a crash: one place, one message, the SIGINT code.
        print("[interrupted]", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
