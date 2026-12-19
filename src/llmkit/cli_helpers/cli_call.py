"""CLI error handling — cli_handle_error mapping."""

from __future__ import annotations

import sys

from llmkit import LLMKitConfigurationError, LLMKitError, LLMKitRequestError

# CLI exit codes (Unix convention). They are CLI policy, not library
# surface -- the CLI is a library consumer like any other; the library
# itself never returns exit codes.
EXIT_OK = 0
EXIT_PROVIDER_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_INTERNAL_ERROR = 3
# 130 is the standard Unix exit code for SIGINT (128 + 2).
EXIT_INTERRUPTED = 130


def print_error(e: BaseException) -> None:
    """Print a LLMKitError to stderr as a friendly one-liner.

    CLI error handling, not capability checking; its only consumers
    (the cli_call and repl error paths) live on this side of the split.
    """
    print(f"Error: {e}", file=sys.stderr)


def cli_handle_error(
    e: BaseException,
) -> int:
    """Map a caught exception to a CLI exit code.

    Prints a user-facing error message to stderr and returns the
    suggested exit code. KeyboardInterrupt maps to the SIGINT exit
    code (EXIT_INTERRUPTED -- user-initiated, not a crash); the
    control-flow pair (SystemExit, GeneratorExit) re-raises (its
    contracts are the exit-code carrier and generator teardown,
    never a return value). Debug-mode
    traceback display is the caller's job (the cli.py / complete.py
    edge handlers re-raise; repl.py prints the traceback and keeps
    the REPL alive) -- the print+int contract vs. the debug re-raise
    are split between this function and cli_handle_error_debug.
    """
    # Ctrl-C mid-call is user-initiated, not an error --
    # map to the standard SIGINT exit code (EXIT_INTERRUPTED) for
    # consistency with the CLI's stream-construction and iteration
    # handlers, which already special-case KeyboardInterrupt.
    if isinstance(e, KeyboardInterrupt):
        print("[interrupted]", file=sys.stderr)
        return EXIT_INTERRUPTED
    if isinstance(e, (SystemExit, GeneratorExit)):
        # Control-flow exits own their own contract: SystemExit
        # carries the requested exit code, GeneratorExit closes the
        # generator's scope. Mapping either to a return value severs
        # the protocol; both re-raise.
        raise e
    if isinstance(e, LLMKitError):
        print_error(e)
        if isinstance(e, (LLMKitConfigurationError, LLMKitRequestError)):
            return EXIT_USAGE_ERROR
        return EXIT_PROVIDER_ERROR
    print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
    # (Value/OSError) read as user input here: the CLI edge's own
    # calls (path reads, shell-style expansion) raise these for bad
    # args; a library-internal one still surfaces the type line.
    # A TypeError is a shape bug inside the library (or a caller's
    # structural misuse at the call site): internal, not usage.
    if isinstance(e, (ValueError, OSError)):
        return EXIT_USAGE_ERROR
    if isinstance(e, TypeError):
        return EXIT_INTERNAL_ERROR
    # Non-provider exceptions (RuntimeError, KeyError, AttributeError,
    # NameError, etc.) are library-internal bugs or user-config errors,
    # not provider errors. Map to EXIT_INTERNAL_ERROR.
    return EXIT_INTERNAL_ERROR


def cli_handle_error_debug(
    e: BaseException,
    debug: bool,
) -> int:
    """cli_handle_error with the CLI edge's debug policy.

    ``debug=True`` re-raises after the mapping (the CLI edge shows the
    full traceback via the interpreter's default handler; the REPL
    caller catches it, prints the traceback, and keeps the REPL
    alive). ``debug=False`` returns the mapped code. The mapping and
    its friendly line run on BOTH faces (the exit face never depends
    on the debug flag); debug only adds the re-raise. Under the CLI
    edge the numeric exit is the interpreter's unhandled-raise face;
    the mapped code prints for the REPL caller, which catches and
    continues. This is the ONLY place in the CLI error path where a
    call can raise --
    cli_handle_error itself is pure (print + return int).
    """
    code = cli_handle_error(e)
    if debug:
        raise e
    return code
