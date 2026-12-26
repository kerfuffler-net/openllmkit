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

    Prints the user-facing error line (an LLMKitError through
    print_error, other faces as the type line) and returns the
    suggested exit code -- EXCEPT KeyboardInterrupt, which maps with
    NO print: the catching edge owns the [interrupted] face
    (main's handler, the stream-construction catches, the iteration
    helpers) and each flow prints exactly once; the control-flow pair (SystemExit, GeneratorExit) re-raises (its
    contracts are the exit-code carrier and generator teardown,
    never a return value). Debug-mode
    traceback display is the caller's job (the cli.py / complete.py
    edge handlers re-raise; repl.py prints the traceback and keeps
    the REPL alive) -- the debug re-raise is
    cli_handle_error_debug's whole job.
    """
    # Ctrl-C mid-call is user-initiated, not an error: map to the
    # standard SIGINT exit code. The [interrupted] line is the
    # catching edge's own print (one face per flow); the mapping
    # stays print-free for it.
    if isinstance(e, KeyboardInterrupt):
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
    alive). ``debug=False`` returns the mapped code. KeyboardInterrupt
    is the one exception that never re-raises: it maps print-free and
    returns, so main's own [interrupted] catch stays the single face.
    Under the CLI edge the numeric exit is the interpreter's
    """
    code = cli_handle_error(e)
    if e.__class__ is KeyboardInterrupt:
        # The KI face is the catching edge's own [interrupted] print;
        # debug mode adds nothing to it -- return the mapped code like
        # every other face (a re-raise here would surface an
        # interpreter interrupt face instead of the mapped exit).
        return code
    if debug:
        # No debug re-raise lives in cli_handle_error itself; the
        # debug re-raise is this wrapper's whole job.
        raise e
    return code
