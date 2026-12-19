"""The chat subcommand: pre-REPL setup, the readline wrapper and the REPL loop.
"""

from __future__ import annotations

from typing import Any
import sys
import time

from llmkit import COMPLETE_CAPABILITY, ContentBlock, Message, Role, TextBlock
from llmkit.cli_helpers.cli_call import EXIT_OK, EXIT_USAGE_ERROR, cli_handle_error_debug
from llmkit.cli_helpers.complete import load_format_schema
from llmkit.cli_helpers.repl import do_user_turn, load_chat_images, load_chat_system
from llmkit.cli_slash import handle_slash_command
from llmkit.cli_state import ReplState
from llmkit import cli_client
from llmkit.cli_options import ChatOptions


# ---------------------------------------------------------------------------
# Cached optional import: prompt_toolkit
# ---------------------------------------------------------------------------
# The memo sentinel is a dedicated object(): a value the cached
# tuple-or-None can never collide with (a string sentinel shared the
# type domain it guarded).
_PTK_UNSET: Any = object()
_prompt_toolkit_cache: tuple[Any, ...] | None = _PTK_UNSET


def _get_prompt_toolkit() -> tuple[Any, ...] | None:
    """Return (prompt, InMemoryHistory) or None if prompt_toolkit is missing.

    Called from ``_readline()`` on every REPL turn; the result is
    memoized in ``_prompt_toolkit_cache`` so the import dance runs
    once per process. Returns ``None`` when the optional
    ``prompt_toolkit`` package is not installed.
    """
    global _prompt_toolkit_cache
    if _prompt_toolkit_cache is _PTK_UNSET:
        # First call (the sentinel is unset).
        try:
            from prompt_toolkit import prompt as _pt_prompt
            from prompt_toolkit.history import InMemoryHistory as _pt_history
            result: tuple[Any, ...] | None = (_pt_prompt, _pt_history)
        except ImportError:
            result = None
        _prompt_toolkit_cache = result
        return result
    return _prompt_toolkit_cache


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# REPL (chat)
# ---------------------------------------------------------------------------

def _prepare_chat(opts: ChatOptions) -> ReplState | int | None:
    """Pre-REPL setup for ``chat``: system/images/schema/model resolution,
    client construction, state build, and the startup capability check.

    Each failure prints its own stderr error (where the helper owns the
    message). A missing model returns ``None`` (the caller bails with
    EXIT_USAGE_ERROR); a builder raise maps through cli_handle_error_debug
    and returns its exit code, which the caller forwards -- the provider
    bucket survives chat like every other subcommand.

    Split out of ``cmd_chat`` so unit-testing the welcome banner or the
    capability-check prelude does not require running the full REPL.
    """
    # Pre-call setup (system message, image pre-load, state
    # init, capability check). The system and image loaders
    # print their own stderr error and return None on failure;
    # the caller bails with EXIT_USAGE_ERROR. The format-schema
    # loader returns (value, error); the caller prints the
    # error line verbatim.
    system = load_chat_system(opts)
    if system is None and opts.system_file:
        # load_chat_system returns None only on a read
        # failure (the case where --system-file is set but
        # the file can't be read). If --system-file is not
        # set, it returns args.system which may itself
        # be None -- that's the "no system message" path,
        # not an error.
        return None
    image_queue = load_chat_images(opts)
    if image_queue is None:
        return None
    # chat --format-schema (parity with complete). Loaded once at
    # startup; applies to every model reply for the whole session.
    chat_format_schema = None
    if opts.format_schema:
        chat_format_schema, schema_error = load_format_schema(
            opts.format_schema)
        if schema_error is not None:
            print(schema_error, file=sys.stderr)
            return None
    resolved_model = cli_client.resolve_model(opts.config, capability="complete")
    if resolved_model:
        model = resolved_model
    else:
        # The mock fallback is removed: interactive convenience
        # is not worth synthetic replies under a real-provider
        # configuration. Fail-closed like cmd_complete/cmd_embed.
        # The mock stays reachable via --model mock/helmsman.
        print(
            "Error: --model is required (or set LLMKIT_MODEL); "
            "e.g. ollama/llama3.2 or mock/helmsman",
            file=sys.stderr,
        )
        return None
    history_list: list[Message] = []
    if system:
        history_list.append(Message(Role.SYSTEM, system))
    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        # _prepare_chat's failure faces: the missing-model face prints
        # its own stderr error and returns None (the caller maps it to
        # EXIT_USAGE_ERROR); a builder raise maps through
        # cli_handle_error_debug and the returned code threads out, so
        # a provider-bucket failure keeps its bucket instead of
        # collapsing to the usage bucket. debug=True re-raises here,
        # keeping the traceback contract upstream.
        return cli_handle_error_debug(e, bool(getattr(opts, "debug", False)))
    state = ReplState(
        history=history_list,
        image_queue=image_queue,
        model=model,
        show_usage=opts.show_usage,
        show_timing=opts.show_timing,
        temperature=opts.temperature,
        max_tokens=opts.max_tokens,
        stream=opts.stream,
        client=client,
        debug=opts.debug,
        format_schema=chat_format_schema,
    )
    # Capability check: reject embed-only models at REPL
    # startup. The previous behaviour was to silently
    # fail on the first call with a LLMKitNotSupportedError
    # from the provider. Better to fail fast with a clear
    # message and a suggested model.
    if state.model:
        try:
            ok = cli_client.require_capability(state.model, COMPLETE_CAPABILITY, client)
        except Exception as e:
            return cli_handle_error_debug(e, opts.debug)
        if not ok:
            return None
    return state


def cmd_chat(opts: ChatOptions) -> int:
    """The interactive REPL.

    Decomposed into well-defined steps. The helpers are in
    :mod:`llmkit.cli_helpers` (see
    :func:`load_chat_system`, :func:`load_chat_images`,
    :func:`build_options`, :func:`consume_stream`,
    :func:`print_non_streaming_turn`); :func:`_prepare_chat` owns
    the pre-REPL setup; this function is the readline/dispatch/turn
    loop only.
    """
    state = _prepare_chat(opts)
    if state is None:
        return EXIT_USAGE_ERROR
    if isinstance(state, int):
        return state

    print("llmkit chat REPL. Type your message and hit Enter. /help for commands.", file=sys.stderr)
    if state.model:
        print(f"Model: {state.model}", file=sys.stderr)

    while True:
        try:
            line = _readline(state)
        except (EOFError, KeyboardInterrupt):
            print("\nBye.", file=sys.stderr)
            return EXIT_OK
        line = line.strip()
        if not line:
            continue

        # Slash-command? Dispatched to cli_slash.handle_slash_command,
        # which returns a SlashResult. The REPL loop reads
        # result.handled (skip-to-model if False, which never
        # happens -- the dispatcher always returns handled=True)
        # and result.should_quit (exit the REPL).
        if line.startswith("/"):
            result = handle_slash_command(line, state)
            if result.should_quit:
                return EXIT_OK
            # handled=True always (the dispatcher routes unknown
            # commands to the _cmd_unknown handler which prints
            # the standard error and returns handled=True). So
            # the loop always continues here.
            continue

        # Regular user turn.
        if state.image_queue:
            content_list: list[ContentBlock] = [TextBlock(line), *state.image_queue]
            state.image_queue.clear()
        else:
            content_list = [TextBlock(line)]
        state.history.append(Message(Role.USER, content_list))

        t0 = time.time()
        # The argparse namespace does not cross the state/args
        # boundary -- the one flag the turn needs (retries) is passed
        # explicitly (the last argparse escape hatch in the REPL turn path).
        do_user_turn(state, opts.retries, t0)


# ---------------------------------------------------------------------------
# Readline (with prompt_toolkit if available)
# ---------------------------------------------------------------------------

def _readline(state: "ReplState") -> str:
    """Read one line from the user.

    Uses prompt_toolkit if installed (history, multi-line, signals).
    Falls back to input() if not.

    The prompt_toolkit history is session-scoped: stored on
    ``state.pt_history`` and created lazily on the first call. A new
    REPL session (a new ReplState) gets its own history, so a second
    ``cmd_chat`` in the same process does not inherit the first
    session's prompt_toolkit history (a process-level history
    global would leak entries across sessions).

    Raises:
        EOFError: on Ctrl-D / end-of-input.
        KeyboardInterrupt: on Ctrl-C.
    """
    pt = _get_prompt_toolkit()
    if pt is not None:
        prompt_fn, InMemoryHistory = pt
        # Lazily build a history that persists for THIS REPL session.
        if state.pt_history is None:
            state.pt_history = InMemoryHistory()
        # prompt_fn is Any (optional dep); the return is str.
        return str(prompt_fn("> ", history=state.pt_history))
    return input("> ")
