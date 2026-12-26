"""REPL helpers — load_chat_system, load_chat_images, build_options, consume_stream, print_non_streaming_turn, do_user_turn."""

from __future__ import annotations

import sys
import time
import traceback
from typing import TYPE_CHECKING, Any, Iterator

from llmkit import (
    ChatResponse, ContentBlock, ImageBlock, Message, Role, TextBlock,
    ToolCall, ToolUseBlock,
)

from llmkit.cli_helpers.images import (
    read_image_file,
    guess_media_type,
    image_cap_error,
)
from llmkit.cli_helpers.cli_call import cli_handle_error_debug, print_error
from llmkit.cli_helpers.model_parsing import guard_sampling_params
from llmkit.cli_helpers.output import render_status_lines
from llmkit.cli_helpers.stream import iter_stream

if TYPE_CHECKING:
    from llmkit import StreamChunk
    from llmkit.cli_options import ChatOptions
    from llmkit.cli_state import ReplState


def load_chat_system(opts: ChatOptions) -> tuple[str | None, str | None]:
    """Resolve the REPL's system message from ``--system`` or
    ``--system-file``.

    Returns ``(system, error)``: the text-or-None beside the read
    failure's message; ``error`` is None on the no-system-message
    face.
    """
    system: str | None = opts.system
    if opts.system_file:
        # The capped reader is the one home; the read is bounded like
        # every other CLI text face. A rogue or over-cap file prints
        # the error and the REPL continues WITHOUT a system message:
        # a startup-file typo must not kill the session, and must not
        # pass unseen either.
        from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES, read_capped_file

        data, err = read_capped_file(
            opts.system_file,
            DEFAULT_MAX_TEXT_BYTES,
            cannot_read=lambda p, e: f"Error: cannot read system file: {e}",
            over_cap=lambda p, cap: (
                f"Error: cannot read system file: {p} exceeds the "
                f"{cap} byte cap"),
        )
        if data is None:
            # The helper's contract: (None, err) with the reason in err.
            assert err is not None
            print(err, file=sys.stderr)
            return None, err
        try:
            system = data.decode("utf-8")
        except UnicodeDecodeError as e:
            err = f"Error: cannot read system file: {e}"
            print(err, file=sys.stderr)
            return None, err
        return system, None
    return system, None


def load_chat_images(opts: ChatOptions) -> list[ImageBlock] | None:
    """Pre-load the images queued at REPL startup. Enforces the
    MAX_IMAGES cap (via the shared images.image_cap_error check --
    the same one complete.py uses)."""
    _err = image_cap_error(len(opts.image))
    if _err is not None:
        print(_err, file=sys.stderr)
        return None
    image_blocks: list[ImageBlock] = []
    for path in opts.image:
        data, err = read_image_file(path)
        if data is None:
            # read_image_file returns the error; the startup
            # loader reports it to stderr.
            print(f"Error: {err}", file=sys.stderr)
            return None
        image_blocks.append(ImageBlock(data=data, media_type=guess_media_type(path)))
    return image_blocks


def build_options(state: "ReplState") -> dict[str, Any]:
    """Build the ``options`` dict from the REPL's state."""
    options: dict[str, Any] = {}
    if state.temperature is not None:
        options["temperature"] = state.temperature
    if state.max_tokens is not None:
        options["max_tokens"] = state.max_tokens
    return options


def _assistant_message(
    text: str, tool_calls: list[ToolCall],
) -> Message:
    """The assistant history message from one turn's content: a plain
    string when the turn is text-shaped, otherwise the full block
    composition ([TextBlock] plus one ToolUseBlock per complete tool
    call). Callers own the non-empty precondition (text or calls
    present) -- the composer alone would build the poisoning empty
    turn. A tool-only turn carries blocks, never nothing -- dropping
    it would strand the queued tool results on the next provider
    call; provider_data echoes the model's extension face per the
    block's documented copy law.
    """
    if not tool_calls:
        return Message(Role.ASSISTANT, text)
    content: list[ContentBlock] = []
    if text:
        content.append(TextBlock(text=text))
    for tc in tool_calls:
        content.append(
            ToolUseBlock(
                id=tc.id,
                name=tc.name,
                input=tc.arguments,
                provider_data=tc.provider_data,
            )
        )
    return Message(Role.ASSISTANT, content)


def consume_stream(
    state: "ReplState",
    stream: Iterator[StreamChunk],
    t0: float,
) -> str:
    """Consume a streaming response in the REPL.

    The iteration + exception handling live in the shared
    ``iter_stream`` helper (cli_helpers/stream.py); the REPL-only
    behaviour (live printing to stderr, appending partial text to
    history, reporting the error) stays here. This function takes no
    argparse namespace -- the loop passes the few flags it needs
    explicitly.
    """
    def _print_delta(text: str) -> None:
        print(text, end="", flush=True, file=sys.stderr)

    result = iter_stream(stream, on_text=_print_delta)
    partial = result.text

    if result.error is not None:
        if isinstance(result.error, KeyboardInterrupt):
            print("\n[interrupted]", flush=True, file=sys.stderr)
        else:
            print("", flush=True, file=sys.stderr)
            print_error(result.error)
        # An empty assistant turn poisons every later turn: nothing
        # empty is appended.
        if partial or result.tool_calls:
            state.history.append(_assistant_message(partial, result.tool_calls))
        return partial

    print("", flush=True, file=sys.stderr)
    if partial or result.tool_calls:
        state.history.append(_assistant_message(partial, result.tool_calls))
    # The shared usage/timing status-line renderer (output.py --
    # the same vocabulary render_response emits at the CLI edge).
    for _line in render_status_lines(
        result.final_chunk.usage if result.final_chunk else None,
        show_usage=state.show_usage,
        show_timing=state.show_timing,
        elapsed_s=time.time() - t0,
    ):
        print(_line, file=sys.stderr)
    return partial


def print_non_streaming_turn(
    state: "ReplState",
    resp: ChatResponse,
    elapsed_s: float,
) -> None:
    """Finalize a non-streaming REPL turn."""
    # An empty turn (no text and no tool calls) is never appended --
    # it would poison every later turn.
    if resp.text or resp.tool_calls:
        state.history.append(_assistant_message(resp.text, resp.tool_calls))
    print(f"\n{resp.text}\n", file=sys.stderr)
    # The shared usage/timing status-line renderer (output.py --
    # the same vocabulary render_response emits at the CLI edge).
    for _line in render_status_lines(
        resp.usage,
        show_usage=state.show_usage,
        show_timing=state.show_timing,
        elapsed_s=elapsed_s,
    ):
        print(_line, file=sys.stderr)


def _assistant_content_present(content: "str | list[Any]") -> bool:
    """Whether assistant content carries anything a provider accepts:
    a non-empty string, or a block list holding text or tool use."""
    if not content:
        return False
    if isinstance(content, str):
        return True
    return any(
        (isinstance(b, TextBlock) and b.text) or isinstance(b, ToolUseBlock)
        for b in content
    )


def do_user_turn(
    state: "ReplState",
    retries: int | None,
    t0: float,
) -> None:
    """Execute one user turn. Never returns a value (a dead signal
    the caller would ignore). The REPL loop continues unconditionally
    after this returns; errors and interrupts roll back the queued
    user message and are handled inline below.

    In debug mode, exceptions are shown as a full traceback: the
    re-raise lives in ``cli_handle_error_debug``
    (``cli_handle_error`` itself is pure), and the REPL loop catches
    the re-raise here so an exception in debug mode prints the
    traceback without terminating the REPL.

    The caller passes an explicit ``retries`` value -- the REPL state
    does not reach through a second object (the argparse namespace)
    to read a flag.
    """
    options = build_options(state)
    if state.model:
        try:
            guard_sampling_params(options, state.model)
        except Exception as e:
            # A knob-shape refusal degrades to a printed error and the
            # turn skip -- the REPL session lives (the same visible
            # policy as the slash-command guards); the options never
            # reach a provider. The caller queued the user message
            # right before this call: roll it back, the same face the
            # client-call arms read below -- a skipped turn must not
            # leave the message behind for the next turn to re-send.
            if state.history:
                state.history.pop()
            print_error(e)
            return
    debug = state.debug if hasattr(state, "debug") else False
    # client is typed ``LLMClient | None`` (the REPL is always
    # constructed with a real client; ``None`` exists for the slash-
    # command guards and tests). The guard degrades the turn to the
    # printed-error + history-rollback face below; the session lives.
    client = state.client
    if client is None:
        # The same rollback arm the failure paths below read: the
        # caller queued the user message right before this call, and
        # a skipped turn must not leave it behind for the next turn
        # to re-send.
        if state.history:
            state.history.pop()
        print("Error: no client; run with --model or LLMKIT_MODEL", file=sys.stderr)
        return
    # The stream/non-stream branches share one error
    # policy (history rollback + cli_handle_error
    # + the debug re-raise). The client call is the only branch
    # point; both failure and success paths are single-sourced.
    # Send-gate: sweep empty assistant turns from the history before
    # the provider call rides (the append sites above are the primary
    # face; this sweeps externally-mutated state too). A turn is
    # empty when its content is falsy, an empty string, or a block
    # list with no text or tool use.
    state.history[:] = [
        m for m in state.history
        if m.role is not Role.ASSISTANT or _assistant_content_present(m.content)
    ]
    stream = resp = None
    hist_len = len(state.history)
    try:
        if state.stream:
            stream = client.complete_stream(
                state.history, model=state.model, options=options,
                format_schema=state.format_schema,
                retries=retries,
            )
        else:
            resp = client.complete(
                state.history, model=state.model, options=options,
                format_schema=state.format_schema,
                retries=retries,
            )
    except KeyboardInterrupt:
        # Ctrl-C during the (blocking) client call -- the standard way
        # to abort a slow generation. Roll back the just-queued user
        # message so the next turn starts clean, then continue the REPL
        # (no traceback, no session death). The consume_stream helper
        # already catches Ctrl-C during iteration; this closes the
        # call-construction gap.
        if state.history:
            state.history.pop()
        print("[interrupted]", file=sys.stderr)
        return
    except Exception as e:
        if state.history:
            state.history.pop()
        try:
            cli_handle_error_debug(e, debug)
        except Exception:
            # debug=True re-raises; print the traceback to stderr
            # so the user can see it, then continue the REPL.
            traceback.print_exc(file=sys.stderr)
        return
    if stream is not None:
        consume_stream(state, stream, t0)
    else:
        # resp is always assigned here: the stream branch fills
        # `stream` instead, and any exception in either call returned
        # early above. mypy cannot see that invariant.
        print_non_streaming_turn(state, resp, time.time() - t0)  # type: ignore[arg-type]
    # A turn that answered nothing (an error with no partial, an empty
    # response, an interrupt before the first chunk) leaves the queued
    # user message unanswered: pop it so the next turn starts
    # single-user (consecutive user turns break alternation-strict
    # providers).
    if len(state.history) == hist_len and state.history:
        state.history.pop()