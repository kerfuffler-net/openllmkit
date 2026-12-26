"""Session slash-command handlers.

Handlers that manage the REPL session itself: /quit, /clear,
/clear-history, /help, /history, /system, /system-file, /image,
/images, /copy, plus the ``_cmd_unknown`` catch-all. The facade
is ``cli_slash/__init__.py``.
"""

from __future__ import annotations

from llmkit import ImageBlock, Message, Role, TextBlock
from llmkit.cli_helpers.images import MAX_IMAGES, guess_media_type, read_image_file
from llmkit.cli_state import ReplState, SlashResult

from llmkit.cli_slash._help import HELP_TEXT


# /history one-line preview: cut length for each message's text preview.
_HISTORY_PREVIEW_CHARS = 60

def _cmd_quit(_state: ReplState, _rest: str) -> SlashResult:
    """/quit, /exit, /q -- all aliased to the same handler."""
    return SlashResult.quit()


def _cmd_clear(_state: ReplState, _rest: str) -> SlashResult:
    """/clear -- erase the screen via ANSI escape, keep history."""
    # ESC[2J clears the whole screen; ESC[H moves the cursor
    # to the top-left. Goes to stderr so it stays safe under
    # pipelines. Silent on success.
    return SlashResult.ok(["\x1b[2J\x1b[H"])


def _cmd_clear_history(state: ReplState, _rest: str) -> SlashResult:
    """/clear-history -- keep the system message, drop the rest."""
    state.history[:] = [m for m in state.history if m.role == Role.SYSTEM]
    state.image_queue.clear()
    return SlashResult.ok(["History cleared."])


def _cmd_help(_state: ReplState, _rest: str) -> SlashResult:
    """/help -- print the command list to stderr."""
    return SlashResult.ok([HELP_TEXT])


def _cmd_history(state: ReplState, _rest: str) -> SlashResult:
    """/history -- print a one-line-per-message summary."""
    lines: list[str] = []
    for i, m in enumerate(state.history):
        content = m.content if isinstance(m.content, str) else (
            f"[{len(m.content)} blocks]"
        )
        preview_short = (
            content[:_HISTORY_PREVIEW_CHARS] + "..."
            if len(content) > _HISTORY_PREVIEW_CHARS else content
        )
        lines.append(f"  {i:3d}  [{m.role.value}]  {preview_short}")
    return SlashResult.ok(lines)


def _set_system_message(state: ReplState, text: str) -> None:
    """Replace-or-insert the system message (shared by /system and
    /system-file: both replace the leading system message when one
    exists, else insert one at the head of the history)."""
    if state.history and state.history[0].role == Role.SYSTEM:
        state.history[0] = Message(Role.SYSTEM, text)
    else:
        state.history.insert(0, Message(Role.SYSTEM, text))


def _cmd_system(state: ReplState, rest: str) -> SlashResult:
    """/system TEXT -- replace the system message."""
    # The dispatcher's split(maxsplit=1) preserves trailing
    # space (the leading one is consumed by the split); /system-file and
    # /image strip, so /system should too.
    rest = rest.strip()
    if not rest:
        return SlashResult.ok(["Usage: /system TEXT"])
    _set_system_message(state, rest)
    return SlashResult.ok(["System message updated."])


def _cmd_system_file(state: ReplState, rest: str) -> SlashResult:
    """/system-file PATH -- replace the system message from a file."""
    # strip -- a leading space from the dispatcher's split would make a
    # valid path unreadable (file-not-found).
    rest = rest.strip()
    if not rest:
        return SlashResult.ok(["Usage: /system-file PATH"])
    # A shell-style path expands like every other CLI file path; the
    # read is bounded (the capped reader keeps the REPL's system
    # message bounded like every other CLI text face).
    from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES, read_capped_file

    data, err = read_capped_file(
        rest,
        DEFAULT_MAX_TEXT_BYTES,
        cannot_read=lambda p, e: f"Error: {e}",
        over_cap=lambda p, cap: f"Error: {p} exceeds the {cap} byte cap",
    )
    if data is None:
        # The helper's contract: (None, err) with the reason in err.
        assert err is not None
        return SlashResult.ok([err])
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return SlashResult.ok(
            [f"Error: {rest} is not valid UTF-8 ({e})"]
        )
    _set_system_message(state, text)
    return SlashResult.ok([f"System message loaded from {rest}."])


def _cmd_image(state: ReplState, rest: str) -> SlashResult:
    """/image PATH -- queue an image for the next turn."""
    # strip -- same leading/trailing-space hazard as /system-file.
    rest = rest.strip()
    if not rest:
        return SlashResult.ok(["Usage: /image PATH"])
    if len(state.image_queue) >= MAX_IMAGES:
        # Hard cap is MAX_IMAGES, enforced BEFORE any disk I/O: a /image on a full
        # queue should not pay for the read + memory allocation before
        # rejecting. Check the cap first; only read when we will actually
        # queue it.
        # The queue sits at the hard cap NOW: after the next turn's
        # image it would clear. /clear-history drops the queue.
        return SlashResult.ok([
            f"Error: image queue full ({MAX_IMAGES} held); hard cap is "
            f"{MAX_IMAGES}. Clear the queue with /clear-history."
        ])
    data, err = read_image_file(rest)
    if data is None:
        # read_image_file returns the error; report via
        # SlashResult, consistent with
        # _cmd_system_file.
        return SlashResult.ok([f"Error: {err}"])
    state.image_queue.append(
        ImageBlock(data=data, media_type=guess_media_type(rest))
    )
    return SlashResult.ok([f"Queued {rest} for next turn."])


def _cmd_images(state: ReplState, _rest: str) -> SlashResult:
    """/images -- list queued images."""
    if not state.image_queue:
        return SlashResult.ok(["No images queued."])
    lines = []
    for i, block in enumerate(state.image_queue):
        lines.append(
            f"  {i}: <{len(block.data)} bytes, {block.media_type}>"
        )
    return SlashResult.ok(lines)


def _cmd_copy(state: ReplState, _rest: str) -> SlashResult:
    """/copy -- copy the last assistant response (no-op without pyperclip).

    ``pyperclip.copy`` expects a string, so multi-block content is
    flattened: ``str`` content is copied as-is; list-of-ContentBlock
    content is concatenated from each TextBlock; non-text blocks
    (Image, ToolUse, ToolResult) are skipped with a note. For
    tool-call responses with no text, "no text to copy" is reported
    rather than crashing on a TypeError.
    """
    try:
        import pyperclip
    except ImportError:
        return SlashResult.ok([
            "pyperclip not installed; install with "
            "'pip install pyperclip' to enable /copy"
        ])
    if not state.history or state.history[-1].role != Role.ASSISTANT:
        return SlashResult.ok(["No response to copy yet."])
    content = state.history[-1].content
    if isinstance(content, str):
        text = content
    else:
        # Multi-block response: concatenate text from each
        # block. Non-text blocks are skipped (we can't
        # meaningfully copy an image to a clipboard).
        text = "".join(
            block.text for block in content
            if isinstance(block, TextBlock)
        )
        if not text:
            return SlashResult.ok([
                "Last response has no text content "
                "(tool calls, images, etc.) to copy."
            ])
    try:
        pyperclip.copy(text)
    except Exception as e:
        # Clipboard access is runtime/environment-dependent (no X server
        # on a headless box, Wayland/clipboard-daemon hiccups, etc.). A
        # failure here should report, not crash the CLI.
        return SlashResult.ok([f"Error: could not access clipboard: {e}"])
    return SlashResult.ok(["Last response copied to clipboard."])


def _cmd_unknown(cmd: str) -> SlashResult:
    """Catch-all for unrecognized commands. Returns handled=True so the
    REPL doesn't fall through and send the slash-line to the model."""
    return SlashResult.ok([
        f"Unknown command: {cmd}. Type /help for the command list."
    ])