"""Complete subcommand helpers — load_complete_images, load_complete_system, build_complete_messages, run_complete_stream, run_complete_non_stream."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmkit import LLMClient
    from llmkit.cli_options import CompleteOptions

import json
import sys
import time
from pathlib import Path

from llmkit import ImageBlock, Message, ResponseSchema, Role

from llmkit.cli_helpers.cli_call import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    cli_handle_error_debug,
)
from llmkit.cli_helpers.images import (
    guess_media_type,
    image_cap_error,
    read_image_file,
)
from llmkit.cli_helpers.output import render_response, render_json_response
from llmkit.cli_helpers.stream import iter_stream


def load_complete_images(
    opts: CompleteOptions,
) -> tuple[list[ImageBlock], str | None]:
    """Load --image files for the complete subcommand. Enforces the
    MAX_IMAGES cap.

    Returns ``(blocks, error)``: ``error`` carries the FINAL stderr
    line when the cap refuses or a file fails to read, ``blocks``
    rides empty on any error; the caller prints the line verbatim.
    """
    if not opts.images:
        return [], None

    # The shared 4-image cap check (images.image_cap_error --
    # repl.py and cli_slash/_session.py enforce the same cap).
    _err = image_cap_error(len(opts.images))
    if _err is not None:
        return [], _err
    blocks: list[ImageBlock] = []
    for path in opts.images:
        data, err = read_image_file(path)
        if data is None:
            # read_image_file returns the error; the loader composes
            # the final stderr line, the caller prints it.
            return [], f"Error: {err}"
        blocks.append(ImageBlock(data=data, media_type=guess_media_type(path)))
    return blocks, None


def load_format_schema(
    path: str,
) -> tuple[ResponseSchema | None, str | None]:
    """Load a JSON Schema from *path* and wrap it in a strict
    ResponseSchema (shared by complete + chat).

    The file is a plain JSON Schema; the flag always means strict
    enforcement. The name comes from the filename stem (used by
    OpenAI strict mode and provider error messages).

    Returns ``(schema, error)``: ``error`` carries the FINAL stderr
    line when the file cannot be read or the parsed value is not a
    JSON object (an array, string, number or null); the caller
    prints it verbatim.
    """
    from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES, read_capped_file

    data, err = read_capped_file(
        path,
        DEFAULT_MAX_TEXT_BYTES,
        cannot_read=lambda p, e: f"Error: cannot read format schema: {e}",
        over_cap=lambda p, cap: (
            f"Error: cannot read format schema: {p} exceeds the "
            f"{cap} byte cap"),
    )
    if data is None:
        # The helper's contract: (None, err) with the reason in err.
        assert err is not None
        return None, err
    try:
        schema = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"Error: cannot read format schema: {e}"
    if not isinstance(schema, dict):
        # The schema must be a JSON OBJECT: an array, string, number
        # or null parses fine but would surface deep inside a
        # provider as a shape error, far from the user's argument.
        return None, (
            f"Error: cannot read format schema: {path!r} must hold a "
            f"JSON object, got {type(schema).__name__}"
        )
    return (
        ResponseSchema(name=Path(path).stem, schema=schema, strict=True),
        None,
    )


def load_complete_system(
    opts: CompleteOptions,
) -> tuple[tuple[str | None, ResponseSchema | None] | None, str | None]:
    """Load --system and --format-schema for the complete subcommand.

    Returns ``(loaded, error)``: on success ``loaded`` is the
    ``(system, format_schema)`` pair (either element may be None)
    and ``error`` is None; on failure ``loaded`` rides None and
    ``error`` carries the FINAL stderr line -- the caller prints
    it verbatim.
    """
    system = opts.system
    if opts.system_file:
        # A shell-style path expands inside the reader; the read is
        # bounded like every other CLI text face.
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
            return None, err
        try:
            system = data.decode("utf-8")
        except UnicodeDecodeError as e:
            return None, f"Error: cannot read system file: {e}"

    format_schema: ResponseSchema | None = None
    if opts.format_schema:
        format_schema, schema_error = load_format_schema(opts.format_schema)
        if schema_error is not None:
            return None, schema_error

    return (system, format_schema), None


def build_complete_messages(
    system: str | None,
    content: list[Any],
) -> list[Message]:
    """Build the message list for the complete subcommand."""
    messages: list[Message] = []
    if system:
        messages.append(Message(Role.SYSTEM, system))
    messages.append(Message(Role.USER, content))
    return messages


def run_complete_stream(
    client: "LLMClient",
    opts: CompleteOptions,
    messages: list[Message],
    model: str,
    options: dict[str, Any],
    format_schema: ResponseSchema | None,
    t0: float,
) -> int:
    """Run the streaming path for _cmd_complete. Returns exit code.

    The iteration + exception handling live in the shared
    ``iter_stream`` helper (cli_helpers/stream.py); the CLI-only
    behaviour (live printing, JSON payload, exit codes) stays here.
    """
    try:
        stream = client.complete_stream(
            messages, model=model, options=options,
            format_schema=format_schema,
            seed=opts.seed,
            retries=opts.retries,
        )
    except KeyboardInterrupt:
        # Ctrl-C during the (blocking) stream-construction call: map
        # to EXIT_INTERRUPTED instead of a raw traceback. The
        # iter_stream helper below already catches Ctrl-C during
        # iteration; this closes the construction-call gap.
        print("[interrupted]", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

    def _print_delta(text: str) -> None:
        if not opts.json:
            print(text, end="", flush=True)

    result = iter_stream(stream, on_text=_print_delta)

    if result.error is not None:
        if not opts.json:
            print("", flush=True)
        if isinstance(result.error, KeyboardInterrupt):
            print("[interrupted]", file=sys.stderr)
            return EXIT_INTERRUPTED
        # cli_handle_error_debug prints the error and returns the right
        # exit code (re-raising in debug mode). Don't call print_error
        # separately — that double-prints.
        return cli_handle_error_debug(result.error, opts.debug)

    if not opts.json:
        print("", flush=True)
    elapsed = time.time() - t0
    final_chunk = result.final_chunk
    if opts.json:
        payload: dict[str, Any] = {
            "text": result.text,
            "model": model.split("/", 1)[-1] if "/" in model else model,
            "provider": model.split("/", 1)[0] if "/" in model else "",
            "finish_reason": final_chunk.finish_reason if final_chunk else None,
            "usage": final_chunk.usage if final_chunk else None,
            "stream": True,
        }
        if opts.show_timing:
            payload["elapsed_s"] = round(elapsed, 3)
        print(json.dumps(payload, indent=2))
    else:
        if opts.show_usage and final_chunk and final_chunk.usage:
            u = final_chunk.usage
            print(f"[usage: input={u.get('input_tokens')} output={u.get('output_tokens')}]", file=sys.stderr)
        if opts.show_timing:
            print(f"[elapsed: {elapsed:.2f}s]", file=sys.stderr)
    return EXIT_OK


def run_complete_non_stream(
    client: "LLMClient",
    opts: CompleteOptions,
    messages: list[Message],
    model: str,
    options: dict[str, Any],
    format_schema: ResponseSchema | None,
    t0: float,
) -> int:
    """Run the non-streaming path for _cmd_complete. Returns exit code."""
    try:
        resp = client.complete(
            messages, model=model, options=options,
            format_schema=format_schema,
            seed=opts.seed,
            retries=opts.retries,
        )
    except KeyboardInterrupt:
        # Ctrl-C during the (blocking) complete() call: map to
        # EXIT_INTERRUPTED instead of a raw traceback.
        print("[interrupted]", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    elapsed = time.time() - t0

    # Helpers return strings; print at the edge.
    if opts.json:
        print(render_json_response(resp))
    else:
        out, err = render_response(
            resp,
            show_usage=opts.show_usage,
            show_timing=opts.show_timing,
            elapsed_s=elapsed,
        )
        print(out)
        if err:
            print(err, file=sys.stderr)
    return EXIT_OK