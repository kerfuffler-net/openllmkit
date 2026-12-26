"""Shared stream consumer.

``consume_stream`` (the REPL) and ``run_complete_stream`` (the CLI)
are thin wrappers over one consume loop: a duplicated loop is an
invariant-critical drift magnet (a bug fix in one copy would have to
be re-applied by hand in the other).

``iter_stream`` is the single implementation. It yields each chunk to
an optional ``on_text`` callback (for live printing) and accumulates
the full text, the stream's tool calls, and the final chunk.
``KeyboardInterrupt`` is caught first
(preserved as-is for the caller to surface), then a broad
``Exception`` catch carries every other error -- the caller maps it
via ``cli_handle_error``. Returns a :class:`StreamResult` carrying
the error, so the caller
decides how to report it (REPL appends partial text to history; the
CLI returns an exit code). The underlying iterable is not closed
here: a generator's GeneratorExit on abandon IS its close path; a
plain iterator closes with its own scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from llmkit import StreamChunk, ToolCall


@dataclass
class StreamResult:
    """The outcome of a shared stream consumption.

    - ``text``: the full (or partial, on error) accumulated text.
    - ``final_chunk``: the last chunk carrying a ``finish_reason`` (may
      be None if the stream ended without one, or on a mid-stream
      error before the finish event).
    - ``error``: the exception that interrupted the stream, or None on
      a clean exit. A :class:`KeyboardInterrupt` is preserved as-is;
      other exceptions are carried so the caller can map them.
    - ``tool_calls``: the complete tool invocations the stream
      carried (never partial -- the provider layer buffers calls
      through the terminal event). Empty on text-only streams.
    """

    text: str
    final_chunk: "StreamChunk | None"
    error: BaseException | None
    tool_calls: list[ToolCall] = field(default_factory=list)


def iter_stream(
    stream: Iterable["StreamChunk"],
    *,
    on_text: "Callable[[str], None] | None" = None,
) -> "StreamResult":
    """Consume a streaming response, yielding text to ``on_text``.

    ``on_text`` is called once per non-empty text delta (for live
    printing). The full text, the stream's complete tool calls, and
    the final chunk are always returned
    in the :class:`StreamResult`. A draw fault or a chunk-processing
    fault (the stream's own faces) returns the partial state with
    ``error`` set; the caller decides how to respond. A callback
    failure is the caller's own error: it propagates bare.
    """
    parts: list[str] = []
    final_chunk = None
    error: BaseException | None = None
    tool_calls: list[ToolCall] = []
    # Three faces, one law: the STREAM's faces (iter(), the draw
    # next(), chunk processing) carry the stream contract -- a
    # provider crash, transport fault, malformed draw or chunk, or
    # a KeyboardInterrupt riding the iteration lands in
    # Result.error with the partial state; StopIteration is EOF
    # only at the draw, never a processing fault sneaking past.
    # The CALLBACK alone rides bare to iter_stream's own caller
    # (a caller-side fault -- a broken pipe from a closed stderr,
    # a bug in the callback -- must not report as a stream
    # failure). The underlying stream is not closed here (the
    # docstring law: a generator's GeneratorExit on abandon IS its
    # close path).
    try:
        it = iter(stream)
    except KeyboardInterrupt as e:
        # The abort rides the stream contract (same face as the draw
        # and processing arms below).
        return StreamResult(
            text="", final_chunk=None, error=e, tool_calls=[])
    except Exception as e:  # the iter face: the stream's own fault
        return StreamResult(
            text="", final_chunk=None, error=e, tool_calls=[])
    while True:
        try:
            chunk = next(it)
        except StopIteration:
            break
        except KeyboardInterrupt as e:
            error = e
            break
        except Exception as e:  # noqa: BLE001  (carried to the caller)
            error = e
            break
        try:
            if chunk.text:
                parts.append(chunk.text)
            tool_calls.extend(chunk.tool_calls)
            if chunk.finish_reason:
                final_chunk = chunk
        except KeyboardInterrupt as e:
            error = e
            break
        except Exception as e:  # noqa: BLE001  (carried to the caller)
            error = e
            break
        if chunk.text and on_text is not None:
            on_text(chunk.text)
    return StreamResult(
        text="".join(parts),
        final_chunk=final_chunk,
        error=error,
        tool_calls=tool_calls,
    )


__all__ = ["StreamResult", "iter_stream"]
