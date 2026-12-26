"""Generic streaming wire-format pump.

The one home for the shared streaming plumbing: wire-frame tokenization
for the two wire formats llmkit speaks, and the sync/async line-source
wrappers around them. Per-provider accumulation semantics are NOT here
-- the wire semantics genuinely differ per provider (OpenAI tool-call
accumulation by ``[i].index`` + ``[DONE]``; Anthropic content-block
start/delta/stop; Ollama snapshot + ``done``), so we share the PUMP
(framing + line iteration), not the accumulation. Each provider keeps
its own step function and state ctor.

Two wire formats:

- **SSE** (Server-Sent Events): ``event:`` / ``data:`` frames, blank-line
  delimited, ``[DONE]`` sentinel (the framing yields typed
  ``SSEEvent`` objects; ``[DONE]`` is an observable ``kind=DONE`` event).
  Used by OpenAI, Anthropic, Gemini.
- **NDJSON** (newline-delimited JSON): one JSON object per line. Used by
  Ollama.

There is a single source of truth for the SSE framing: this module.
The framing yields typed
:class:`SSEEvent` objects.

Line primitives (``resp.iter_lines()`` sync / ``resp.aiter_lines()``
async) stay per-path -- a sync generator cannot consume an async iterator,
so the sync and async shells each iterate their own source. The bounded
byte-to-line rules (the BOM strip, the terminator scan, both ceilings, the
bare-CR tail face) live in ONE home, :class:`_BoundedLineStepper`: the
shells hold only their source iteration and feed chunks through it, so a
rule lands once and both faces obey. A real ``httpx.Response``
carries its wire as bytes through ``iter_bytes()`` / ``aiter_bytes()``:
the stepper is its line source, with each line capped at
``_MAX_LINE_BYTES``; a non-Response
double (a spec'd line-only test double) rides the line primitive it
provides -- through the same bounds (the per-line byte cap + the
head BOM strip; the byte-splitting rules have no face on a
pre-split source).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, AsyncIterable, Callable, Generator, Iterable

import httpx

from llmkit.errors import LLMKitMalformedResponseError

# The SSE data buffer's character ceiling: a hostile or broken
# endpoint that streams ``data:`` lines without a dispatching blank
# line would otherwise grow the buffer without bound. The count reads
# the per-line parts, so a frame of many tiny lines can dispatch a
# payload a little past this once the ``\n`` separators ride the join
# (bounded slack); the unbounded-growth defect is what this kills.
_MAX_SSE_PAYLOAD_CHARS = 1_000_000
# The entries bound rides beside the char cap: an empty ``data:``
# payload adds zero chars, so the char guard alone would let a flood
# of spec-legal empty lines grow the buffer one entry per line.
_MAX_SSE_PAYLOAD_LINES = 100_000

# One wire line is capped at this ceiling, whatever the chunk faces
# look like: a line over the ceiling is refused typed
# (LLMKitMalformedResponseError), before its content is yielded. The
# framing caps above bind the MULTI-LINE data buffer; this one binds
# the single line.
_MAX_LINE_BYTES = 1_000_000
#: A leading UTF-8 BOM is spec-legal on a stream and is not part of
#: the first field name; the splitter strips it once at the head.
_WIRE_BOM = b"\xef\xbb\xbf"


def _decode_wire_line(line: bytes, provider_key: str) -> str:
    """Decode one split wire line: a non-UTF-8 line is a malformed
    chunk, typed."""
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError as e:
        raise LLMKitMalformedResponseError(
            provider_key, 200, f"stream line is not valid UTF-8: {e}"
        ) from e


def _split_wire_line(
    buf: bytearray, start: int = 0,
) -> tuple[int, int, int]:
    """Return ``(end_i, next_i, resume_i)`` for the first line whose
    end lives at or after ``start`` in the buffer, or
    ``(-1, -1, resume_i)`` when no line is complete yet --
    ``resume_i`` names where the next scan may start, so the caller
    never re-scans bytes already found terminator-free. A line ends
    at CRLF, LF, or CR (the SSE-spec terminator set, byte-exact); a
    CR at the buffer's tail is not complete yet -- a following byte
    may complete a CRLF -- so the scan resumes AT that CR, and a
    scan that reaches the end clean resumes at the last byte (it may
    yet open a CRLF with the next chunk's first byte)."""
    n = len(buf)
    for i in range(start, n):
        b = buf[i]
        if b == 0x0A:  # LF
            return i, i + 1, -1
        if b == 0x0D:  # CR
            if i + 1 == n:
                return -1, -1, i  # possibly a CRLF half; resume at the CR
            if buf[i + 1] == 0x0A:
                return i, i + 2, -1  # CRLF
            return i, i + 1, -1  # bare CR
    # Nothing examined carries a terminator: resume at the last byte
    # (never behind the scan front), or at ``start`` when the scan is
    # already past the end (the next chunk's bytes extend buf there).
    return -1, -1, start if start >= n - 1 else n - 1


class _BoundedLineStepper:
    """The ONE home for the bounded byte-to-line rules: the BOM strip,
    the SSE-spec terminator scan, the per-line byte cap, the post-scan
    payload bound, and the bare-CR tail face. The sync and async shells
    hold only their source iteration and feed chunks through
    :meth:`step` -- a rule here lands once, and both faces obey it."""

    def __init__(self, provider_key: str) -> None:
        self._provider_key = provider_key
        self._buf = bytearray()
        self._head = True
        # The scan cursor: the first buffer index the next step() may
        # examine. Bytes before it carry no terminator, so a chunked
        # stream scans its retained tail ONCE (a re-scan from zero on
        # every chunk would be quadratic in the unterminated tail).
        self._scan = 0

    def step(self, chunk: bytes) -> Generator[str, None, None]:
        """Absorb one network chunk; yield every completed line."""
        buf = self._buf
        buf.extend(chunk)
        if self._head and len(buf) >= 3:
            if buf.startswith(_WIRE_BOM):
                del buf[:3]
                # The strip shifts every absolute position: the stored
                # cursor shifts with it (a BOM split across chunks is
                # the only delayed-strip face).
                self._scan = max(self._scan - 3, 0)
            self._head = False
        # Two coordinates: the scan cursor only bounds re-examination
        # of the retained prefix; the LINE starts at 0 -- the retained
        # tail is the current partial line, so a line completing across
        # chunks yields its whole span, and an empty-line dispatch
        # separator (a terminator at the line's own start) is preserved.
        scan = self._scan
        line_start = 0
        while True:
            end, nxt, resume = _split_wire_line(buf, scan)
            if end < 0:
                self._scan = resume
                break
            if end - line_start > _MAX_LINE_BYTES:
                raise LLMKitMalformedResponseError(
                    self._provider_key, None,
                    f"stream line exceeds the byte cap ({_MAX_LINE_BYTES})",
                )
            yield _decode_wire_line(
                bytes(buf[line_start:end]), self._provider_key)
            line_start = nxt
            scan = nxt
        del buf[:line_start]
        self._scan = max(self._scan - line_start, 0)
        if len(buf) > _MAX_LINE_BYTES:
            raise LLMKitMalformedResponseError(
                self._provider_key, None,
                f"stream line exceeds the byte cap ({_MAX_LINE_BYTES})",
            )

    def final(self) -> Generator[str, None, None]:
        """Absorb stream end: the tail face -- a bare CR at stream end
        is a complete CR terminator (the head-wait heuristic only
        applies while bytes can still arrive mid-stream)."""
        buf = self._buf
        if buf:
            if buf[-1] == 0x0D:
                yield _decode_wire_line(bytes(buf[:-1]), self._provider_key)
            else:
                yield _decode_wire_line(bytes(buf), self._provider_key)


def _iter_bounded_lines(
    resp: httpx.Response, provider_key: str,
) -> Generator[str, None, None]:
    """Sync shell: iterate ``resp.iter_bytes()`` through the shared
    bounded-line stepper (the shell holds no rules of its own)."""
    stepper = _BoundedLineStepper(provider_key)
    for chunk in resp.iter_bytes():
        yield from stepper.step(chunk)
    yield from stepper.final()


async def _aiter_bounded_lines(
    resp: httpx.Response, provider_key: str,
) -> AsyncGenerator[str, None]:
    """Async shell: the twin spelling (``async for`` over
    ``resp.aiter_bytes()``); every rule lives in the shared stepper."""
    stepper = _BoundedLineStepper(provider_key)
    async for chunk in resp.aiter_bytes():
        for line in stepper.step(chunk):
            yield line
    for line in stepper.final():
        yield line


def _cap_wire_line(line: Any, provider_key: str) -> Any:
    """The line-only path's per-line byte cap: one rule home; the
    typed refusal faces the stepper's own."""
    if len(line.encode("utf-8", "surrogatepass")) > _MAX_LINE_BYTES:
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"stream line exceeds the byte cap ({_MAX_LINE_BYTES})",
        )
    return line


def _shelled_lines(
    lines: Iterable[Any], provider_key: str,
) -> Generator[str, None, None]:
    """Line-only doubles ride the same bounds as the byte path: the
    head BOM strip and the per-line byte cap (the byte-splitting
    rules have no face here -- the source arrives pre-split;
    the sync and async shells hold only their source iteration)."""
    head = True
    for line in lines:
        if head:
            if isinstance(line, bytes) and line.startswith(_WIRE_BOM):
                line = line[len(_WIRE_BOM):]
            elif isinstance(line, str) and line.startswith("\ufeff"):
                line = line[1:]
            head = False
        yield _cap_wire_line(line, provider_key)


async def _ashelled_lines(
    lines: AsyncIterable[Any], provider_key: str,
) -> AsyncGenerator[str, None]:
    """Async twin spelling (the sync and async shells hold only their
    source iteration; the cap rule lives once, in _cap_wire_line)."""
    head = True
    async for line in lines:
        if head:
            if isinstance(line, bytes) and line.startswith(_WIRE_BOM):
                line = line[len(_WIRE_BOM):]
            elif isinstance(line, str) and line.startswith("\ufeff"):
                line = line[1:]
            head = False
        yield _cap_wire_line(line, provider_key)


# -- SSE framing -----------------------------------------------------------

class SSEKind(Enum):
    """What kind of framed SSE event this is."""

    #: A ``data:`` frame carrying a JSON payload.
    DATA = "data"
    #: OpenAI's literal ``data: [DONE]`` stream terminator -- an
    #: OBSERVABLE event, not a swallowed None.
    DONE = "done"


@dataclass(frozen=True)
class SSEEvent:
    """One framed SSE event from the wire (frozen, typed).

    ``kind=DATA`` carries the JSON-decoded ``data`` payload and the
    wire ``event_type`` name (data without an ``event:`` line
    defaults to ``message`` at parse time). ``kind=DONE`` is the
    ``[DONE]`` terminator: ``data`` is ``None``. Consumers that end
    their streams on provider-native terminators (``message_stop``
    / ``finishReason``) treat it as a no-op; truncation markers can
    now observe it.
    """

    kind: SSEKind
    event_type: str
    data: dict[str, Any] | None


@dataclass
class SSEState:
    """Mutable per-stream framing state (a typed object).

    Lives next to :func:`_process_sse_line` so the sync/async
    wrappers initialize their per-call state identically.
    """

    current_event: str | None = None
    data_buf: list[str] = field(default_factory=list)
    data_buf_chars: int = 0  # running payload total; O(1) on append
    data_buf_entries: int = 0  # line-count bound: empty lines add zero chars


def _process_sse_line(
    state: SSEState,
    raw_line: str,
    provider_key: str,
) -> Generator[SSEEvent, None, None]:
    """One step of the SSE state machine.

    Mutates ``state`` in place: ``state.current_event`` tracks
    the most recent ``event:`` type, ``state.data_buf`` is the
    list of accumulated ``data:`` payload fragments since the last
    blank line. On a blank line, parses the accumulated data via
    :func:`_parse_sse_event` and yields the resulting event.

    The shared piece is deliberately the line-processing step
    rather than the whole loop -- a sync generator cannot consume
    an async line iterator (``resp.aiter_lines()``), so the
    sync/async wrappers each iterate their own line primitive and
    call this function on each line.

    Args:
        state: The mutable :class:`SSEState` for this stream; the
            caller owns it, we mutate it.
        raw_line: One line from the SSE wire.
        provider_key: Provider key for error messages.

    Yields:
        :class:`SSEEvent` objects for each complete event
        triggered by this line. Most lines produce zero yields; a
        blank line with accumulated data produces one yield (a
        ``[DONE]`` frame produces a ``kind=DONE`` event).
    """
    if raw_line == "":
        # End of current event. Per the SSE spec, data without an
        # event defaults to "message".
        # This is a deliberate spec deviation. Per SSE
        # spec, an event should be dispatched on a blank line
        # even when the data buffer is empty (e.g. an ``event:
        # ping`` with no ``data:`` line). Current providers
        # always send a data line, so dropping empty-data events
        # is safe in practice; documenting the deviation here so
        # a future provider that uses ping events can find it.
        if state.data_buf:
            ev = _parse_sse_event(
                state.current_event, state.data_buf, provider_key,
            )
            if ev is not None:
                yield ev
        state.current_event = None
        state.data_buf = []
        state.data_buf_chars = 0
        state.data_buf_entries = 0
        return
    # Per the SSE spec, the single space after the colon is OPTIONAL and
    # stripped when present: ``data:{...}`` and ``data: {...}`` are the
    # same field with value ``{...}``. Strip the field prefix, then
    # one optional space.
    if raw_line.startswith("event:"):
        value = raw_line[len("event:"):]
        if value.startswith(" "):
            value = value[1:]
        state.current_event = value
    elif raw_line.startswith("data:"):
        value = raw_line[len("data:"):]
        if value.startswith(" "):
            value = value[1:]
        state.data_buf.append(value)
        state.data_buf_chars += len(value)
        state.data_buf_entries += 1
        # The entries gate rides beside the char gate: an empty
        # ``data:`` payload adds zero chars, so a flood of spec-legal
        # empty lines would grow the buffer one entry per line
        # without the char gate ever firing. Either bound refuses
        # typed before the next dispatch.
        if (state.data_buf_chars > _MAX_SSE_PAYLOAD_CHARS
                or state.data_buf_entries > _MAX_SSE_PAYLOAD_LINES):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                f"SSE event data exceeds the payload cap "
                f"({_MAX_SSE_PAYLOAD_CHARS} chars or "
                f"{_MAX_SSE_PAYLOAD_LINES} entries) before a "
                "dispatching blank line (unbounded payload)",
            )
    # Other lines (``:`` comments, ``id:``, ``retry:``)
    # are ignored; we only need ``event:`` and ``data:``.

def _flush_final_event(
    state: SSEState, provider_key: str,
) -> Generator[SSEEvent, None, None]:
    """Flush any remaining buffered data as a final SSE event.

    Called after the line iterator is exhausted, in case the server
    ended the stream without a trailing blank line. Shared by
    :func:`iter_sse_lines` and :func:`aiter_sse_lines` to avoid
    duplicating the flush logic.

    Yields zero or one :class:`SSEEvent`.
    """
    if state.data_buf:
        ev = _parse_sse_event(
            state.current_event, state.data_buf, provider_key,
        )
        if ev is not None:
            yield ev

def iter_sse_lines(
    resp: httpx.Response,
    *,
    provider_key: str = "unknown",
) -> Generator[SSEEvent, None, None]:
    """Iterate over SSE events in an httpx streaming response.

    Yields :class:`SSEEvent` objects. Handles the SSE wire format:
    ``event: foo`` lines set the event type, ``data: {...}`` lines
    accumulate JSON, a blank line dispatches the event, and a
    ``data: [DONE]`` frame dispatches a ``kind=DONE`` terminator
    event: observable, not swallowed.

    Thin wrapper over :func:`_process_sse_line`. Owns
    the per-call :class:`SSEState` and iterates ``resp.iter_lines()``.

    Args:
        resp: An open ``httpx.Response`` with a streaming body.
        provider_key: Provider key for error messages.

    Yields:
        :class:`SSEEvent` objects (DATA frames carry the decoded
        payload; ``[DONE]`` arrives as ``kind=DONE``).
    """
    state = SSEState()
    if isinstance(resp, httpx.Response):
        raw_lines = _iter_bounded_lines(resp, provider_key)
    else:
        # A spec'd line-only double: the same bounds ride its lines.
        raw_lines = _shelled_lines(resp.iter_lines(), provider_key)
    for raw_line in raw_lines:
        for event in _process_sse_line(state, raw_line, provider_key):
            yield event

    # Flush any final event if the stream ended without a trailing
    # blank line (some servers omit it).
    yield from _flush_final_event(state, provider_key)

async def aiter_sse_lines(
    resp: httpx.Response,
    *,
    provider_key: str = "unknown",
) -> AsyncGenerator[SSEEvent, None]:
    """Async version of :func:`iter_sse_lines`.

    Uses ``resp.aiter_lines()`` instead of ``resp.iter_lines()``.

    Thin wrapper over :func:`_process_sse_line`. Owns
    the per-call :class:`SSEState` and iterates ``resp.aiter_lines()``
    with ``async for``. The shared piece is the per-line
    processing step -- the loop itself differs because sync and
    async line primitives are not interchangeable.

    Args:
        resp: An open ``httpx.Response`` with a streaming body.
        provider_key: Provider key for error messages.

    Yields:
        :class:`SSEEvent` objects (DATA frames carry the decoded
        payload; ``[DONE]`` arrives as ``kind=DONE``).
    """
    state = SSEState()
    if isinstance(resp, httpx.Response):
        raw_lines = _aiter_bounded_lines(resp, provider_key)
    else:
        raw_lines = _ashelled_lines(resp.aiter_lines(), provider_key)
    async for raw_line in raw_lines:
        for event in _process_sse_line(state, raw_line, provider_key):
            yield event

    # Flush any final event if the stream ended without a trailing
    # blank line (some servers omit it).
    # The sync twin spells this `yield from _flush_final_event(...)`;
    # async generators have no `async yield from` (SyntaxError), so
    # the for/yield spelling is structural, not drift.
    for event in _flush_final_event(state, provider_key):
        yield event

def _parse_sse_event(
    current_event: str | None,
    data_buf: list[str],
    provider_key: str = "unknown",
) -> SSEEvent | None:
    """Parse a complete SSE event from accumulated lines.

    Called when a blank line is encountered in the SSE stream,
    signalling the end of an event.  Returns the typed
    :class:`SSEEvent`: DATA carrying the JSON-decoded ``data:``
    payload, or the observable ``kind=DONE`` terminator for
    OpenAI's literal non-JSON ``data: [DONE]`` frame --
    a first-class event, not a swallowed ``None`` -- consumers
    that end on provider-native terminators ignore it; truncation
    markers can observe it).  Returns ``None`` when there is
    nothing to dispatch (empty or whitespace-only buffer).  Raises ``LLMKitMalformedResponseError``
    on JSON decode failure.

    Per the SSE spec, ``data:`` lines that arrive without a preceding
    ``event:`` line default to event type "message".
    """
    if current_event is None and not data_buf:
        return None
    if current_event is None:
        # SSE spec: data without event defaults to "message".
        current_event = "message"
    data_str = "\n".join(data_buf)
    if not data_str.strip():
        # A whitespace-only data buffer is the SSE spec's empty-data
        # event face (same deviation the blank-line drop documents:
        # current providers never send ping events) -- nothing to
        # dispatch, not a malformed chunk.
        return None
    if data_str.strip() == "[DONE]":
        return SSEEvent(kind=SSEKind.DONE, event_type=current_event, data=None)
    try:
        data = json.loads(data_str)
    except (json.JSONDecodeError, RecursionError) as e:
        # A malformed 200 chunk rides the typed malformed-response
        # class (retryable); RecursionError covers a pathological
        # deeply-nested data line -- the same malformed face
        # _response_body types.
        raise LLMKitMalformedResponseError(
            provider_key,
            200,
            f"Malformed JSON in stream: {e}; data: {data_str!r}",
        ) from e
    if not isinstance(data, dict):
        # The declared SSEEvent contract: a DATA frame carries an
        # object payload; a valid-JSON scalar or list frame is wire
        # garbage, and consuming it as dict access crashes downstream.
        raise LLMKitMalformedResponseError(
            provider_key,
            200,
            f"SSE data frame is {type(data).__name__}, "
            f"not a JSON object; data: {data_str!r}",
        )
    return SSEEvent(kind=SSEKind.DATA, event_type=current_event, data=data)

# -- NDJSON framing (Ollama) --------------------------------------------

def iter_ndjson_lines(
    resp: httpx.Response,
    *,
    provider_key: str = "unknown",
) -> Generator[str, None, None]:
    """Iterate non-empty NDJSON frames in an httpx streaming response.

    NDJSON framing is the identity on the wire: one JSON object per
    line, no ``data:`` prefix, no event type, no blank-line delimiter.
    The provider's step function (Ollama's ``_parse_stream_line``) does
    the JSON decode and the semantic extraction; this wrapper only owns
    the sync line primitive and skips blank lines.

    Args:
        resp: An open ``httpx.Response`` with a streaming body.
        provider_key: Provider key for error messages (unused on the
            happy path; present so the SSE and NDJSON wrappers share a
            uniform call shape for the pump adapters).

    Yields:
        Non-empty raw line strings (each is one JSON object on the wire).
    """
    if isinstance(resp, httpx.Response):
        raw_lines = _iter_bounded_lines(resp, provider_key)
    else:
        # A spec'd line-only double: the same bounds ride its lines.
        raw_lines = _shelled_lines(resp.iter_lines(), provider_key)
    for line in raw_lines:
        if line:
            yield line


async def aiter_ndjson_lines(
    resp: httpx.Response,
    *,
    provider_key: str = "unknown",
) -> AsyncGenerator[str, None]:
    """Async version of :func:`iter_ndjson_lines`.

    Uses ``resp.aiter_lines()``. Same uniform call shape as the SSE
    wrappers so the pump adapters can treat both wire formats alike.
    """
    if isinstance(resp, httpx.Response):
        raw_lines = _aiter_bounded_lines(resp, provider_key)
    else:
        raw_lines = _ashelled_lines(resp.aiter_lines(), provider_key)
    async for line in raw_lines:
        if line:
            yield line


# -- generic pump combinator --------------------------------------------


def pump(
    events: Iterable[Any],
    step_fn: Callable[[Any], Iterable[Any]],
    *,
    stop_after: Callable[[], bool] | None = None,
) -> Generator[Any, None, None]:
    """Drive a provider step function over a sync wire-event sequence.

    The pump is the shared loop -- we share the pump, not the
    accumulation. ``events`` is a sync wire iterator -- ``resp.iter_lines()``
    (raw lines, for OpenAI/Ollama) or :func:`iter_sse_lines` / :
    func:`iter_ndjson_lines` (framed events). ``step_fn`` takes ONE wire
    event and returns an iterable of :class:`StreamChunk` objects; it is
    where the provider's per-event semantics live.

    The pump is wire-format-agnostic: it does not know whether the event
    is a raw line or a framed :class:`SSEEvent` object -- the step
    function interprets it.

    ``stop_after`` is an optional no-arg predicate called after each event's
    chunks are yielded; when it returns ``True`` the pump stops early (the
    provider's terminal condition -- ``clean_exit`` / ``is_done`` /
    ``is_message_stop`` -- is provider-specific, so the pump stays agnostic
    and the provider supplies the check).

    Args:
        events: Sync wire-event iterator.
        step_fn: ``Callable[[event], Iterable[StreamChunk]]``.
        stop_after: Optional early-stop predicate (see above).

    Yields:
        The :class:`StreamChunk` objects produced by ``step_fn``.
    """
    for event in events:
        yield from step_fn(event)
        if stop_after is not None and stop_after():
            return


async def apump(
    events: AsyncIterable[Any],
    step_fn: Callable[[Any], Iterable[Any]],
    *,
    stop_after: Callable[[], bool] | None = None,
) -> AsyncGenerator[Any, None]:
    """Async version of :func:`pump`.

    ``events`` is an async wire-event iterator (``resp.aiter_lines()`` or
    :func:`aiter_sse_lines` / :func:`aiter_ndjson_lines`). ``step_fn`` is
    the same sync per-event function -- the sync/async split is the line
    primitive, not the step function, which is pure Python and shared
    verbatim between the twins. ``stop_after`` is the early-stop predicate
    (see :func:`pump`).
    """
    async for event in events:
        for chunk in step_fn(event):
            yield chunk
        if stop_after is not None and stop_after():
            return
