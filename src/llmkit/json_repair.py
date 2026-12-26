"""The JSON salvage ladder -- one central home for repairing broken model JSON.

Broken JSON is a MODEL property, so the
mechanism lives here; consumers keep the POLICY (envelope shape gates, record stamping,
re-prompt wording, any salvage-fraction guard).

THE LAW: EXTRACT or DETERMINISTICALLY COMPLETE, never guess. Every repair is
content-preserving (zero content bytes changed), the rungs compose, every fired rung is
named in the receipt (never a silent fix), and ambiguity refuses (``None``).

Zero dependencies beyond ``json`` and ``re``. ``repair_json`` is dict-only: the door
accepts a JSON object, never a bare array or scalar.
"""
from __future__ import annotations

import json
import re as _re
from typing import Any

__all__ = [
    "strip_fence",
    "decode_first_object",
    "salvage_object",
    "repair_json",
    "diagnose_json",
]

# The leading-prose prefix returned by salvage_object is bounded to this many
# chars (the skipped-prefix receipt should stay readable, never multi-KB).
_MAX_SALVAGE_PREFIX_CHARS = 80


def strip_fence(text: str) -> str:
    """Strip a leading markdown code fence (and its closing fence) around JSON.

    A fenced-but-valid response parses clean once stripped. Text that does not START
    with a fence (or has no closing newline after the opener) is returned unchanged.
    """
    stripped = text
    st = stripped.lstrip()
    if st.startswith("```"):
        first_nl = st.find("\n")
        if first_nl != -1:
            inner = st[first_nl + 1:]
            if inner.rstrip().endswith("```"):
                inner = inner.rstrip()[:-3]
            stripped = inner.strip()
    return stripped


def decode_first_object(stripped: str) -> dict[str, Any]:
    """Decode the FIRST JSON value and require it to be an object.

    Trailing junk after the first value (a model's own chat-template tokens) is
    tolerated. Raises ``json.JSONDecodeError`` / ``ValueError`` when nothing clean leads.
    """
    parsed, _end = json.JSONDecoder().raw_decode(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("response must be a JSON object")
    return parsed


def salvage_object(stripped: str) -> tuple[dict[str, Any], str] | None:
    """The EXTRACT rung: clean JSON after leading prose.

    Finds the first ``{`` (past position 0) and decodes from there -- no syntax repair,
    no guessing. Returns ``(object, skipped_prefix)`` (prefix bounded to
    ``_MAX_SALVAGE_PREFIX_CHARS``) or ``None``. A leading ``{`` is the clean path, not salvage.
    """
    pos = stripped.find("{")
    if pos > 0:
        try:
            # One decode-and-verify home: decode_first_object raises
            # ValueError ("response must be a JSON object") for a non-dict
            # first value, landing in the same refuse-None below that the
            # old inline isinstance check fell through to.
            cand = decode_first_object(stripped[pos:])
            return cand, stripped[:pos][:_MAX_SALVAGE_PREFIX_CHARS]
        except (json.JSONDecodeError, ValueError, RecursionError):
            # Deep nesting lands here too: the refuse-None face.
            pass
    return None


# --------------------------------------------------------------- repair rungs

def _eof_inside_string(text: str) -> bool:
    """The truncation oracle: text that ends while a string is open is CUT OFF."""
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
    return in_str


def _fix_control_chars(text: str) -> str:
    """RUNG control_chars: escape a raw control character INSIDE a string.

    It has exactly one legal meaning (\\n, \\r, \\t, \\u00XX). Outside strings control
    characters are legal whitespace and never touched.
    """
    out: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
            elif ch == "\\":
                esc = True
                out.append(ch)
            elif ch == '"':
                in_str = False
                out.append(ch)
            elif ord(ch) < 0x20:
                out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(ch)
                           or "\\u%04x" % ord(ch))
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


_PROP_LOOKAHEAD = _re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*":')


def _fix_prop_quote(text: str) -> str:
    """RUNG prop_quote: an identifier followed by ``":`` after ``{`` or ``,`` OUTSIDE any
    string is a property name missing its opening quote -- exactly one legal repair.

    The quote inserts at the IDENTIFIER START (never right after the separator byte, which
    would produce a space-prefixed key on ``}, evidence":``). String-aware.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = esc = False
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch in "{,":
            m = _PROP_LOOKAHEAD.match(text, i + 1)
            if m is not None:
                out.append(ch + text[i + 1:m.start(1)] + '"' + text[m.start(1):m.end()])
                i = m.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _fix_inner_quote(text: str) -> str:
    """RUNG inner_quote: a ``"`` inside a string whose next non-whitespace char is not a
    legal delimiter (``, } ] :``) was CONTENT -- escape it and stay in the string.

    Never fires on legal JSON; where it misjudges, the try-parse gate refuses the result.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = esc = False
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
                out.append(ch)
                i += 1
                continue
            if ch == "\\":
                esc = True
                out.append(ch)
                i += 1
                continue
            if ch == '"':
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j >= n or text[j] in ",}]:":
                    in_str = False
                    out.append(ch)
                    i += 1
                    continue
                out.append('\\"')
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
        out.append(ch)
        i += 1
    return "".join(out)


def _fix_close_brackets(text: str) -> str:
    """RUNG close_brackets: append exactly the missing closers at EOF.

    Only when every string is closed (dangling depth outside any string). An EOF inside a
    string is TRUNCATION -- ambiguous, never repaired.
    """
    stack: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if stack:
                    # A closer only eats ITS OWN opener: mismatched
                    # closers refuse the pop, so one stray bracket
                    # never desyncs the stack the repair appends from.
                    if (ch == "}") == (stack[-1] == "{"):
                        stack.pop()
    if in_str or not stack:
        return text
    return text + "".join("}" if c == "{" else "]" for c in reversed(stack))


def _fix_comments(text: str) -> str:
    """RUNG comments: remove ``// ...`` (to end of line) and ``/* ... */`` OUTSIDE any string.

    JSON has no comments, so a comment carries no data: removing it changes zero content bytes.
    String-aware for both quote kinds (``http://x`` inside a string survives). An unterminated
    block comment refuses (text returned unchanged).
    """
    out: list[str] = []
    i = 0
    n = len(text)
    quote = ""
    esc = False
    while i < n:
        ch = text[i]
        if quote:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j  # the newline itself stays
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j == -1:
                return text
            out.append(" ")
            i = j + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _fix_single_quotes(text: str) -> str:
    """RUNG single_quotes: a ``'`` OUTSIDE a double-quoted string can only open a single-quoted
    string (JSON has no other use for it) -- re-quote it with ``"``.

    Inside it, ``\\'`` becomes ``'`` and a bare ``"`` is escaped; every other escape is kept as written.
    An unescaped apostrophe inside the content ends the string early and leaves an unterminated
    one, which refuses (text returned unchanged) -- never a guess about where the string ends.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_dq = esc = False
    while i < n:
        ch = text[i]
        if in_dq:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == '"':
            in_dq = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            buf = ['"']
            j = i + 1
            closed = False
            while j < n:
                c = text[j]
                if c == "\\" and j + 1 < n:
                    nxt = text[j + 1]
                    buf.append("'" if nxt == "'" else c + nxt)
                    j += 2
                    continue
                if c == "'":
                    closed = True
                    break
                buf.append('\\"' if c == '"' else c)
                j += 1
            if not closed:
                return text
            buf.append('"')
            out.append("".join(buf))
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


_IDENT = _re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}


def _fix_py_literals(text: str) -> str:
    """RUNG py_literals: the whole words ``True`` / ``False`` / ``None`` OUTSIDE any string are the
    Python spellings of ``true`` / ``false`` / ``null`` -- one legal reading. A longer identifier
    (``Nonesuch``) is never touched.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = esc = False
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        m = _IDENT.match(text, i) if (ch.isalpha() or ch == "_") else None
        if m is not None:
            out.append(_PY_LITERALS.get(m.group(0), m.group(0)))
            i = m.end()
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _fix_trailing_comma(text: str) -> str:
    """RUNG trailing_comma: a ``,`` OUTSIDE any string whose next non-whitespace character closes
    the container (``}`` or ``]``) is dropped -- it separates nothing. Any other comma (double,
    leading) is left alone and the result refuses.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = esc = False
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)

def _parses_dict(s: str) -> dict[str, Any] | None:
    try:
        obj = decode_first_object(s)
    except (json.JSONDecodeError, ValueError, RecursionError):
        # Deep nesting is a refuse-None face, never a crash: this
        # read is the try-parse rung's probe, not the boundary.
        # decode_first_object is the composition door's own decoder:
        # its trailing-junk tolerance matches the clean path's, so
        # trailing prose can never push a clean object into the
        # ladder.
        return None
    return obj

def repair_json(text: str) -> tuple[dict[str, Any], list[str]] | None:
    """THE COMPOSITION DOOR: try-parse, then the rungs in order, re-parsing
    after each; finally the trailing-prose retry.

    Clean input returns ``(obj, [])`` (the rungs never fire on valid JSON).
    When leading prose precedes the first ``{``, the tail stage re-runs the
    whole ladder from there (recorded as ``salvage_object`` plus the
    re-fired rungs) -- ONE composition home, no caller-side fifth rung.
    Returns ``None`` when the candidate is still unparseable (ambiguity
    refuses -- never a guess).
    """
    obj = _parses_dict(text)
    if obj is not None:
        return obj, []
    rungs: list[str] = []
    candidate = text
    for name, fix in (
            ("comments", _fix_comments),
            ("single_quotes", _fix_single_quotes),
            ("control_chars", _fix_control_chars),
            ("prop_quote", _fix_prop_quote),
            ("inner_quote", _fix_inner_quote),
            ("py_literals", _fix_py_literals),
            ("close_brackets", _fix_close_brackets),
            ("trailing_comma", _fix_trailing_comma)):
        fixed = fix(candidate)
        if fixed != candidate:
            rungs.append(name)
            candidate = fixed
            obj = _parses_dict(candidate)
            if obj is not None:
                return obj, rungs
    # The trailing-prose retry: leading junk before the first ``{``
    # is a salvage class, and the object behind it may still need the
    # rungs -- re-run the whole ladder from the first brace (the
    # slice starts with ``{`` so the retry cannot recurse further).
    pos = text.find("{")
    if pos > 0:
        retried = repair_json(text[pos:])
        if retried is not None:
            return retried[0], ["salvage_object"] + retried[1]
    return None


def diagnose_json(text: str, err: Exception) -> str:
    """A named diagnosis for a re-prompt: the class, the offending region, the cure.

    Never a blind 'not valid JSON'. The leading space is deliberate (the string is
    appended to a consumer's own message).
    """
    pos = getattr(err, "pos", None)
    region = ""
    if pos is not None and isinstance(pos, int):
        region = " near: " + repr(text[max(0, pos - 25):pos + 25])
    # A missing property quote leaves an ODD quote count, so the cut-off oracle would claim it
    # first; the parser's own error is the earlier, truer fact.
    if "Expecting property name" in str(err):
        return " A property name is missing its opening double quote" + region + "."
    if _eof_inside_string(text):
        return (" Your JSON appears CUT OFF mid-string" + region
                + " -- split large payloads into smaller calls.")
    if "control character" in str(err):
        return (" A raw newline/tab inside a string must be escaped (\\n, \\t)"
                + region + ".")
    if pos is not None and isinstance(pos, int) and pos >= len(text.rstrip()):
        return (" Your JSON is missing closing bracket(s) at the end" + region
                + " -- close every brace.")
    return (" Near position " + str(pos) + region
            if pos is not None else " (no position)")
