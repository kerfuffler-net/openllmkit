"""The Ollama provider's wire-side tool-call law: the ``message`` ->
``ToolCall`` list extraction and the tool-argument normalizer.

A leaf module (no network I/O, no conversion dependencies): payload.py
and convert.py both import these helpers at module level, so neither
face depends on the other at load time.
"""

from __future__ import annotations

import json
import logging

from typing import Any

from llmkit.errors import LLMKitRequestError
from llmkit.types import ToolCall

_log = logging.getLogger(__name__)


def _normalize_tool_arguments(args: Any) -> dict[str, Any]:
    """The one tool-argument normalizer (streaming and non-streaming share it).

    Ollama sends a dict; older servers and OpenAI-compatible proxies send a JSON string.
    A dict passes through; None, an empty string and JSON null mean no arguments; any other
    parsed value (a scalar or list, falsy ones included) and any unparseable string is kept
    under ``_raw`` so the caller can see exactly what the server sent.
    """
    if args is None:
        return {}
    if isinstance(args, str):
        if not args.strip():
            return {}
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {"_raw": args}
        if args is None:
            return {}
    if isinstance(args, dict):
        return args
    return {"_raw": args}


def _extract_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    """The one ``message`` -> ``ToolCall`` list extraction (the
    wire-side law, this module).

    Shared by the non-streaming response converter
    (``convert._ollama_response_to_chat``) and the NDJSON stream-line
    parser (``payload._parse_stream_line``): the raw_tool_calls
    list-guard, the per-tc dict guard, argument normalization, and the
    ToolCall append, written once.

    ``tool_calls`` must be a list of tool-call dicts. A malformed
    shape (a single dict, a string, a scalar) is bad provider data
    -- degrade to an empty list rather than crashing on iteration
    (non-streaming) or the stream. The degrade is observable: one
    debug line per skipped entry names the shape.
    """
    raw_tool_calls = message.get("tool_calls")
    if not isinstance(raw_tool_calls, list):
        raw_tool_calls = []
    tool_calls: list[ToolCall] = []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            _log.debug(
                "skipped ollama tool call: entry is %s, not an object",
                type(tc).__name__,
            )
            continue
        func = tc.get("function")
        if not isinstance(func, dict):
            # Same degrade law as the non-dict tc above: skip, with
            # the shape named at debug so the degrade is observable.
            _log.debug(
                "skipped ollama tool call: 'function' is %s, not an "
                "object", type(func).__name__,
            )
            continue
        args = _normalize_tool_arguments(func.get("arguments"))
        _tc_name = func.get("name")
        if not _tc_name:
            # A missing/null name is wire-shaped garbage: degrade like
            # any malformed tool-call entry above. An absent ``id`` is
            # the wire's normal shape (the designed "" default); only
            # the name carries the degrade.
            _log.debug(
                "skipped ollama tool call: 'function' carries no name")
            continue
        try:
            tool_calls.append(
                ToolCall(id=tc.get("id") or "", name=_tc_name, arguments=args))
        except LLMKitRequestError as e:
            # The typed tool-call gate refused the entry (a wire
            # shape the builder's own guards let through): degrade
            # like every malformed tool-call entry above -- skip,
            # never crash the iteration.
            _log.debug("skipped ollama tool call: %s", e)
            continue
    return tool_calls
