"""Output formatting: return strings, print at the edge.

These renderers return the rendered string(s); the CLI edge
(``_cmd_complete`` / ``_cmd_embed``) prints them. The REPL keeps its own
print-at-call-site behaviour (it's an interactive loop, not an edge),
but its usage/timing status lines come from the shared
``render_status_lines`` renderer here -- one home for the REPL's
status lines and the non-streaming complete/embed faces (the
streaming ``--stream`` face prints its own ``[usage: ...]`` /
``[elapsed: ...]`` lines and stays outside this contract).

The split into ``stdout`` / ``stderr`` strings preserves the existing
pipeline-composability contract: response text goes to stdout, status
lines (usage, timing, finish) go to stderr.
"""

from __future__ import annotations

import json
from typing import Any

from llmkit import ChatResponse

# Vector-table truncation: text preview cut and vector head items shown.
_TEXT_PREVIEW_CHARS = 37
_TEXT_PREVIEW_MAX = 40
_VECTOR_HEAD_ITEMS = 8


def render_status_lines(
    usage: dict[str, Any] | None,
    *,
    show_usage: bool,
    show_timing: bool,
    elapsed_s: float | None = None,
    indent: str = "  ",
) -> list[str]:
    """The usage/timing status lines, written once.

    The shared renderer for the CLI edge (render_response) and the
    REPL's stream/non-stream turn finalizers (cli_helpers/repl.py):
    both paths print the same `usage: input=X output=Y` and
    `timing: N.NNs` vocabulary. ``indent`` sets the leading spaces
    ("  " everywhere today; the parameter exists so the renderer owns
    its own vocabulary instead of each caller re-string-formatting).
    A usage line renders only when the usage dict carries at least
    one non-None token count.
    """
    lines: list[str] = []
    if show_usage and usage:
        in_t = usage.get("input_tokens")
        out_t = usage.get("output_tokens")
        if in_t is not None or out_t is not None:
            lines.append(f"{indent}usage: input={in_t} output={out_t}")
    if show_timing and elapsed_s is not None:
        lines.append(f"{indent}timing: {elapsed_s:.2f}s")
    return lines


def render_response(
    resp: ChatResponse,
    *,
    show_usage: bool = False,
    show_timing: bool = False,
    elapsed_s: float | None = None,
) -> tuple[str, str]:
    """Render a ChatResponse into ``(stdout, stderr)`` strings.

    Response text goes to the stdout string. Status lines (usage,
    timing, finish) go to the stderr string so the CLI is composable in
    pipelines. The caller prints each to the appropriate stream.
    """
    out = resp.text
    err_lines: list[str] = render_status_lines(
        resp.usage,
        show_usage=show_usage,
        show_timing=show_timing,
        elapsed_s=elapsed_s,
    )
    if resp.finish_reason:
        err_lines.append(f"  finish: {resp.finish_reason}")
    return out, "\n".join(err_lines)


def render_json_response(resp: ChatResponse) -> str:
    """Render a ChatResponse as a JSON string (for stdout).

    ``resp.raw`` is rendered with ``default=str`` so a provider that
    stores a non-JSON-serializable object there (bytes, a response
    object, a Pydantic model) does not crash ``--json`` mode with a
    ``TypeError`` -- it degrades to its ``str()`` representation
    instead.
    """
    payload = {
        "text": resp.text,
        "model": resp.model,
        "provider": resp.provider,
        "usage": resp.usage,
        "finish_reason": resp.finish_reason,
        "raw": resp.raw,
    }
    return json.dumps(payload, indent=2, default=str)


def render_vectors_table(
    texts: list[str], vectors: list[list[float]]
) -> str:
    """Render vectors as a compact human-readable table string. Long
    texts are truncated; only the head of each vector is shown.

    The zip is strict: a texts/vectors length mismatch raises
    instead of silently truncating the pairing.
    """
    lines: list[str] = []
    for text, vec in zip(texts, vectors, strict=True):
        text_repr = (
            text[:_TEXT_PREVIEW_CHARS] + "..."
            if len(text) > _TEXT_PREVIEW_MAX else text
        )
        head = vec[:_VECTOR_HEAD_ITEMS]
        lines.append(f"  {text_repr:40s}  dim={len(vec)}  head={head}")
    return "\n".join(lines)


__all__ = ["render_response", "render_json_response", "render_status_lines", "render_vectors_table"]
