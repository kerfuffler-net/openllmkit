"""Regression pins for M19: StreamChunk.final parity.

The finding: the ``StreamChunk.final`` docstring claimed only Anthropic
and Gemini set ``final=True`` on their terminal chunk, while the code
had already converged — all four providers emit a terminal chunk with
``final=True``:

- OpenAI:  ``sse.py`` ``_openai_stream_final`` terminal builder
  (``final=True``), shared by sync + async.
- Anthropic: ``sse.py`` terminal chunk on ``message_stop`` (``final=True``).
- Ollama:  ``provider.py`` final snapshot on ``done: true`` (``final=True``)
  in both transports.
- Gemini:  ``gemini.py`` terminal chunk on ``finishReason``/end marker
  (``final=result.is_message_stop``) in both transports.

Fix: docstring corrected to state the uniform convention (already
committed to ``types.py``); these pins keep the convention true. A
provider that regresses its terminal chunk back to ``final=False``
breaks the uniform stream-end signal every consumer may rely on.
"""

from __future__ import annotations

import inspect
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"


def _src(rel: str) -> str:
    return (_SRC / rel).read_text(encoding="utf-8")


def _docstring_has(text: str, needle: str) -> bool:
    return needle in text


def test_docstring_states_uniform_final():
    """The StreamChunk.final docstring must state the five-provider
    uniform convention and must NOT resurrect the stale four-provider
    count."""
    from llmkit.types import StreamChunk

    doc = inspect.getdoc(StreamChunk) or ""
    assert "All five providers" in doc, (
        "StreamChunk docstring no longer states that all five providers "
        "set final=True on the terminal chunk"
    )
    assert "Currently only" not in doc, (
        "Stale M19 docstring text ('Currently only Anthropic ... Gemini') "
        "regressed"
    )


def test_openai_terminal_chunk_final():
    """OpenAI's [DONE] terminator must yield a terminal chunk with
    final=True. The terminator lives in sse.py's _openai_stream_terminal;
    both transports consume it, so pinning it pins both."""
    src = _src("providers/openai/sse.py")
    i = src.find('def _openai_stream_terminal(')
    assert i >= 0, "[DONE] terminator handling missing from openai/sse.py"
    region = src[i : i + 2500]
    assert "final=True" in region, (
        "OpenAI [DONE] terminal chunk no longer emits final=True"
    )
    # And the clean-exit lifecycle call must precede it (a terminal
    # chunk that doesn't mark clean exit regresses the truncated-marker
    # contract).
    j = region.find("final=True")
    assert "mark_clean_exit" in region[:j], (
        "OpenAI [DONE] terminal chunk must mark_clean_exit() before yield"
    )


def test_anthropic_message_stop_final():
    """Anthropic's message_stop terminal chunk must set final=True."""
    src = _src("providers/anthropic/sse.py")
    i = src.find("if result.is_message_stop:")
    assert i >= 0, "is_message_stop terminal handling missing from anthropic/sse.py"
    region = src[i : i + 1200]
    assert "final=True" in region, (
        "Anthropic message_stop terminal chunk no longer sets final=True"
    )


def test_ollama_done_final():
    """Ollama's done-flag final snapshot must set final=True on the
    terminal chunk.

    The per-line streaming step lives once -- in the shared
    ``_step_ollama_stream_line`` helper (both transports drive it via
    the pump combinator) -- so the ``if is_done:`` branch appears
    ONCE -- in the shared step function -- and both transports consume
    the same terminal chunk. Pin the shared helper sets final=True on
    the is_done snapshot AND that both transports still route through
    the shared step (pump/apump), which is what makes the single
    helper cover both transports."""
    src = _src("providers/ollama/provider.py")
    helper_start = src.find("def _step_ollama_stream_line")
    assert helper_start >= 0, (
        "_step_ollama_stream_line shared step helper missing from "
        "ollama/provider.py (W3.5 extracted it from the duplicated loops)"
    )
    idx = src.find("if is_done:", helper_start)
    assert idx >= 0, "is_done branch missing from the Ollama step helper"
    region = src[idx : idx + 1000]
    assert "final=True" in region, (
        "Ollama is_done final snapshot no longer sets final=True"
    )
    assert "stream_template(" in src and "astream_template(" in src, (
        "Ollama sync/async streams must both route through the shared "
        "stream template (Batch 7 H11) so the shared step helper "
        "covers both transports"
    )


def test_gemini_terminal_final():
    """Gemini's terminal event (the one carrying finishReason) must set
    final=True on the StreamChunk, and a terminal chunk must be produced
    in both transports.

    The per-event streaming step lives once -- in the shared
    ``_step_gemini_sse_event`` helper (both transports drive it via the
    pump combinator) -- so the terminal-event branch appears ONCE --
    in the shared step helper -- and both transports consume the same
    terminal chunk. Pin the shared helper sets final=result.is_message_stop
    on the message_stop event, marks the lifecycle clean-exit on it, and
    that both transports still route through it (pump/apump), which is
    what makes the single helper cover both transports."""
    src = _src("providers/gemini/provider.py")
    helper_start = src.find("def _step_gemini_sse_event")
    assert helper_start >= 0, (
        "_step_gemini_sse_event shared step helper missing from "
        "providers/gemini/provider.py (W3.6 extracted it from the duplicated loops)"
    )
    chunk_region = src[helper_start : helper_start + 1500]
    assert "final=result.is_message_stop" in chunk_region, (
        "Gemini terminal chunk no longer sets final=True on the "
        "message_stop event"
    )
    idx = src.find("if result.is_message_stop:", helper_start)
    assert idx >= 0, "terminal-event branch missing from the Gemini step helper"
    region = src[idx : idx + 400]
    assert "mark_clean_exit" in region, (
        "Gemini terminal event no longer marks the lifecycle clean-exit"
    )
    assert "stream_template(" in src and "astream_template(" in src, (
        "Gemini sync/async streams must both route through the shared "
        "stream template (Batch 7 H11) so the shared step helper "
        "covers both transports"
    )
