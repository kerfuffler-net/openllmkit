"""Batch 7 (CLI) -- pins.

Verified against the tree before pinning: 3 real (M76, M73, L7), 7 dismissed
(M74: the /ping REPL-kill guard is already present with its rationale
comment; M75: the subcommand handlers own their error boundaries by
documented design -- run.py wraps every cmd in cli_handle_error_debug,
main() catches KeyboardInterrupt; M77: the TypeError -> usage-error mapping
is documented in cli_handle_error with the reasoning in place; M72: the
bench aggregate's ``or {}`` usage guards run throughout the function;
M79: the deferred atexit cleanup stack is documented design with the LIFO
rationale; M80: the facade self-import IS the documented monkeypatch
target (the module docstring says so verbatim); M81: the capability
fail-open is deliberate, VISIBLE -- a warning on every skip -- and
narrowed to transport/auth types with the reasoning in place). H24 (bench
exit contract) stays held for an operator ruling.

The real pins:

- M76: handle_slash_command dispatched handlers with no boundary -- any
  handler bug propagated out and terminated the whole REPL session. The
  dispatcher now catches per-handler failures (the /model
  capability-raise guard precedent, generalized: one boundary at the
  dispatcher covers every handler); KeyboardInterrupt still propagates
  (guard-pinned below).
- M73: _load_prompts guarded MISSING files with typed errors but the
  open/read itself leaked raw OSError -- an unreadable file (chmod 000)
  escaped the LLMKitError boundary the bench entry catches. Now typed.
- L7: the bench throughput comment claimed "generation time" while
  dividing by whole-call latency; the comment now tells the truth
  (comment-only; generation-time semantics belong to the held H24
  ruling).
"""

from __future__ import annotations

import argparse
import os

import pytest

import llmkit.cli_slash as cli_slash
from llmkit.cli_bench import _load_prompts
from llmkit.errors import LLMKitConfigurationError


# --- M76: one handler bug must not kill the REPL --------------------------

def test_dispatcher_catches_handler_bugs() -> None:
    def _boom(state: object, rest: str) -> object:
        raise RuntimeError("handler bug")

    cli_slash.HANDLERS["/round10-boom"] = (_boom, None)  # type: ignore[assignment]
    try:
        result = cli_slash.handle_slash_command(
            "/round10-boom", None
        )
    finally:
        del cli_slash.HANDLERS["/round10-boom"]
    assert result.handled and not result.should_quit
    assert any("handler bug" in m for m in result.messages)


def test_dispatcher_lets_interrupts_through() -> None:
    """The M76 boundary is Exception-scoped: Ctrl-C still exits."""

    def _ki(state: object, rest: str) -> object:
        raise KeyboardInterrupt

    cli_slash.HANDLERS["/round10-ki"] = (_ki, None)  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt):
            cli_slash.handle_slash_command(
                "/round10-ki", None
            )
    finally:
        del cli_slash.HANDLERS["/round10-ki"]


# --- M73: an unreadable prompt file is a typed error ----------------------

def test_unreadable_prompt_file_is_a_typed_error(tmp_path) -> None:
    f = tmp_path / "p.txt"
    f.write_text("hi", encoding="utf-8")
    os.chmod(f, 0o0)
    args = argparse.Namespace(prompt=None, prompt_file=str(f), prompt_dir=None)
    try:
        with pytest.raises(LLMKitConfigurationError, match="cannot be read"):
            _load_prompts(args)
    finally:
        os.chmod(f, 0o644)  # let tmp_path cleanup remove it


def test_unreadable_prompt_dir_member_is_a_typed_error(tmp_path) -> None:
    d = tmp_path / "prompts"
    d.mkdir()
    f = d / "a.txt"
    f.write_text("hi", encoding="utf-8")
    os.chmod(f, 0o0)
    args = argparse.Namespace(prompt=None, prompt_file=None, prompt_dir=str(d))
    try:
        with pytest.raises(LLMKitConfigurationError, match="cannot be read"):
            _load_prompts(args)
    finally:
        os.chmod(f, 0o644)