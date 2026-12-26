"""The CLI-hygiene pins.

Verified against the tree in one pass before these pins landed: three
findings were real and take the pins below; seven hold by documented
design; the bench exit contract stays held for an operator ruling.

The design-held rows, with their reasoning: the /ping REPL-kill guard
is present with its rationale comment; the subcommand handlers own
their error boundaries (run.py wraps every cmd in
cli_handle_error_debug; main() catches KeyboardInterrupt); the
TypeError -> usage-error mapping is documented in cli_handle_error
with its rationale; the bench aggregate's ``or {}`` usage guards run
throughout the function; the deferred atexit cleanup stack is
documented design with the LIFO rationale; the facade self-import IS
the documented monkeypatch target (the module docstring says so
verbatim); the capability fail-open is deliberate, VISIBLE -- a
warning on every skip -- and narrowed to transport/auth types.

- one handler bug must not kill the REPL: handle_slash_command
  dispatched handlers with no boundary -- any handler bug propagated
  out and terminated the whole REPL session. The dispatcher now
  catches per-handler failures; KeyboardInterrupt still propagates
  (guard-pinned below).
- an unreadable prompt file is a typed error: _load_prompts guarded
  MISSING files with typed errors but the open/read itself leaked raw
  OSError -- an unreadable file (chmod 000) escaped the LLMKitError
  boundary the bench entry catches. Now typed.
- the bench throughput comment tells the truth: the old comment
  claimed "generation time" while dividing by whole-call latency
  (comment-only; generation-time semantics belong to the held
  operator ruling).
"""

from __future__ import annotations

import argparse
import os

import pytest

import llmkit.cli_slash as cli_slash
from llmkit.cli_bench import _load_prompts
from llmkit.errors import LLMKitConfigurationError


# --- one handler bug must not kill the REPL --------------------------

def test_dispatcher_catches_handler_bugs() -> None:
    def _boom(state: object, rest: str) -> object:
        raise RuntimeError("handler bug")

    cli_slash.HANDLERS["/boom-handler"] = (_boom, None)  # type: ignore[assignment]
    try:
        result = cli_slash.handle_slash_command(
            "/boom-handler", None
        )
    finally:
        del cli_slash.HANDLERS["/boom-handler"]
    assert result.handled and not result.should_quit
    assert any("handler bug" in m for m in result.messages)


def test_dispatcher_lets_interrupts_through() -> None:
    """The handler boundary is Exception-scoped: Ctrl-C still exits."""

    def _ki(state: object, rest: str) -> object:
        raise KeyboardInterrupt

    cli_slash.HANDLERS["/ki-interrupt-handler"] = (_ki, None)  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt):
            cli_slash.handle_slash_command(
                "/ki-interrupt-handler", None
            )
    finally:
        del cli_slash.HANDLERS["/ki-interrupt-handler"]


# --- an unreadable prompt file is a typed error ----------------------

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