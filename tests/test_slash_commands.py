"""Tests for the slash-command dispatcher and ReplState dataclass.

The tests in ``tests/test_cli.py`` exercise the
``handle_slash_command_legacy`` shim (the dict-state in,
tuple-out compatibility wrapper). Those tests verify the
end-to-end behavior of every command.

This file exercises the new public API directly:

1. ``ReplState`` construction and field access.
2. ``handle_slash_command`` with a ReplState -- the modern
   entry point used by ``_cmd_chat``.
3. ``SlashResult`` shape and message accumulation.
4. Per-command regression: each of the 22 commands returns
   the right SlashResult and produces the right messages
   in the right order. (One test per command, scoped to
   the handler, not the full REPL.)
5. Dispatcher mechanics: unknown command, alias resolution,
   table coverage (every handler in HANDLERS is wired up).

The legacy shim is in cli_slash.handle_slash_command_legacy;
the new tests use ``handle_slash_command`` directly.
"""

from __future__ import annotations

import argparse

import pytest

from llmkit import LLMClient, Message, Role
from llmkit.cli_slash import (
    ALIASES,
    HANDLERS,
    handle_slash_command,
)
from llmkit.cli_state import ReplState, SlashResult
from llmkit.messages import ImageBlock
pytestmark = pytest.mark.usefixtures("_mock_env")



# --- helpers ----------------------------------------------------

def _make_state(
    *,
    model: str = "ollama/llama3.2",
    show_usage: bool = False,
    show_timing: bool = False,
    temperature: float | None = 0.0,
    max_tokens: int | None = 1024,
    stream: bool = False,
    history: list[Message] | None = None,
    image_queue: list[ImageBlock] | None = None,
) -> ReplState:
    """Build a fresh ReplState for tests.

    Default model is a chat-capable ollama model so commands
    that touch the client (e.g. /models, /caps) don't fail
    on a missing provider.
    """
    if history is None:
        history = [Message(Role.SYSTEM, "be brief")]
    if image_queue is None:
        image_queue = []
    return ReplState(
        history=history,
        image_queue=image_queue,
        model=model,
        show_usage=show_usage,
        show_timing=show_timing,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
        client=LLMClient(),
        debug=False,
    )


def _args() -> argparse.Namespace:
    return argparse.Namespace(debug=False)


# --- ReplState --------------------------------------------------

class TestReplState:
    """The dataclass itself: construction and field access."""

    def test_construction_with_defaults(self):
        s = ReplState(
            history=[],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=None,
            max_tokens=None,
            stream=False,
            client=LLMClient(),
        )
        assert s.debug is False  # default; the args field maps to the debug field
        assert s.history == []
        assert s.model == "ollama/llama3.2"

    def test_field_mutation_via_handler(self):
        """Handlers mutate ReplState fields in place; the loop
        reads them back without a rebind dance."""
        s = _make_state()
        s.model = "anthropic/claude-haiku-4-5-20251001"
        s.show_usage = True
        s.temperature = 0.7
        assert s.model == "anthropic/claude-haiku-4-5-20251001"
        assert s.show_usage is True
        assert s.temperature == 0.7

    def test_history_is_the_same_list_object(self):
        """Handlers like /system mutate the existing list, not
        a copy. The REPL loop sees the change without rebinding."""
        s = _make_state()
        original_history = s.history
        s.history.append(Message(Role.USER, "x"))
        assert s.history is original_history


# --- SlashResult ------------------------------------------------

class TestSlashResult:
    """The result object that handlers return."""

    def test_defaults(self):
        r = SlashResult(handled=True, should_quit=False)
        assert r.handled is True
        assert r.should_quit is False
        assert r.messages == []

    def test_with_messages(self):
        r = SlashResult(
            handled=True,
            should_quit=False,
            messages=["line 1", "line 2"],
        )
        assert r.messages == ["line 1", "line 2"]


# --- Dispatcher mechanics --------------------------------------

class TestDispatcherMechanics:
    """The dispatcher's bookkeeping: aliases, unknown commands, table coverage."""

    def test_aliases_resolve_to_same_handler(self):
        # /quit, /exit, /q are all aliases of _cmd_quit.
        # The ALIASES table only contains the non-canonical names
        # (/exit, /q); /quit is the canonical name in HANDLERS.
        quit_handler = HANDLERS["/quit"][0]
        for alias in ("/exit", "/q"):
            assert alias in ALIASES
            assert ALIASES[alias] is quit_handler

    def test_unknown_command_returns_handled_true(self, capsys):
        """The dispatcher routes unknown commands to a 'Unknown command'
        handler that returns handled=True, so the REPL loop does NOT
        fall through and send the slash-line to the model."""
        s = _make_state()
        result = handle_slash_command("/garbage", s)
        assert result.handled is True
        assert result.should_quit is False
        assert any("Unknown command" in m for m in result.messages)
        # The dispatcher writes messages to stderr.
        captured = capsys.readouterr()
        assert "Unknown command" in captured.err

    def test_quit_returns_should_quit(self, capsys):
        s = _make_state()
        result = handle_slash_command("/quit", s)
        assert result.handled is True
        assert result.should_quit is True
        # /quit is silent.
        assert result.messages == []

    def test_every_command_in_handlers_is_reachable(self):
        """Sanity check: the HANDLERS table isn't missing any command.

        If a new command is added but not wired up in HANDLERS,
        this test fails.
        """
        expected_commands = {
            "/quit", "/clear", "/clear-history", "/help", "/history",
            "/model", "/models", "/providers", "/caps",
            "/system", "/system-file", "/image", "/images",
            "/usage", "/ping", "/cost", "/cost-reset",
            "/timing", "/temperature", "/max-tokens",
            "/show", "/stream", "/copy",
        }
        assert set(HANDLERS.keys()) == expected_commands

    def test_aliases_table_consistent_with_handlers(self):
        """Every alias maps to a handler that exists in HANDLERS."""
        for alias, handler in ALIASES.items():
            assert any(h is handler for h, _ in HANDLERS.values()), (
                f"alias {alias!r} maps to a handler not in HANDLERS"
            )

    def test_dispatcher_splits_line_into_cmd_and_rest(self, capsys):
        """/help takes no rest; the dispatcher parses it correctly."""
        s = _make_state()
        result = handle_slash_command("/help", s)
        assert result.handled is True
        # The help text was emitted (one large message; the
        # dispatcher writes it to stderr).
        captured = capsys.readouterr()
        assert "Slash commands" in captured.err


# --- Per-command regression ------------------------------------

class TestSlashCommandRegression:
    """One test per command, scoped to the handler. Verifies
    that the new dispatcher produces the same SlashResult the
    REPL loop expects for each command. Behavior parity with
    the original _handle_slash_command."""

    def test_help_emits_help_text(self, capsys):
        s = _make_state()
        result = handle_slash_command("/help", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "Slash commands" in captured.err

    def test_empty_line_does_not_crash(self, capsys):
        # The guard keeps direct dispatcher calls (tests,
        # future scripts) safe: it returns a no-op SlashResult.
        s = _make_state()
        result = handle_slash_command("", s)
        assert result.handled is True
        assert result.should_quit is False
        assert result.messages == []
        # Whitespace-only also handled.
        result = handle_slash_command("   ", s)
        assert result.handled is True
        assert result.messages == []

    def test_history_no_history_prints_nothing(self, capsys):
        # /history on an empty history (other than system) prints nothing.
        s = _make_state(history=[Message(Role.SYSTEM, "be brief")])
        result = handle_slash_command("/history", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # Just the system message line (lowercase 'system' from Role.SYSTEM.value).
        assert "[system]" in captured.err

    def test_clear_history_wipes_conversation(self):
        s = _make_state(
            history=[
                Message(Role.SYSTEM, "you are a helpful assistant"),
                Message(Role.USER, "hi"),
                Message(Role.ASSISTANT, "hello"),
            ]
        )
        result = handle_slash_command("/clear-history", s)
        assert result.handled and not result.should_quit
        # System message preserved, rest dropped.
        assert len(s.history) == 1
        assert s.history[0].role == Role.SYSTEM
        # Image queue also cleared.
        assert s.image_queue == []

    def test_clear_history_clears_image_queue(self):
        s = _make_state(image_queue=[ImageBlock(data=b"x", media_type="image/png")])
        handle_slash_command("/clear-history", s)
        assert s.image_queue == []

    def test_usage_toggles(self):
        s = _make_state(show_usage=False)
        handle_slash_command("/usage", s)
        assert s.show_usage is True
        handle_slash_command("/usage", s)
        assert s.show_usage is False

    def test_show_aliases_usage(self):
        s = _make_state(show_usage=False)
        handle_slash_command("/show", s)
        assert s.show_usage is True

    def test_timing_toggles(self):
        s = _make_state(show_timing=False)
        handle_slash_command("/timing", s)
        assert s.show_timing is True
        handle_slash_command("/timing", s)
        assert s.show_timing is False

    def test_temperature_set(self):
        s = _make_state(temperature=0.0)
        handle_slash_command("/temperature 0.7", s)
        assert s.temperature == 0.7

    def test_temperature_off_clears(self):
        s = _make_state(temperature=0.5)
        handle_slash_command("/temperature off", s)
        assert s.temperature is None

    def test_temperature_bad_value_no_change(self, capsys):
        s = _make_state(temperature=0.5)
        handle_slash_command("/temperature abc", s)
        assert s.temperature == 0.5
        captured = capsys.readouterr()
        assert "Usage" in captured.err

    def test_max_tokens_set(self):
        s = _make_state(max_tokens=1024)
        handle_slash_command("/max-tokens 2048", s)
        assert s.max_tokens == 2048

    def test_max_tokens_bad_value_no_change(self, capsys):
        s = _make_state(max_tokens=1024)
        handle_slash_command("/max-tokens abc", s)
        assert s.max_tokens == 1024
        captured = capsys.readouterr()
        assert "Usage" in captured.err

    def test_stream_toggle_no_arg(self):
        s = _make_state(stream=False)
        handle_slash_command("/stream", s)
        assert s.stream is True
        handle_slash_command("/stream", s)
        assert s.stream is False

    def test_stream_set_explicit(self):
        s = _make_state(stream=False)
        handle_slash_command("/stream on", s)
        assert s.stream is True
        handle_slash_command("/stream off", s)
        assert s.stream is False

    def test_stream_bad_value(self, capsys):
        s = _make_state(stream=False)
        handle_slash_command("/stream maybe", s)
        # State unchanged.
        assert s.stream is False
        captured = capsys.readouterr()
        assert "Usage" in captured.err

    def test_system_replaces_existing(self):
        s = _make_state(
            history=[Message(Role.SYSTEM, "old"), Message(Role.USER, "hi")]
        )
        handle_slash_command("/system new instructions", s)
        assert s.history[0].role == Role.SYSTEM
        assert s.history[0].content == "new instructions"
        # Length unchanged (replaced in place).
        assert len(s.history) == 2

    def test_system_inserts_when_no_system_message(self):
        s = _make_state(history=[Message(Role.USER, "hi")])
        handle_slash_command("/system you are helpful", s)
        assert len(s.history) == 2
        assert s.history[0].role == Role.SYSTEM
        assert s.history[0].content == "you are helpful"

    def test_images_empty(self, capsys):
        s = _make_state(image_queue=[])
        result = handle_slash_command("/images", s)
        assert result.handled
        captured = capsys.readouterr()
        assert "No images queued" in captured.err

    def test_copy_without_pyperclip(self, capsys):
        s = _make_state()
        handle_slash_command("/copy", s)
        captured = capsys.readouterr()
        # pyperclip likely isn't installed in the test env;
        # the handler should report that.
        assert "pyperclip" in captured.err or "copied" in captured.err

    def test_copy_handles_multi_block_response(self):
        # /copy on a multi-block response: list content
        # (tool calls, images, etc.) is flattened to a
        # string (text from TextBlocks concatenated,
        # non-text blocks skipped) instead of crashing
        # on a TypeError.
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role, TextBlock, ToolUseBlock
        from llmkit import LLMClient
        s = ReplState(
            history=[
                Message(Role.SYSTEM, "x"),
                Message(
                    Role.ASSISTANT,
                    [
                        TextBlock(text="I'll call a tool: "),
                        ToolUseBlock(
                            id="call_1",
                            name="search",
                            input={"q": "weather"},
                        ),
                    ],
                ),
            ],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=LLMClient(),
        )
        # Mock pyperclip.copy. The handler imports it
        # inside the try block; we patch the import
        # by injecting a fake module.
        import sys
        from unittest.mock import MagicMock
        fake = MagicMock()
        sys.modules["pyperclip"] = fake
        try:
            result = handle_slash_command("/copy", s)
        finally:
            del sys.modules["pyperclip"]
        # The handler should succeed (no TypeError).
        assert result.handled
        # pyperclip.copy was called with the concatenated
        # text from TextBlock entries.
        fake.copy.assert_called_once()
        copied = fake.copy.call_args[0][0]
        assert "I'll call a tool: " in copied
        # ToolUseBlock is not a TextBlock, so its content
        # is not in the string.
        assert "weather" not in copied
        assert "search" not in copied

    def test_ping_without_client_returns_error(self, capsys):
        # ``state.client.ping(...)`` without checking for
        # None, raising AttributeError. The fix adds a guard
        # matching the pattern in ``_cmd_models`` /
        # ``_cmd_caps``.
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        s = ReplState(
            history=[Message(Role.SYSTEM, "x")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=None,  # the test condition
            debug=_args().debug,
        )
        result = handle_slash_command("/ping", s)
        assert result.handled
        assert not result.should_quit
        captured = capsys.readouterr()
        assert "no client" in captured.err

    def test_cost_without_client_returns_error(self, capsys):
        # Same guard pattern as ``test_ping_without_client``.
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        s = ReplState(
            history=[Message(Role.SYSTEM, "x")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=None,
            debug=_args().debug,
        )
        result = handle_slash_command("/cost", s)
        assert result.handled
        captured = capsys.readouterr()
        assert "no client" in captured.err

    def test_cost_reset_without_client_returns_error(self, capsys):
        # Same guard pattern.
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        s = ReplState(
            history=[Message(Role.SYSTEM, "x")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=None,
            debug=_args().debug,
        )
        result = handle_slash_command("/cost-reset", s)
        assert result.handled
        captured = capsys.readouterr()
        assert "no client" in captured.err

    def test_caps_returns_messages_via_slashresult_not_side_effect(self):
        # The handler returns the printed lines via
        # SlashResult.messages, so the dispatcher writes them --
        # uniform with every other handler. The error path
        # exercises that route.
        #
        # We can't easily exercise the happy path here
        # (it requires a real provider with a
        # list_models_full that returns ModelInfo), but we
        # can verify the error path now uses the messages
        # path too.
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        s = ReplState(
            history=[Message(Role.SYSTEM, "x")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=None,  # forces the "no client" path
            debug=_args().debug,
        )
        result = handle_slash_command("/caps", s)
        assert result.handled
        # The error message is in the messages list, not
        # written directly to stderr by the handler.
        assert any("no client" in m for m in result.messages)

    def test_models_without_client_returns_error(self, capsys):
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        s = ReplState(
            history=[Message(Role.SYSTEM, "x")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=0.0,
            max_tokens=1024,
            stream=False,
            client=None,
            debug=_args().debug,
        )
        result = handle_slash_command("/models", s)
        assert result.handled
        assert not result.should_quit
        captured = capsys.readouterr()
        assert "no client" in captured.err


# --- Slash command state mutation -----------------------------

class TestSlashCommandStateMutation:
    """Verify that handlers mutate ReplState fields in place,
    and that the dispatcher does not require a rebind dance."""

    def test_temperature_mutation_visible_without_rebind(self):
        """After /temperature the REPL loop reads state.X
        directly. This test verifies the field is mutated
        in place."""
        s = _make_state(temperature=0.0)
        handle_slash_command("/temperature 0.9", s)
        # No rebind needed: state.temperature reflects the change.
        assert s.temperature == 0.9

    def test_model_mutation_visible_without_rebind(self, monkeypatch):
        s = _make_state(model="ollama/llama3.2")
        # The pre-flight under the fail-closed default needs a
        # verifiable listing; this test's intent is the STATE
        # MUTATION, not the check -- the door is stubbed out for
        # the test's face.
        monkeypatch.setattr(
            "llmkit.cli_slash.check_model_capability",
            lambda *a, **k: (True, ""))
        # Use a model that's not necessarily built -- the handler
        # only mutates state, doesn't actually swap providers for
        # the tests' default client. The test just verifies state.
        handle_slash_command(
            "/model ollama/qwen2.5", s
        )
        # State mutated to the new model.
        assert s.model == "ollama/qwen2.5"

    def test_clear_history_mutation_visible(self):
        s = _make_state(
            history=[
                Message(Role.SYSTEM, "x"),
                Message(Role.USER, "y"),
                Message(Role.ASSISTANT, "z"),
            ]
        )
        handle_slash_command("/clear-history", s)
        # In-place mutation: the same list object, now with 1 entry.
        assert len(s.history) == 1


# --- Handler argument whitespace ---------------------------------

class TestSlashArgStripping:
    """The dispatcher's ``split(maxsplit=1)`` leaves trailing
    (and, for multi-space, leading-within-rest) whitespace in
    ``rest``. The value-taking handlers must ``.strip()`` it, or a
    stray space corrupts the model name / file path."""

    def test_model_trailing_space_stripped(self, monkeypatch):
        # Pre-fix, ``rest`` was "ollama/foo " (trailing space kept)
        # and state.model was set to the space-suffixed string, which
        # then failed the capability check on the next turn.
        s = _make_state(model="ollama/llama3.2")
        # The pre-flight under the fail-closed default needs a
        # verifiable listing; this test's intent is the ARG
        # STRIPPING, not the check -- the door is stubbed out for
        # the test's face.
        monkeypatch.setattr(
            "llmkit.cli_slash.check_model_capability",
            lambda *a, **k: (True, ""))
        result = handle_slash_command("/model ollama/foo  ", s)
        assert result.handled and not result.should_quit
        assert s.model == "ollama/foo"
        assert s.model == s.model.strip()

    def test_system_file_trailing_space_stripped(self, tmp_path):
        # A trailing space in the path used to make the file
        # unreadable (file-not-found). Now it is stripped first.
        p = tmp_path / "sys.txt"
        p.write_text("you are terse", encoding="utf-8")
        s = _make_state()
        result = handle_slash_command(
            f"/system-file {p}   ", s
        )
        assert result.handled and not result.should_quit
        # The system message was actually loaded (not a usage error
        # or a file-not-found).
        assert s.history[0].role == Role.SYSTEM
        assert s.history[0].content == "you are terse"

    def test_image_trailing_space_stripped(self, tmp_path):
        # Trailing space in the image path: the file is found
        # and queued.
        img = tmp_path / "x.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        s = _make_state()
        result = handle_slash_command(
            f"/image {img}  ", s
        )
        assert result.handled and not result.should_quit
        assert len(s.image_queue) == 1


class TestCapsValueErrorCaught:
    """``/caps`` must catch ``ValueError`` too, not only ``LLMKitError``:
    a provider ``list_models_full`` that raises ``ValueError`` must be
    caught and rendered as a friendly error (parity with /models and
    /ping), never escape the dispatcher and kill the REPL."""

    def test_caps_value_error_does_not_crash(self, capsys):
        from llmkit import LLMClient
        client = LLMClient()

        class _Raising:
            def list_models_full(self_inner):
                raise ValueError("boom from provider")

        client.swap_provider("ollama", _Raising())
        s = _make_state(model="ollama/llama3.2")
        s.client = client
        # Must not raise; returns a handled error SlashResult.
        result = handle_slash_command("/caps", s)
        assert result.handled and not result.should_quit
        assert any("boom from provider" in m for m in result.messages)


class TestModelsFullMaterialized:
    """``/models`` materializes a single-use iterator before
    counting and listing (list_models_full may return one)."""

    def test_models_survives_generator_provider(self):
        from llmkit import LLMClient
        from llmkit.model_info import ModelInfo

        client = LLMClient()

        class _Gen:
            def list_models_full(self_inner):
                # Real ModelInfo rows behind the single-use
                # iterator: the listing path consumes the full
                # entry contract (id/family/capabilities).
                return iter([
                    ModelInfo(id="m1", provider="ollama", family="test",
                              display_name="m1",
                              capabilities={"completion": True}),
                ])

        client.swap_provider("ollama", _Gen())
        s = _make_state(model="ollama/m1")
        s.client = client
        result = handle_slash_command("/models", s)
        assert result.handled
        assert any("Models (1)" in m for m in result.messages)


class TestModelCapabilityRaiseGuard:
    """A capability check that raises from inside ``/model`` must not
    terminate the REPL: the RAISE path is caught and surfaced as a
    friendly error; ``state.model`` is left unchanged."""

    def test_model_capability_check_raise_is_caught(self, monkeypatch):
        import llmkit.cli_slash as cli_slash

        def _raise(model, cap, client):
            raise RuntimeError("capability check blew up")

        monkeypatch.setattr(cli_slash, "check_model_capability", _raise)
        s = _make_state(model="ollama/llama3.2")
        # Must not raise; the prior model is preserved.
        result = handle_slash_command(
            "/model ollama/some-new-model", s
        )
        assert result.handled and not result.should_quit
        assert any(
            "capability check failed" in m for m in result.messages
        )
        # The switch was NOT committed.
        assert s.model == "ollama/llama3.2"


class TestHelpTextFromHandlers:
    """``HELP_TEXT`` is generated from a curated ``_HELP_ROWS`` table
    whose command SET is pinned to ``HANDLERS``. These tests make the
    drift loud."""

    def test_help_rows_cover_every_handler_except_quit(self):
        from llmkit.cli_slash import HANDLERS, _HELP_ROWS
        expected = set(HANDLERS) - {"/quit"}
        assert set(_HELP_ROWS) == expected, (
            f"_HELP_ROWS drifted from HANDLERS: "
            f"missing={sorted(expected - set(_HELP_ROWS))} "
            f"extra={sorted(set(_HELP_ROWS) - expected)}"
        )

    def test_every_handler_is_in_help_text(self):
        from llmkit.cli_slash import HELP_TEXT, HANDLERS
        for name in HANDLERS:
            assert name in HELP_TEXT, f"{name!r} missing from HELP_TEXT"

    def test_help_text_is_importable_from_cli_slash_not_cli_call(self):
        # The constant moved: it must be in cli_slash and gone from
        # the old cli_call location (which would be a second source
        # of truth).
        import llmkit.cli_slash as cli_slash
        import llmkit.cli_helpers.cli_call as cli_call
        assert hasattr(cli_slash, "HELP_TEXT")
        assert not hasattr(cli_call, "HELP_TEXT")


class TestRegistryClientGate:
    """The structural guard: the no-client face lives once in
    ``require_client``; a handler that skips the guard can only reach
    the dispatcher's friendly catch-all, never silence."""

    def test_require_client_narrows_or_refuses(self):
        from llmkit import LLMClient
        from llmkit.cli_state import SlashResult, require_client

        state = _make_state()
        state.client = None
        guarded = require_client(state, "show usage")
        assert isinstance(guarded, SlashResult)
        state.client = LLMClient()
        assert require_client(state, "show usage") is state.client

    def test_unguarded_handler_surfaces_through_catch_all(self, monkeypatch):
        import llmkit.cli_slash as cli_slash

        def _broken(state, rest):
            # The forgotten-guard face: rides state.client directly.
            _ = state.client.usage

        monkeypatch.setitem(cli_slash.HANDLERS, "/probe", (_broken, None))
        s = _make_state()
        s.client = None
        result = cli_slash.handle_slash_command("/probe", s)
        assert result.handled
        assert not result.should_quit
        assert any("AttributeError" in m for m in result.messages)


def test_temperature_refuses_non_finite_and_out_of_range():
    """NaN/inf parse as floats but ride the wire as non-standard
    JSON literals (or invalid requests); the boundary accepts only a
    finite value in the provider range, else refuses at the command."""
    import llmkit.cli_slash as cli_slash

    s = _make_state()
    # Clear the factory's 0.0 default first: the refusals must leave
    # whatever the state held untouched.
    cli_slash.handle_slash_command("/temperature off", s)
    assert s.temperature is None
    result = cli_slash.handle_slash_command("/temperature nan", s)
    assert "temperature" in " ".join(result.messages)
    assert s.temperature is None
    result = cli_slash.handle_slash_command("/temperature inf", s)
    assert "temperature" in " ".join(result.messages)
    assert s.temperature is None
    result = cli_slash.handle_slash_command("/temperature 30.0", s)
    assert s.temperature is None
    result = cli_slash.handle_slash_command("/temperature 1.5", s)
    assert s.temperature == 1.5
