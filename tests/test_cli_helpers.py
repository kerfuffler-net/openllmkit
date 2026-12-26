"""Tests for the ``cli_handle_error`` helper.

The operations are called directly and their exceptions handled
via ``cli_handle_error``.

These tests cover:

1. ``cli_handle_error`` maps ``LLMKitError`` -> PROVIDER_ERROR.
2. ``cli_handle_error`` maps user errors (ValueError, OSError) ->
   USAGE_ERROR; TypeError is internal (a shape bug, not user input).
3. ``cli_handle_error`` maps internal errors (KeyError, RuntimeError)
   -> INTERNAL_ERROR (library-internal bugs are not
   provider errors).
4. ``cli_handle_error_debug`` with debug=True re-raises (the
   re-raise moved out of the pure ``cli_handle_error`` into this wrapper).
"""

from __future__ import annotations

import pytest

from llmkit.cli_helpers.cli_call import (
    EXIT_INTERNAL_ERROR,
    EXIT_PROVIDER_ERROR,
    EXIT_USAGE_ERROR,
    cli_handle_error,
    cli_handle_error_debug,
)
from llmkit.errors import LLMKitProviderError


# -- cli_handle_error (exception -> exit code mapping) ------------------


def test_cli_handle_error_llmkit_error(capsys):
    """LLMKitError -> PROVIDER_ERROR, printed via print_error."""
    err = LLMKitProviderError("ollama", None, "transport error: boom")
    code = cli_handle_error(err)
    assert code == EXIT_PROVIDER_ERROR
    captured = capsys.readouterr()
    assert "transport error: boom" in captured.err


def test_cli_handle_error_value_error(capsys):
    """ValueError -> USAGE_ERROR."""
    err = ValueError("bad input")
    code = cli_handle_error(err)
    assert code == EXIT_USAGE_ERROR
    captured = capsys.readouterr()
    assert "ValueError: bad input" in captured.err


@pytest.mark.parametrize("exc_cls", [OSError])
def test_cli_handle_error_user_error_classes(exc_cls, capsys):
    """OSError -> USAGE_ERROR (a shape bug TypeError goes internal)."""
    code = cli_handle_error(exc_cls("boom"))
    assert code == EXIT_USAGE_ERROR
    captured = capsys.readouterr()
    assert "boom" in captured.err


def test_cli_handle_error_key_error(capsys):
    """KeyError -> INTERNAL_ERROR."""
    code = cli_handle_error(KeyError("boom"))
    assert code == EXIT_INTERNAL_ERROR


def test_cli_handle_error_runtime_error(capsys):
    """RuntimeError (catch-all) -> INTERNAL_ERROR."""
    err = RuntimeError("library bug")
    code = cli_handle_error(err)
    assert code == EXIT_INTERNAL_ERROR
    captured = capsys.readouterr()
    assert "RuntimeError: library bug" in captured.err


def test_cli_handle_error_debug_re_raises():
    """cli_handle_error is pure (never re-raises); cli_handle_error_debug
    with debug=True re-raises instead of printing + returning exit code.
    The re-raise contract moved to the debug wrapper."""
    err = ValueError("bad input")
    # cli_handle_error itself never raises
    code = cli_handle_error(err)
    assert code == EXIT_USAGE_ERROR
    with pytest.raises(ValueError, match="bad input"):
        cli_handle_error_debug(err, True)


def test_cli_handle_error_debug_false_delegates():
    """cli_handle_error_debug with debug=False delegates to cli_handle_error.
    (Same print + return-int contract; no re-raise.)"""
    err = ValueError("bad input")
    code = cli_handle_error_debug(err, False)
    assert code == EXIT_USAGE_ERROR


def test_cli_handle_error_debug_re_raises_llmkit_error():
    """LLMKitError under debug=True still re-raises (policy lives in the wrapper)."""
    err = LLMKitProviderError("ollama", None, "boom")
    with pytest.raises(LLMKitProviderError, match="boom"):
        cli_handle_error_debug(err, True)


# ---------------------------------------------------------------------------
# REPL helpers extracted from _cmd_chat
# ---------------------------------------------------------------------------

class TestLoadChatSystem:
    """``load_chat_system``: --system / --system-file resolution."""

    def test_load_chat_system_returns_text_from_system(self):
        """``--system "hello"`` returns the text directly."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_system

        args = Namespace(system="hello", system_file=None)
        assert load_chat_system(args) == ("hello", None)

    def test_load_chat_system_returns_none_when_unset(self):
        """``--system`` and ``--system-file`` both unset: returns None."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_system

        args = Namespace(system=None, system_file=None)
        assert load_chat_system(args) == (None, None)

    def test_load_chat_system_reads_system_file(self, tmp_path):
        """``--system-file`` is read and the contents returned."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_system

        f = tmp_path / "system.txt"
        f.write_text("you are a helpful assistant")
        args = Namespace(system=None, system_file=str(f))
        assert load_chat_system(args) == ("you are a helpful assistant", None)

    def test_load_chat_system_prints_error_on_missing_file(
        self, tmp_path, capsys
    ):
        """``--system-file`` on a missing file: prints to stderr,
        returns None. The caller decides what to do (typically
        EXIT_USAGE_ERROR)."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_system

        missing = tmp_path / "nope.txt"
        args = Namespace(system=None, system_file=str(missing))
        result = load_chat_system(args)
        assert result[0] is None and result[1]
        captured = capsys.readouterr()
        assert "Error:" in captured.err
        assert "cannot read system file" in captured.err


class TestLoadChatImages:
    """``load_chat_images``: 4-image cap + per-file read."""

    def test_load_chat_images_returns_empty_list_when_unset(self):
        """No ``--image`` flags: returns an empty list, not None."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_images

        args = Namespace(image=[])
        result = load_chat_images(args)
        assert result == []

    def test_load_chat_images_loads_valid_pngs(self, tmp_path):
        """One valid PNG: returns a list with one ImageBlock."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_images

        png = tmp_path / "a.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        args = Namespace(image=[str(png)])
        result = load_chat_images(args)
        assert result is not None
        assert len(result) == 1
        assert result[0].media_type == "image/png"

    def test_load_chat_images_rejects_more_than_four(
        self, tmp_path, capsys
    ):
        """Five ``--image`` flags: prints to stderr, returns None."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_images

        paths = []
        for i in range(5):
            p = tmp_path / f"img{i}.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)
            paths.append(str(p))
        args = Namespace(image=paths)
        result = load_chat_images(args)
        assert result is None
        captured = capsys.readouterr()
        assert "Error:" in captured.err
        assert "too many images" in captured.err
        assert "hard cap is 4" in captured.err

    def test_load_chat_images_returns_none_on_read_failure(
        self, tmp_path, capsys
    ):
        """An unreadable file in the list: prints to stderr,
        returns None."""
        from argparse import Namespace
        from llmkit.cli_helpers.repl import load_chat_images

        missing = tmp_path / "missing.png"
        args = Namespace(image=[str(missing)])
        result = load_chat_images(args)
        assert result is None
        captured = capsys.readouterr()
        assert "Error:" in captured.err


class TestBuildOptions:
    """``build_options``: --temperature / --max_tokens dict."""

    def test_build_options_empty_when_unset(self):
        from llmkit.cli_helpers.repl import build_options
        from llmkit.cli_state import ReplState

        state = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=None,
            max_tokens=None, stream=False, client=None,
        )
        assert build_options(state) == {}

    def test_build_options_temperature_only(self):
        from llmkit.cli_helpers.repl import build_options
        from llmkit.cli_state import ReplState

        state = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=0.7,
            max_tokens=None, stream=False, client=None,
        )
        assert build_options(state) == {"temperature": 0.7}

    def test_build_options_max_tokens_only(self):
        from llmkit.cli_helpers.repl import build_options
        from llmkit.cli_state import ReplState

        state = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=None,
            max_tokens=512, stream=False, client=None,
        )
        assert build_options(state) == {"max_tokens": 512}

    def test_build_options_both(self):
        from llmkit.cli_helpers.repl import build_options
        from llmkit.cli_state import ReplState

        state = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=0.5,
            max_tokens=256, stream=False, client=None,
        )
        result = build_options(state)
        assert result == {"temperature": 0.5, "max_tokens": 256}


class TestConsumeStream:
    """``consume_stream``: streaming loop + mid-stream error handling."""

    def _state(self, **overrides):
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role

        defaults = dict(
            history=[Message(Role.USER, "hi")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=None,
            max_tokens=None,
            stream=True,
            client=None,
        )
        defaults.update(overrides)
        return ReplState(**defaults)

    def _stream(self, chunks):
        """Wrap a list of StreamChunk dicts as an iterable."""
        from llmkit.types import StreamChunk
        for c in chunks:
            if isinstance(c, StreamChunk):
                yield c
            else:
                yield StreamChunk(**c)

    def test_consume_stream_clean_stream_appends_to_history(
        self, capsys
    ):
        """A clean 2-chunk stream appends joined text to history."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.messages import Role

        state = self._state()
        stream = self._stream([
            {"text": "hello ", "raw": {}},
            {"text": "world", "finish_reason": "stop", "raw": {}},
        ])
        result = consume_stream(state, stream, t0=0.0)
        assert result == "hello world"
        assert len(state.history) == 2
        assert state.history[-1].role == Role.ASSISTANT
        assert state.history[-1].content == "hello world"
        captured = capsys.readouterr()
        assert "hello world" in captured.err

    def test_consume_stream_tool_calls_persist_as_blocks(self, capsys):
        """Prose plus complete tool calls persists as a block list:
        [TextBlock, ToolUseBlock...] -- the send-gate accepts it."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.messages import TextBlock, ToolUseBlock
        from llmkit.types import ToolCall

        state = self._state()
        call = ToolCall(id="call_7", name="get_quote", arguments={"sym": "ACME"})
        stream = self._stream([
            {"text": "calling it", "raw": {}},
            {"tool_calls": [call], "finish_reason": "tool_calls", "raw": {}},
        ])
        result = consume_stream(state, stream, t0=0.0)
        assert result == "calling it"
        assert len(state.history) == 2
        content = state.history[-1].content
        assert isinstance(content, list)
        assert len(content) == 2
        assert isinstance(content[0], TextBlock)
        assert content[0].text == "calling it"
        assert isinstance(content[1], ToolUseBlock)
        assert content[1].id == "call_7"
        assert content[1].name == "get_quote"
        assert content[1].input == {"sym": "ACME"}

    def test_consume_stream_tool_only_stream_still_persists(self, capsys):
        """A tool-only stream (empty text) persists as ToolUseBlocks
        instead of vanishing: a dropped tool turn strands the queued
        tool results and breaks tool-calling conversations."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.messages import ToolUseBlock
        from llmkit.types import ToolCall

        state = self._state()
        call = ToolCall(id="call_8", name="get_quote", arguments={"sym": "ACME"})
        stream = self._stream([
            {"tool_calls": [call], "finish_reason": "tool_calls", "raw": {}},
        ])
        result = consume_stream(state, stream, t0=0.0)
        assert result == ""
        assert len(state.history) == 2
        content = state.history[-1].content
        assert isinstance(content, list)
        assert len(content) == 1
        assert isinstance(content[0], ToolUseBlock)
        assert content[0].id == "call_8"

    def test_consume_stream_error_arm_persists_emitted_tool_calls(
        self, capsys,
    ):
        """A stream that ends in error after the model committed to
        complete tool calls keeps the calls in history: dropping them
        would lose the model's committed turn. (Whether the CLI queue
        or execute those calls is a consumer-design face -- the REPL
        persists what happened.)"""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.errors import LLMKitProviderError
        from llmkit.messages import ToolUseBlock
        from llmkit.types import StreamChunk, ToolCall

        state = self._state()
        call = ToolCall(id="call_err", name="halt_check", arguments={})

        def _stream():
            yield StreamChunk(tool_calls=[call], raw={})
            raise LLMKitProviderError("test", None, "boom")

        result = consume_stream(state, _stream(), t0=0.0)
        assert result == ""
        assert len(state.history) == 2
        content = state.history[-1].content
        assert isinstance(content, list)
        assert len(content) == 1
        assert isinstance(content[0], ToolUseBlock)
        assert content[0].id == "call_err"

    def test_consume_stream_keyboard_interrupt_preserves_partial(
        self, capsys
    ):
        """KeyboardInterrupt mid-stream: partial text preserved."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.messages import Role

        state = self._state()

        def _stream():
            from llmkit.types import StreamChunk
            yield StreamChunk(text="partial ", raw={})
            raise KeyboardInterrupt()

        result = consume_stream(state, _stream(), t0=0.0)
        assert result == "partial "
        assert state.history[-1].role == Role.ASSISTANT
        captured = capsys.readouterr()
        assert "[interrupted]" in captured.err

    def test_consume_stream_llmkit_error_preserves_partial(
        self, capsys
    ):
        """LLMKitError mid-stream: error printed, partial preserved."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.errors import LLMKitRateLimitError
        from llmkit.messages import Role

        state = self._state()

        def _stream():
            from llmkit.types import StreamChunk
            yield StreamChunk(text="so far ", raw={})
            raise LLMKitRateLimitError("ollama", 429, "rate limited")

        result = consume_stream(state, _stream(), t0=0.0)
        assert result == "so far "
        assert state.history[-1].role == Role.ASSISTANT
        captured = capsys.readouterr()
        assert "rate limited" in captured.err

    def test_consume_stream_empty_stream_appends_nothing(self, capsys):
        """An empty stream appends NOTHING: an empty assistant turn
        poisons every later turn."""
        from llmkit.cli_helpers.repl import consume_stream

        state = self._state()
        result = consume_stream(
            state, self._stream([]), t0=0.0
        )
        assert result == ""
        assert len(state.history) == 1

    def test_consume_stream_prints_usage_on_final_chunk(
        self, capsys
    ):
        """With show_usage=True, usage line printed on final chunk."""
        from llmkit.cli_helpers.repl import consume_stream

        state = self._state(show_usage=True)
        stream = self._stream([
            {"text": "ok", "finish_reason": "stop",
             "usage": {"input_tokens": 5, "output_tokens": 3},
             "raw": {}},
        ])
        consume_stream(state, stream, t0=0.0)
        captured = capsys.readouterr()
        assert "usage: input=5 output=3" in captured.err

    def test_consume_stream_no_usage_when_flag_off(self, capsys):
        """With show_usage=False, usage line not printed."""
        from llmkit.cli_helpers.repl import consume_stream

        state = self._state(show_usage=False)
        stream = self._stream([
            {"text": "ok", "finish_reason": "stop",
             "usage": {"input_tokens": 5, "output_tokens": 3},
             "raw": {}},
        ])
        consume_stream(state, stream, t0=0.0)
        captured = capsys.readouterr()
        assert "usage:" not in captured.err


class TestPrintNonStreamingTurn:
    """``print_non_streaming_turn``: non-streaming turn finalization."""

    def _state(self, **overrides):
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        defaults = dict(
            history=[Message(Role.USER, "hi")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=None,
            max_tokens=None,
            stream=False,
            client=None,
        )
        defaults.update(overrides)
        return ReplState(**defaults)

    def test_print_non_streaming_turn_appends_to_history(self, capsys):
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.messages import Role
        from llmkit.types import ChatResponse

        state = self._state()
        resp = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama"
        )
        print_non_streaming_turn(state, resp, elapsed_s=0.42)
        assert len(state.history) == 2
        assert state.history[-1].role == Role.ASSISTANT
        assert state.history[-1].content == "ok"

    def test_print_non_streaming_turn_tool_only_persists_blocks(self, capsys):
        """A tool-only response (no text) persists as ToolUseBlocks
        instead of vanishing (text-only persistence would strand the
        queued tool results)."""
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.messages import ToolUseBlock
        from llmkit.types import ChatResponse, ToolCall

        state = self._state()
        resp = ChatResponse(
            text="", model="ollama/llama3.2", provider="ollama",
            tool_calls=[ToolCall(id="call_9", name="get_quote", arguments={"sym": "ACME"})],
        )
        print_non_streaming_turn(state, resp, elapsed_s=0.0)
        assert len(state.history) == 2
        content = state.history[-1].content
        assert isinstance(content, list)
        assert len(content) == 1
        assert isinstance(content[0], ToolUseBlock)
        assert content[0].id == "call_9"
        assert content[0].name == "get_quote"
        assert content[0].input == {"sym": "ACME"}

    def test_print_non_streaming_turn_prints_response(self, capsys):
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.types import ChatResponse

        state = self._state()
        resp = ChatResponse(
            text="the response", model="ollama/llama3.2", provider="ollama"
        )
        print_non_streaming_turn(state, resp, elapsed_s=0.0)
        captured = capsys.readouterr()
        assert "the response" in captured.err

    def test_print_non_streaming_turn_prints_usage_when_enabled(
        self, capsys
    ):
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.types import ChatResponse

        state = self._state(show_usage=True)
        resp = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama",
            usage={"input_tokens": 7, "output_tokens": 2},
        )
        print_non_streaming_turn(state, resp, elapsed_s=0.0)
        captured = capsys.readouterr()
        assert "usage: input=7 output=2" in captured.err

    def test_print_non_streaming_turn_prints_timing_when_enabled(
        self, capsys
    ):
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.types import ChatResponse

        state = self._state(show_timing=True)
        resp = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama"
        )
        print_non_streaming_turn(state, resp, elapsed_s=1.23)
        captured = capsys.readouterr()
        assert "timing: 1.23s" in captured.err

    def test_print_non_streaming_turn_no_usage_when_flag_off(
        self, capsys
    ):
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.types import ChatResponse

        state = self._state(show_usage=False)
        resp = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama",
            usage={"input_tokens": 7, "output_tokens": 2},
        )
        print_non_streaming_turn(state, resp, elapsed_s=0.0)
        captured = capsys.readouterr()
        assert "usage:" not in captured.err


# --- REPL argparse decoupling (ReplState.client, turn signatures) ---

class TestReplStateClientOptional:
    """``ReplState.client`` is typed ``LLMClient | None``.

    The REPL always constructs one with a real client, but the
    annotation must acknowledge the ``None`` state the slash-command
    guards handle (and that tests construct). A regression that
    reverts client to a required ``LLMClient`` breaks these.
    """

    def test_client_defaults_to_none(self):
        from llmkit.cli_state import ReplState
        s = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=None,
            max_tokens=None, stream=False,
        )
        assert s.client is None

    def test_client_accepts_none_explicitly(self):
        from llmkit.cli_state import ReplState
        s = ReplState(
            history=[], image_queue=[], model="ollama/llama3.2",
            show_usage=False, show_timing=False, temperature=None,
            max_tokens=None, stream=False, client=None,
        )
        assert s.client is None


class TestReplTurnSignatures:
    """``consume_stream`` and ``do_user_turn`` dropped the
    ``args: Namespace`` parameter (the last argparse coupling in the
    REPL path). These pins keep the signatures stable."""

    def test_consume_stream_takes_no_args(self):
        import inspect
        from llmkit.cli_helpers.repl import consume_stream
        params = inspect.signature(consume_stream).parameters
        assert "args" not in params
        assert set(params) == {"state", "stream", "t0"}

    def test_do_user_turn_takes_retries_not_args(self):
        import inspect
        from llmkit.cli_helpers.repl import do_user_turn
        params = inspect.signature(do_user_turn).parameters
        assert "args" not in params
        assert "retries" in params


# ---------------------------------------------------------------------------
# CLI temperature guard (drop deprecated sampling on anthropic 4.7+/5.x)
# ---------------------------------------------------------------------------


class TestGuardSamplingParams:
    """The CLI help text promises the CLI refuses to send deprecated
    sampling params on Anthropic 4.7+/5.x; guard_sampling_params makes
    that a pre-call drop with a stderr note instead of a mid-turn
    LLMKitNotSupportedError from the provider pre-flight."""

    def _mk(self, **kw):
        from llmkit.cli_state import ReplState
        return ReplState(history=[], model="mock", client=None, **kw)

    def test_anthropic_deprecated_drops_temperature(self, capsys):
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"temperature": 0.7}
        guard_sampling_params(opts, "anthropic/claude-sonnet-5")
        assert opts == {}
        assert "dropping temperature" in capsys.readouterr().err

    def test_anthropic_deprecated_keeps_max_tokens(self):
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"temperature": 0.7, "max_tokens": 1024}
        guard_sampling_params(opts, "anthropic/claude-opus-4-8")
        assert opts == {"max_tokens": 1024}

    def test_anthropic_legacy_model_untouched(self, capsys):
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"temperature": 0.7}
        guard_sampling_params(opts, "anthropic/claude-sonnet-4-5")
        assert opts == {"temperature": 0.7}
        assert "dropping" not in capsys.readouterr().err

    def test_non_anthropic_untouched(self):
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"temperature": 0.7}
        guard_sampling_params(opts, "openai/gpt-5")
        assert opts == {"temperature": 0.7}

    def test_prefix_boundary_not_misfired(self):
        # claude-sonnet-5x is NOT a boundary-safe match for claude-sonnet-5
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"temperature": 0.7}
        guard_sampling_params(opts, "anthropic/claude-sonnet-5x")
        assert opts == {"temperature": 0.7}

    def test_no_temperature_noop_no_note(self, capsys):
        from llmkit.cli_helpers.model_parsing import guard_sampling_params
        opts = {"max_tokens": 512}
        guard_sampling_params(opts, "anthropic/claude-sonnet-5")
        assert opts == {"max_tokens": 512}
        assert "dropping" not in capsys.readouterr().err


def test_non_utf8_loader_faces_return_none(tmp_path, capsys):
    # UnicodeDecodeError is a ValueError, not an OSError: a binary
    # system or schema file is a caller mistake -- the loader faces
    # return (value, error) with the clean message carried by the
    # error value (the caller prints it), never a traceback.
    from llmkit.cli_helpers.complete import (
        load_complete_system,
        load_format_schema,
    )
    from llmkit.cli_helpers.repl import load_chat_system
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"\xff\xfe not utf-8")

    _schema, _err = load_format_schema(str(blob))
    assert _schema is None
    assert "Error" in _err

    comp = options_for(build_parser().parse_args(
        ["complete", "hi", "--system-file", str(blob)]))
    _system, _err = load_complete_system(comp)
    assert _system is None
    assert "Error" in _err

    chat = options_for(build_parser().parse_args(
        ["chat", "--system-file", str(blob)]))
    _chat_sys, _chat_err = load_chat_system(chat)
    assert _chat_sys is None
    assert _chat_err is not None and "Error" in _chat_err
    assert "Error" in capsys.readouterr().err


class TestEmptyAssistantPoison:
    """An empty assistant turn is never appended and never sent: the
    REPL poison cure."""

    def _state(self, **overrides):
        from llmkit.cli_state import ReplState
        from llmkit.messages import Message, Role
        defaults = dict(
            history=[Message(Role.USER, "hi")],
            image_queue=[],
            model="ollama/llama3.2",
            show_usage=False,
            show_timing=False,
            temperature=None,
            max_tokens=None,
            stream=False,
            client=None,
        )
        defaults.update(overrides)
        return ReplState(**defaults)

    def test_send_gate_strips_a_poisoned_empty_turn(self):
        """do_user_turn sweeps an externally-mutated empty assistant
        row out of the history before the provider call rides."""
        from unittest.mock import MagicMock

        from llmkit.cli_helpers.repl import do_user_turn
        from llmkit.messages import Message, Role
        from llmkit.types import ChatResponse

        state = self._state()
        before = state.history
        state.history.append(Message(Role.ASSISTANT, ""))
        client = MagicMock()
        client.complete.return_value = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama")
        state.client = client
        do_user_turn(state, None, 0.0)
        messages = client.complete.call_args[0][0]
        assert all(
            m.role is not Role.ASSISTANT or m.content for m in messages
        )
        assert state.history is before
        assert state.history[-1].role == Role.ASSISTANT
        assert state.history[-1].content == "ok"

    def test_consume_stream_error_with_no_partial_appends_nothing(self, capsys):
        """A mid-stream error after zero chunks appends NOTHING."""
        from llmkit.cli_helpers.repl import consume_stream
        from llmkit.errors import LLMKitRateLimitError

        state = self._state()

        def _stream():
            raise LLMKitRateLimitError("ollama", 429, "rate limited")
            yield  # pragma: no cover

        result = consume_stream(state, _stream(), t0=0.0)
        assert result == ""
        assert len(state.history) == 1

    def test_print_non_streaming_turn_empty_text_appends_nothing(self, capsys):
        """An empty response text prints blank but appends nothing."""
        from llmkit.cli_helpers.repl import print_non_streaming_turn
        from llmkit.types import ChatResponse

        state = self._state()
        resp = ChatResponse(
            text="", model="ollama/llama3.2", provider="ollama")
        print_non_streaming_turn(state, resp, elapsed_s=0.0)
        assert len(state.history) == 1
        assert capsys.readouterr().err.strip() == ""

    def test_do_user_turn_debug_reraise_prints_and_lives(self, capsys):
        """debug=True shows the traceback, and the loop lives:
        do_user_turn returns instead of propagating."""
        from llmkit.cli_helpers.repl import do_user_turn

        class _Boom:
            def complete(self, *a, **k):
                raise RuntimeError("library bug")

            def complete_stream(self, *a, **k):
                raise RuntimeError("library bug")

        state = self._state(debug=True)
        state.client = _Boom()
        do_user_turn(state, None, 0.0)
        captured = capsys.readouterr()
        assert "RuntimeError" in captured.err
        assert "Traceback" in captured.err


def test_cli_handle_error_type_error_is_internal(capsys):
    """A TypeError is a shape bug inside the library, not user input:
    internal, not the usage bucket."""
    from llmkit.cli_helpers.cli_call import cli_handle_error

    code = cli_handle_error(TypeError("bad shape"))
    assert code == EXIT_INTERNAL_ERROR
    captured = capsys.readouterr()
    assert "TypeError: bad shape" in captured.err


def test_cli_handle_error_debug_maps_then_reraises(capsys):
    """Debug and non-debug print the SAME mapped line; debug adds
    the re-raise. The exit face never depends on the flag."""
    from llmkit.cli_helpers.cli_call import cli_handle_error_debug

    err = TypeError("bad shape")
    with pytest.raises(TypeError, match="bad shape"):
        cli_handle_error_debug(err, True)
    captured = capsys.readouterr()
    assert "TypeError: bad shape" in captured.err


# --- The capped-read door: the primitive's door faces ---


def test_read_capped_file_refuses_a_negative_cap():
    """A negative cap would read past itself by arithmetic (f.read
    treats a negative count as read-everything): refused at the door."""
    from llmkit.cli_helpers.capped_read import read_capped_file

    with pytest.raises(ValueError, match="non-negative"):
        read_capped_file(
            "whatever", -1,
            cannot_read=lambda p, e: "read", over_cap=lambda p, c: "cap")


def test_load_format_schema_over_cap_refuses(tmp_path, monkeypatch):
    """A schema file over the cap rides the capped reader's over-cap
    face, never a full-file read."""
    import llmkit.cli_helpers.capped_read as capped_read
    from llmkit.cli_helpers.complete import load_format_schema

    monkeypatch.setattr(capped_read, "DEFAULT_MAX_TEXT_BYTES", 16)
    big = tmp_path / "schema.json"
    big.write_text("x" * 64, encoding="utf-8")
    schema, err = load_format_schema(str(big))
    assert schema is None
    assert "exceeds the 16 byte cap" in err


def test_read_capped_file_happy_path_and_byte_boundary(tmp_path):
    """The primitive's happy face returns the exact bytes, and the cap
    boundary is byte-exact: ` <= cap reads, cap + 1 refuses."""
    from llmkit.cli_helpers.capped_read import read_capped_file

    payload = b"0123456789abcdef"  # 16 bytes
    f = tmp_path / "f.bin"
    f.write_bytes(payload)
    data, err = read_capped_file(
        str(f), 16,
        cannot_read=lambda p, e: "read", over_cap=lambda p, c: f"cap {c}")
    assert data == payload
    assert err is None
    data, err = read_capped_file(
        str(f), 15,
        cannot_read=lambda p, e: "read", over_cap=lambda p, c: f"cap {c}")
    assert data is None
    assert err == "cap 15"


def test_estimate_file_face_accepts_an_under_cap_file(tmp_path, capsys):
    """The --file happy path still counts: a normal text file rides
    the capped reader unchanged."""
    import llmkit.cli_options as cli_options
    from llmkit.cli_commands import run as cli_run
    from llmkit.cli_parser import build_parser

    f = tmp_path / "small.txt"
    f.write_text("hello token world", encoding="utf-8")
    args = cli_options.options_for(
        build_parser().parse_args(["estimate", "--file", str(f)]))
    assert cli_run.cmd_estimate(args) == 0
    out = capsys.readouterr().out
    assert "tokens" in out


def test_iter_stream_callback_failure_propagates_bare():
    """The caller's own on_text callback faces the caller: a crash in
    it propagates bare from iter_stream -- absorbing it into
    StreamResult.error would report a caller fault (a broken pipe
    from a closed stderr) as a stream failure."""
    from llmkit.cli_helpers.stream import iter_stream
    from llmkit.types import StreamChunk

    def _boom(_text):
        raise BrokenPipeError()

    def _stream():
        yield StreamChunk(text="hello", raw={})

    with pytest.raises(BrokenPipeError):
        iter_stream(_stream(), on_text=_boom)

    # A stream-side fault still rides the carried contract.
    def _bad_stream():
        yield StreamChunk(text="x", raw={})
        raise RuntimeError("boom")

    def _ok(_text):
        pass

    res = iter_stream(_bad_stream(), on_text=_ok)
    assert isinstance(res.error, RuntimeError)
    assert res.text == "x"

    # A stream whose own iteration face raises (or a malformed chunk
    # whose processing raises) is the stream's face: carried.
    class _BadIter:
        def __iter__(self):
            raise RuntimeError("iter face")

    res2 = iter_stream(_BadIter(), on_text=_ok)
    assert isinstance(res2.error, RuntimeError)

    res3 = iter_stream([object()], on_text=_ok)
    assert isinstance(res3.error, AttributeError)
    assert res3.text == ""

    # A KeyboardInterrupt riding the stream's own iter face is the
    # stream's face too: carried, never bare.
    class _KIIter:
        def __iter__(self):
            raise KeyboardInterrupt()

    res4 = iter_stream(_KIIter(), on_text=_ok)
    assert isinstance(res4.error, KeyboardInterrupt)

    # A malformed chunk whose processing raises StopIteration must
    # NOT read as clean EOF: it is a carried fault.
    class _SIEvader:
        @property
        def text(self):
            raise StopIteration()

    res5 = iter_stream([_SIEvader()], on_text=_ok)
    assert isinstance(res5.error, StopIteration)
    assert res5.final_chunk is None


def test_load_format_schema_refuses_non_object(tmp_path):
    """A JSON array, string, number or null parses but is not a
    schema: the loader refuses with the immediate usage face, never
    a deep provider-side shape error."""
    from llmkit.cli_helpers.complete import load_format_schema

    blob = tmp_path / "schema.json"
    blob.write_text("[1, 2]", encoding="utf-8")
    schema, err = load_format_schema(str(blob))
    assert schema is None
    assert "must hold a JSON object" in err


def test_render_vectors_table_strict_pairing(tmp_path, capsys):
    """The vectors renderer pairs strictly: a length mismatch raises
    (the CLI edges pre-check with their own usage face; this pins the
    renderer's own floor against a future silent truncation)."""
    from llmkit.cli_helpers.output import render_vectors_table

    import pytest

    with pytest.raises(ValueError):
        render_vectors_table(["a", "b"], [[0.1], [0.2], [0.3]])


def test_provider_entry_lines_degrade_on_malformed_entry(monkeypatch):
    """A malformed registry entry renders a placeholder line instead
    of raising at the listing edge."""
    from llmkit.cli_helpers import provider_listing

    monkeypatch.setattr(
        provider_listing, "list_providers",
        lambda: [
            {"key": "openai", "is_stub": False, "reason": None},
            {"is_stub": True, "reason": None},  # missing 'key'
        ],
    )
    lines = provider_listing.provider_entry_lines()
    assert lines[0] == f"  {'openai':12s}  implemented"
    assert lines[1] == "  <malformed registry entry>"


def test_print_vectors_json_refuses_non_native_elements(capsys):
    """The embed faces' default JSON print maps a non-JSON-native
    vector element to the typed internal exit, never a traceback."""
    from llmkit.cli_commands.run import _print_vectors_json
    from llmkit.cli_helpers.cli_call import EXIT_INTERNAL_ERROR, EXIT_OK

    assert _print_vectors_json([[1.0, 2.0]]) == EXIT_OK
    assert _print_vectors_json([[object()]]) == EXIT_INTERNAL_ERROR
    assert "cannot serialize vectors" in capsys.readouterr().err
