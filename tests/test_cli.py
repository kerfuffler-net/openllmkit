"""Tests for the ``llmkit`` CLI.

Covers:
  * top-level help and version
  * ``providers`` lists known providers
  * ``complete`` end-to-end via the ``llmkit`` entry point, with a
    mock LLMClient injected via monkey-patching
  * ``complete --json`` produces JSON on stdout
  * ``complete`` with a non-prefixed model fails with exit 2
  * ``embed`` end-to-end (default JSON, --text table)
  * ``embed`` against an embedding-incapable provider surfaces the
    hint via the LLMKitError message
  * slash-command parsing (the bits that don't need prompt_toolkit)
  * env-var handling: LLMKIT_MODEL, LLMKIT_EMBED_MODEL,
    LLMKIT_PROVIDER, OLLAMA_BASE_URL, ANTHROPIC_API_KEY
"""

from __future__ import annotations
from llmkit.cli_options import options_for  # noqa: F401
from llmkit.cli_options import (ChatOptions, CompleteOptions, EmbedImagesOptions, EmbedOptions, ModelsOptions, ProviderOptions)  # noqa: F401

import json
import subprocess
import sys

import httpx
import pytest
from unittest.mock import MagicMock
pytestmark = pytest.mark.usefixtures("_mock_env")


# The tests assume ``llmkit[cli]`` is installed.
# Spawn the CLI via ``python -m llmkit`` (spec 200) --
# works from any interpreter and any source checkout, no pip-install
# step and no assumption that a console script sits next to the
# interpreter (the old ``Path(sys.executable).parent / "llmkit"``
# broke on hosts where /usr/bin/llmkit was never installed).
LLMKIT_CMD = [sys.executable, "-m", "llmkit"]


# ---------------------------------------------------------------------------
# Top-level help / version
# ---------------------------------------------------------------------------

def _run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run the llmkit CLI as a subprocess. Returns the CompletedProcess."""
    import os
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(
        [*LLMKIT_CMD, *args],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=30,
    )


class TestTopLevel:
    def test_help_exits_zero(self):
        result = _run_cli("--help")
        assert result.returncode == 0
        assert "usage:" in result.stdout
        assert "chat" in result.stdout
        assert "complete" in result.stdout
        assert "embed" in result.stdout

    def test_version_flag(self):
        import llmkit
        result = _run_cli("--version")
        assert result.returncode == 0
        assert "llmkit" in result.stdout
        assert llmkit.__version__ in result.stdout

    def test_version_subcommand(self):
        result = _run_cli("version")
        assert result.returncode == 0
        assert "llmkit" in result.stdout


# ---------------------------------------------------------------------------
# `providers`
# ---------------------------------------------------------------------------

class TestProviders:
    def test_lists_all_known_providers(self):
        result = _run_cli("providers")
        assert result.returncode == 0
        # Implemented.
        assert "ollama" in result.stdout
        assert "anthropic" in result.stdout
        assert "openai" in result.stdout
        # No stub providers; add assertions here when
        # a new stub is declared.


# ---------------------------------------------------------------------------
# `models`
# ---------------------------------------------------------------------------

class TestModels:
    def test_default_provider_mock(self):
        # Default provider is 'mock'.
        # 'llmkit models' should succeed and return the 4 mock models.
        result = _run_cli("models")
        assert result.returncode == 0
        assert "helmsman" in result.stdout
        assert "navigator" in result.stdout
        assert "lookout" in result.stdout
        assert "compass" in result.stdout

    def test_anthropic_uses_live_endpoint(self, monkeypatch):
        """Anthropic's list_models() hits /v1/models, not a hard-coded list.

        We mock the response so the test doesn't need a real key.
        """
        import respx
        # Mock the call to /v1/models with a realistic response shape.
        from llmkit import LLMClient
        client = LLMClient()
        # The provider is lazy-loaded; pre-warm with a mock.
        from llmkit.providers.anthropic import AnthropicProvider
        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={
                    "data": [
                        {"id": "claude-sonnet-5"},
                        {"id": "claude-haiku-4-5-20251001"},
                    ],
                    "has_more": False,
                },
            )
            ap = AnthropicProvider(api_key="***")
            models = ap.list_models()
        assert "claude-sonnet-5" in models
        assert "claude-haiku-4-5-20251001" in models
        # Confirm it's account-specific: hard-coded older model names
        # from the old curated list should NOT be present unless
        # they're in the live response.
        assert "claude-opus-4-20250514" not in models
        client.close()


# ---------------------------------------------------------------------------
# `complete` (via subprocess with mock injection)
# ---------------------------------------------------------------------------

class TestComplete:
    """End-to-end ``complete`` with a mock LLMClient.

    We can't easily inject a mock from outside the subprocess, so we
    exercise ``cmd_complete`` directly via in-process calls. This is
    a unit-level test of the CLI handler; the subprocess path is
    covered by the simpler tests above.
    """

    def test_text_output(self, monkeypatch):
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        # Build a real LLMClient with mocks for both providers.
        client = LLMClient()
        canned = ChatResponse(
            text="42",
            model="ollama/llava",
            provider="ollama",
            usage={"input_tokens": 5, "output_tokens": 1},
            finish_reason="stop",
        )
        mock = MockLLMProvider(responses={"complete": canned})
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        # Monkey-patch _build_client so the CLI uses our mock.
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # Build the args namespace the way argparse would.
        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="What is 2+2?", images=[], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)

        rc = cmd_complete(args)
        assert rc == 0

    def test_complete_content_is_list_even_without_images(
        self, monkeypatch
    ):
        # ``content`` is always a list[ContentBlock]: the
        # Message dataclass accepts a bare str, but list is
        # the canonical shape, downstream provider
        # serialization assumes a list, and cmd_chat does the
        # same.
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.messages import TextBlock
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        canned = ChatResponse(
            text="ok",
            model="ollama/llava",
            provider="ollama",
            usage={"input_tokens": 1, "output_tokens": 1},
        )
        mock = MockLLMProvider(responses={"complete": canned})
        client.swap_provider("ollama", mock)

        captured_messages: list = []
        original_complete = mock.complete
        def _capture(request):
            captured_messages.append(request.messages)
            return original_complete(request)
        mock.complete = _capture

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="hello", images=[], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        # The single user message is at index 0; its content
        # is a list of [TextBlock] (NOT a raw str).
        assert len(captured_messages) == 1
        msg = captured_messages[0][0]
        assert isinstance(msg.content, list)
        assert len(msg.content) == 1
        assert isinstance(msg.content[0], TextBlock)
        assert msg.content[0].text == "hello"

    def test_json_output(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        canned = ChatResponse(
            text="hello world",
            model="ollama/llava",
            provider="ollama",
            usage={"input_tokens": 3, "output_tokens": 2},
        )
        mock = MockLLMProvider(responses={"complete": canned})
        client.swap_provider("ollama", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=True, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        # The JSON went to stdout and is parseable.
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["text"] == "hello world"
        assert payload["model"] == "ollama/llava"
        assert payload["provider"] == "ollama"

    def test_no_prefix_model_raises(self, monkeypatch, capsys):
        from llmkit.cli_commands.run import cmd_complete

        # The CLI passes mock defaults explicitly. No model in
        # args, no LLMKIT_MODEL env, and the inline value "oops" has
        # no provider prefix -- _split_model rejects it (ValueError),
        # which the CLI maps to a usage error. It does
        # NOT fall through to the mock default; prefixless strings
        # never route (spec 070).
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)

        args = CompleteOptions(config=ProviderOptions(model="oops", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        # Bad model string = usage error (rc=2), not provider error.
        assert rc == 2
        captured = capsys.readouterr()
        assert "provider prefix" in captured.err

    def test_too_many_images_raises(self, monkeypatch, capsys):
        from llmkit.cli_commands.run import cmd_complete

        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="hi", images=["a.png", "b.png", "c.png", "d.png", "e.png"], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 2
        captured = capsys.readouterr()
        assert "too many images" in captured.err

    def test_image_content_built_with_textblock_first(self, monkeypatch, tmp_path, capsys):
        """The ``cmd_complete`` path that builds
        ``content=[TextBlock, *image_blocks]`` from a user prompt
        plus a single image should produce a 2-block list with
        the TextBlock first, the ImageBlock second: the order a
        future refactor must not change silently."""
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.messages import ImageBlock, TextBlock
        from llmkit import cli_client

        # Real PNG bytes (1x1 transparent) so ImageBlock loads.
        png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
            b"\x00\x00\x00\rIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01"
            b"\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        img_path = tmp_path / "test.png"
        img_path.write_bytes(png)

        # Capture the messages passed to client.complete().
        client = LLMClient()
        captured_messages = []
        def _capture_complete(messages, **_kw):
            captured_messages.extend(messages)
            from llmkit.types import ChatResponse
            return ChatResponse(text="ok", model="ollama/llava", provider="ollama")
        monkeypatch.setattr(client, "complete", _capture_complete)
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="What is in this image?", images=[str(img_path)], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        assert len(captured_messages) == 1
        msg = captured_messages[0]
        assert isinstance(msg.content, list)
        assert len(msg.content) == 2
        assert isinstance(msg.content[0], TextBlock)
        assert msg.content[0].text == "What is in this image?"
        assert isinstance(msg.content[1], ImageBlock)
        assert msg.content[1].media_type == "image/png"

    def test_anthropic_embed_hint_propagates(self, monkeypatch, capsys):
        """The CLI surfaces LLMKitNotSupportedError.hint in the user-facing message."""
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_embed
        from llmkit.providers.anthropic import AnthropicProvider

        client = LLMClient()
        client.swap_provider("anthropic", AnthropicProvider(api_key="***"))

        from llmkit import cli_client
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = EmbedOptions(config=ProviderOptions(embed_model="anthropic/claude-sonnet-4-20250514", ollama_base_url=None), texts=["alpha"], text=False, debug=False)
        rc = cmd_embed(args)
        assert rc == 1
        captured = capsys.readouterr()
        # The hint is part of the LLMKitNotSupportedError's __str__.
        assert "does not support embeddings" in captured.err
        assert "ollama" in captured.err or "openai" in captured.err


class TestKeyboardInterruptInStream:
    """Ctrl-C mid-stream returns cleanly, no traceback.

    We patch the MockLLMProvider's ``complete_stream`` to raise
    KeyboardInterrupt on the first iteration, and confirm the CLI
    surfaces a clean interrupt for both the one-shot and REPL paths.
    """

    def test_complete_with_system_file(self, monkeypatch, tmp_path):
        # Exercises the
        # ``--system-file PATH`` code path. The fix is
        # the missing import; this test verifies the
        # end-to-end path works (catches the case where
        # the import is added but the call site is
        # broken, or vice versa).
        from llmkit import cli_client
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete

        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))

        # Mock the LLMClient so we don't make a real API call.
        mock = MagicMock()
        mock.complete.return_value = MagicMock(
            text="ok", usage=None, finish_reason="stop",
            model="ollama/llama3.2", provider="ollama", raw={},
        )
        client = LLMClient()
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # Write a system message to a temp file.
        sysmsg_file = tmp_path / "system.txt"
        sysmsg_file.write_text("be terse")

        args = CompleteOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=str(sysmsg_file), temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        # The mock was called; the system message from the
        # file was used.
        mock.complete.assert_called_once()
        call_messages = mock.complete.call_args[0][0].messages
        assert call_messages[0].role.value == "system"
        assert call_messages[0].content == "be terse"

    def test_chat_image_cap_enforced(self, monkeypatch, tmp_path, capsys):
        # The spec says "chat and complete accept up to 4
        # images." cmd_chat enforces the same Cap as
        # cmd_complete in the image pre-load loop: on the
        # fifth, it returns EXIT_USAGE_ERROR and prints the
        # error message.
        from llmkit import cli_client
        from llmkit.cli_commands.chat import cmd_chat

        # Mock _build_client so the CLI doesn't try to
        # make a real connection.
        client = MagicMock()
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # 5 image files (exceeds the 4-image cap).
        imgs = []
        for i in range(5):
            p = tmp_path / f"img{i}.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 100)
            imgs.append(str(p))

        args = ChatOptions(config=ProviderOptions(model="ollama/llama3.2"), system=None, system_file=None, image=imgs, temperature=None, max_tokens=None, stream=False)
        rc = cmd_chat(args)
        # EXIT_USAGE_ERROR (2), not EXIT_OK (0) and not
        # a crash.
        assert rc == 2
        captured = capsys.readouterr()
        assert "too many images" in captured.err
        assert "hard cap is 4" in captured.err

    def test_embed_default_model_mock_compass(self, monkeypatch, capsys):
        # The CLI passes mock defaults explicitly: the mock
        # provider is auto-constructed by LLMClient() via the provider
        # registry when default_provider="mock". Clear the session
        # env vars so the test exercises the no-env default path.
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        from llmkit import cli_client
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_embed
        from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR

        client = LLMClient(
            default_provider="mock",
            default_model="mock/helmsman",
            default_embed_model="mock/compass",
        )
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = EmbedOptions(config=ProviderOptions(embed_model=None, ollama_base_url=None, openai_base_url=None, openai_organization=None, anthropic_base_url=None), texts=["hello"], text=False, debug=False)
        # The mock fallback
        # is REMOVED -- no --embed-model and no env is a usage error
        # (fail-closed like cmd_complete), never synthetic embeddings
        # under an explicitly-selected provider. The mock stays
        # reachable via an explicit --embed-model mock/compass.
        rc = cmd_embed(args)
        assert rc == EXIT_USAGE_ERROR
        captured = capsys.readouterr()
        assert "--model is required" in captured.err

    def test_embed_has_all_provider_flags(self):
        # environment.md claims all provider flags are
        # available on embed; _add_provider_flags must add
        # all of them.
        import argparse
        from llmkit.cli_parser import add_provider_flags as _add_provider_flags
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd")
        p_embed = sub.add_parser("embed")
        _add_provider_flags(p_embed, model_dest="embed_model")
        # Parse a no-op command and verify all the flags
        # are reachable.
        # The --anthropic-api-key/--openai-api-key/
        # --gemini-api-key flags must NOT exist: CLI flags
        # leak credentials via shell history and process
        # listings; the env-var path is the credential
        # channel.
        ns = p_embed.parse_args([
            "--ollama-base-url", "http://x:11434",
            "--anthropic-base-url", "https://anthropic.example",
            "--openai-base-url", "https://openai.example",
            "--openai-organization", "org",
        ])
        assert ns.ollama_base_url == "http://x:11434"
        assert ns.anthropic_base_url == "https://anthropic.example"
        assert ns.openai_base_url == "https://openai.example"
        assert ns.openai_organization == "org"
        assert ns.embed_model is None

    def _patched_mock(self):
        from llmkit.types import StreamChunk
        from llmkit.providers.mock import MockLLMProvider

        def _raise_immediately(*a, **kw):
            def _gen():
                yield StreamChunk(text="partial ", raw={})
                raise KeyboardInterrupt()
            return _gen()
        mock = MockLLMProvider()
        mock.complete_stream = _raise_immediately
        return mock

    def test_one_shot_stream_ctrl_c_returns_ok(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete

        client = LLMClient()
        mock = self._patched_mock()
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, stream=True, debug=False)
        rc = cmd_complete(args)
        # An interrupted process exits non-zero (130, the
        # standard SIGINT code) so CI/CD pipelines can
        # distinguish a successful run from an interrupted
        # one.
        assert rc == 130
        captured = capsys.readouterr()
        assert "[interrupted]" in captured.err

    def test_repl_stream_ctrl_c_continues(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.chat import cmd_chat

        client = LLMClient()
        mock = self._patched_mock()
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # Force input() fallback.
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "prompt_toolkit" or name.startswith("prompt_toolkit."):
                raise ImportError("test: no prompt_toolkit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        inputs = iter(["/stream on", "say hi", "/quit"])
        monkeypatch.setattr("builtins.input", lambda *a, **k: next(inputs))

        args = ChatOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), system=None, system_file=None, image=[], temperature=0.0, max_tokens=None, show_usage=False, show_timing=False, debug=False)
        rc = cmd_chat(args)
        # REPL should still exit cleanly.
        assert rc == 0
        captured = capsys.readouterr()
        assert "[interrupted]" in captured.err


# ---------------------------------------------------------------------------
# Slash-command parsing (no I/O)
# ---------------------------------------------------------------------------

class TestSlashCommands:
    """Pure-Python tests of ``_handle_slash_command``.

    These don't need a real LLMClient. The state dict is built
    manually; we exercise the parser and the state-mutating
    semantics.
    """

    def _state(self):
        return _make_state()

    def _args(self):
        return _make_args()


class TestProvidersSlashCommand:
    """``/providers`` -- list registered providers in the REPL."""

    def _state(self):
        return _make_state()

    def _args(self):
        return _make_args()

    def test_providers_lists_all_known(self, capsys):
        from llmkit.cli_slash import handle_slash_command

        s = self._state()
        result = handle_slash_command("/providers", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # All three real providers are listed.
        assert "ollama" in captured.err
        assert "anthropic" in captured.err
        assert "openai" in captured.err
        # All are implemented (no stubs).
        for prov in ("ollama", "anthropic", "openai"):
            assert f"  {prov}" in captured.err
            assert "implemented" in captured.err

    def test_model_with_prefix(self):
        from llmkit.cli_slash import handle_slash_command
        from llmkit.models import ModelInfo
        from llmkit.providers.mock import MockLLMProvider
        s = self._state()
        # /model validates against the provider's served list
        # (list_models_full), never the bundled data file -- the canned
        # row pins the served path hermetically (a real client would
        # couple this unit test to the live /v1/models face). The
        # prefix split and the commit-on-served-id are the laws under
        # test.
        canned = ModelInfo(
            id="canned-sonnet",
            provider="mock",
            family="mock",
            display_name="Canned Sonnet",
            context_window=128_000,
            max_output_tokens=8192,
            capabilities={"completion": True},
        )
        mock = MockLLMProvider(responses={"list_models_full": [canned]})
        s.client.swap_provider("anthropic", mock)
        result = handle_slash_command("/model anthropic/canned-sonnet", s)
        assert result.handled and not result.should_quit
        assert s.model == "anthropic/canned-sonnet"

    def test_model_without_prefix_rejected(self, capsys):
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        result = handle_slash_command("/model oops", s)
        assert result.handled and not result.should_quit
        # Model unchanged.
        assert s.model == "ollama/llama3.2"
        captured = capsys.readouterr()
        assert "provider prefix" in captured.err

    def test_model_rollback_on_capability_rejection(self, monkeypatch, capsys):
        # A failed capability check must roll back the model change. Previously the rollback line was a no-op that
        # read back the just-set value, leaving an embed-only model
        # active for subsequent REPL turns.
        from llmkit.cli_slash import handle_slash_command
        from llmkit.cli_helpers.capability import check_model_capability
        monkeypatch.setattr(
            check_model_capability,
            "__defaults__",
            (False, "test rejection"),
        )
        # We need a callable that returns the tuple unconditionally,
        # since check_model_capability takes (model, capability, client).
        def _always_fail(model, capability, client):
            return (False, "test rejection")
        monkeypatch.setattr(
            "llmkit.cli_slash.check_model_capability", _always_fail
        )
        s = self._state()
        prior = s.model
        prior_provider = s.client._providers.get("ollama")
        result = handle_slash_command(
            "/model ollama/nomic-embed-text", s
        )
        assert result.handled and not result.should_quit
        # The model must roll back to the prior one.
        assert s.model == prior
        # The previously-cached provider instance must be restored.
        assert s.client._providers.get("ollama") is prior_provider
        captured = capsys.readouterr()
        assert "test rejection" in captured.err

    def test_model_provider_cache_survives_rejection(self, monkeypatch):
        # A previously-built provider for the rejected
        # key should still be in the cache after the rollback, not
        # forced through a rebuild on the next call.
        from llmkit.cli_slash import handle_slash_command

        def _always_fail(model, capability, client):
            return (False, "test rejection")
        monkeypatch.setattr("llmkit.cli_slash.check_model_capability", _always_fail)
        s = self._state()
        sentinel = object()
        s.client.swap_provider("ollama", sentinel)
        handle_slash_command(
            "/model ollama/nomic-embed-text", s
        )
        assert s.client._providers.get("ollama") is sentinel

    def test_model_cross_provider_rollback_preserves_old_provider(self, monkeypatch):
        #
        # On a rejected capability check the OLD provider's cache
        # entry survives (the rollback restores it); the
        # same-provider face rides
        # test_model_provider_cache_survives_rejection -- this test
        # covers the cross-provider case.
        #
        # What we assert: after a cross-provider /model attempt
        # that fails the capability check, BOTH provider caches
        # are intact (no unnecessary round-trip, no clear). This
        # is a wasted-work guard, not a state-corruption one: the
        # caches are correct either way, so the test guards
        # against re-introducing the round-trip.
        from llmkit.cli_slash import handle_slash_command

        def _always_fail(model, capability, client):
            return (False, "test rejection")
        monkeypatch.setattr("llmkit.cli_slash.check_model_capability", _always_fail)
        s = self._state()
        # Active model is anthropic, with a sentinel provider built.
        s.model = "anthropic/claude-haiku-4-5-20251001"
        anthropic_sentinel = object()
        s.client.swap_provider("anthropic", anthropic_sentinel)
        ollama_sentinel = object()
        s.client.swap_provider("ollama", ollama_sentinel)

        result = handle_slash_command(
            "/model ollama/llama3.2", s
        )
        assert result.handled and not result.should_quit
        # 1. Model rolled back to the prior one.
        assert s.model == "anthropic/claude-haiku-4-5-20251001"
        # 2. The old (anthropic) provider cache entry is intact.
        assert s.client._providers.get("anthropic") is anthropic_sentinel
        # 3. The other (ollama) provider cache entry is intact.
        #    Pre-fix, the code would have called
        #    ``client.invalidate_provider("ollama")`` (using the
        #    wrong key) which would have cleared the ollama
        #    sentinel -- the round-trip via swap_provider would
        #    then re-set it, but the wasted work and the wrong
        #    key derivation were the bug.
        assert s.client._providers.get("ollama") is ollama_sentinel

    def test_temperature_set(self):
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        result = handle_slash_command("/temperature 0.5", s)
        assert result.handled and not result.should_quit
        assert s.temperature == 0.5

    def test_temperature_bad_value_no_change(self):
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        result = handle_slash_command("/temperature abc", s)
        assert result.handled and not result.should_quit
        assert s.temperature == 0.0

    def test_clear_keeps_history(self, capsys):
        """``/clear`` clears the SCREEN, not the history.

        The history is preserved across a screen clear; use
        ``/clear-history`` to wipe the conversation.
        """
        from llmkit.cli_slash import handle_slash_command
        from llmkit import Message, Role
        s = self._state()
        s.history.extend([
            Message(Role.USER, "hi"),
            Message(Role.ASSISTANT, "hello"),
        ])
        before = len(s.history)
        result = handle_slash_command("/clear", s)
        assert result.handled and not result.should_quit
        # History is unchanged after a screen clear.
        assert len(s.history) == before
        # The ANSI escape sequence went to stderr.
        captured = capsys.readouterr()
        assert "\x1b[2J" in captured.err
        assert "\x1b[H" in captured.err

    def test_clear_history_wipes_conversation(self):
        """``/clear-history`` wipes the conversation, keeps system message."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit import Message, Role
        s = self._state()
        s.history.extend([
            Message(Role.USER, "hi"),
            Message(Role.ASSISTANT, "hello"),
            Message(Role.USER, "how are you?"),
        ])
        result = handle_slash_command("/clear-history", s)
        assert result.handled and not result.should_quit
        assert len(s.history) == 1
        assert s.history[0].role == Role.SYSTEM

    def test_quit_returns_quit(self):
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        for cmd in ("/quit", "/exit", "/q"):
            result = handle_slash_command(cmd, s)
            assert result.handled and result.should_quit, f"{cmd} should signal quit"

    def test_help_returns_handled(self, capsys):
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        result = handle_slash_command("/help", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "/model" in captured.err
        assert "/quit" in captured.err

    def test_unknown_command_rejected_not_fallthrough(self, capsys):
        """Unknown slash commands are REJECTED, not sent to the model.

        This is a behavior change: previously, an unknown /foo would
        fall through to be treated as a user message. Now it's
        rejected with a clear error. Slash commands that the REPL
        doesn't recognize are not user input.
        """
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        result = handle_slash_command("/garbage", s)
        # Handled (True) -- so the REPL does NOT fall through to send
        # the unknown command to the model.
        assert result.handled
        # Not a quit.
        assert not result.should_quit
        # An error message was printed to stderr.
        captured = capsys.readouterr()
        assert "Unknown command" in captured.err
        assert "/garbage" in captured.err

    def test_history_prints(self, capsys):
        from llmkit.cli_slash import handle_slash_command
        from llmkit import Message, Role
        s = self._state()
        s.history.extend([Message(Role.USER, "hi")])
        result = handle_slash_command("/history", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "[system]" in captured.err
        assert "[user]" in captured.err

    def test_image_queue(self, tmp_path, capsys):
        from llmkit.cli_slash import handle_slash_command
        from llmkit.messages import ImageBlock
        # Create a tiny valid PNG.
        from PIL import Image as PILImage
        p = tmp_path / "tiny.png"
        PILImage.new("RGB", (10, 10), color="red").save(p)

        s = self._state()
        result = handle_slash_command(f"/image {p}", s)
        assert result.handled and not result.should_quit
        assert len(s.image_queue) == 1
        assert isinstance(s.image_queue[0], ImageBlock)

        # /images lists them.
        result = handle_slash_command("/images", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # The first call (the /image add) printed to stderr too.
        # We can check that the queued image showed up in /images output.
        assert "<" in captured.err  # the block size line

    def test_oversize_image_rejected(self, tmp_path, capsys, monkeypatch):
        # A file larger than MAX_IMAGE_BYTES must be rejected
        # at the CLI layer before being slurped into memory.
        # Three image-read sites are tested (--image, REPL
        # pre-load, /image).
        from llmkit.cli_slash import handle_slash_command
        from llmkit.cli_commands.run import cmd_complete
        # Import from the canonical location:
        # llmkit.cli_helpers.images (not re-exported from
        # llmkit.cli).

        # Make MAX_IMAGE_BYTES small enough that even a tiny PNG
        # exceeds the cap, without writing 20+ MB of bytes.
        monkeypatch.setattr("llmkit.cli_helpers.images.MAX_IMAGE_BYTES", 100)

        big = tmp_path / "big.png"
        big.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 200)  # 209 bytes > 100

        # --image path: cmd_complete must reject and return
        # EXIT_USAGE_ERROR (2). It must NOT crash or OOM.
        args = CompleteOptions(config=ProviderOptions(model="ollama/llava", ollama_base_url=None), prompt="hi", images=[str(big)], system=None, system_file=None, temperature=0.0, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 2
        captured = capsys.readouterr()
        assert "hard cap" in captured.err
        assert str(big) in captured.err

        # /image path: _handle_slash_command must reject and
        # leave the image_queue unchanged.
        s = self._state()
        result = handle_slash_command(f"/image {big}", s)
        assert result.handled and not result.should_quit
        assert s.image_queue == []
        captured2 = capsys.readouterr()
        assert "hard cap" in captured2.err

    def test_undersize_image_accepted(self, tmp_path, capsys, monkeypatch):
        # Sanity check: an image under the cap still works.
        # Same small-cap trick as the oversize test.
        from llmkit.cli_slash import handle_slash_command
        from llmkit.messages import ImageBlock

        monkeypatch.setattr("llmkit.cli_helpers.images.MAX_IMAGE_BYTES", 1024 * 1024)
        # Tiny PNG header (1x1 transparent).
        png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
            b"\x00\x00\x00\rIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01"
            b"\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        small = tmp_path / "small.png"
        small.write_bytes(png)
        s = self._state()
        result = handle_slash_command(f"/image {small}", s)
        assert result.handled and not result.should_quit
        assert len(s.image_queue) == 1
        assert isinstance(s.image_queue[0], ImageBlock)


class TestReplLoop:
    """End-to-end REPL exercise with a mock LLMClient and mocked input.

    The REPL's readline path uses prompt_toolkit if available; in
    tests we force the input() fallback by monkey-patching prompt
    to raise ImportError for the duration of the test.
    """

    def test_repl_help_then_quit(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.chat import cmd_chat
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        # Build the mock client.
        client = LLMClient()
        canned = ChatResponse(
            text="42", model="ollama/llama3.2", provider="ollama",
            usage={"input_tokens": 5, "output_tokens": 1},
        )
        mock = MockLLMProvider(responses={"complete": canned})
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # Force the input() fallback by making prompt_toolkit unavailable.
        # Easiest: monkey-patch the module-level import inside _readline.
        # The function does a runtime import; we make it fail.
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "prompt_toolkit" or name.startswith("prompt_toolkit."):
                raise ImportError("test: no prompt_toolkit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        # Feed the REPL: /help, a question, /quit.
        inputs = iter(["/help", "What is 2+2?", "/quit"])
        monkeypatch.setattr("builtins.input", lambda *a, **k: next(inputs))

        args = ChatOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), system=None, system_file=None, image=[], temperature=0.0, max_tokens=None, show_usage=False, show_timing=False, debug=False)
        rc = cmd_chat(args)
        assert rc == 0

    def test_repl_stream_toggle_then_call(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.chat import cmd_chat
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        # Use the default MockLLMProvider.complete_stream (yields
        # "hello " + "world" with finish_reason="stop", records the
        # call to self.calls).
        mock = MockLLMProvider()
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        # Force input() fallback.
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "prompt_toolkit" or name.startswith("prompt_toolkit."):
                raise ImportError("test: no prompt_toolkit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        inputs = iter(["/stream on", "say hi", "/quit"])
        monkeypatch.setattr("builtins.input", lambda *a, **k: next(inputs))

        args = ChatOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), system=None, system_file=None, image=[], temperature=0.0, max_tokens=None, show_usage=False, show_timing=False, debug=False)
        rc = cmd_chat(args)
        assert rc == 0
        # The streamed text went to stderr; the toggle and timing
        # lines went there too. We assert the toggle printed and the
        # streaming path produced a recorded call.
        captured = capsys.readouterr()
        assert "stream: True" in captured.err
        assert "Mock response from llama3.2" in captured.err
        # The mock's calls list should have one complete_stream call
        # and no complete call.
        kinds = [c.method for c in mock.calls]
        assert "complete_stream" in kinds
        assert "complete" not in kinds

    def test_repl_stream_off_uses_complete(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.chat import cmd_chat
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        canned = ChatResponse(
            text="ok", model="ollama/llama3.2", provider="ollama",
            usage={"input_tokens": 1, "output_tokens": 1},
        )
        mock = MockLLMProvider(responses={"complete": canned})
        client.swap_provider("ollama", mock)
        client.swap_provider("anthropic", mock)

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "prompt_toolkit" or name.startswith("prompt_toolkit."):
                raise ImportError("test: no prompt_toolkit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        inputs = iter(["hi", "/quit"])
        monkeypatch.setattr("builtins.input", lambda *a, **k: next(inputs))

        args = ChatOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), system=None, system_file=None, image=[], temperature=0.0, max_tokens=None, show_usage=False, show_timing=False, debug=False)
        rc = cmd_chat(args)
        assert rc == 0
        # Default stream_mode is False; the mock recorded a complete call.
        kinds = [c.method for c in mock.calls]
        assert "complete" in kinds



# ---------------------------------------------------------------------------
# Env-var handling (LLMKIT_* namespace)
# ---------------------------------------------------------------------------

class TestEnvVars:
    """The CLI uses LLMKIT_*. Tests pin this behavior.

    These exercise the env-reading paths in ``resolve_model`` and
    ``_build_client`` indirectly. Full end-to-end would require a
    real provider; we trust those tests to the llmkit test suite.
    """

    def test_resolve_model_chat(self, monkeypatch):
        from llmkit.cli_client import resolve_model
        monkeypatch.setenv("LLMKIT_MODEL", "anthropic/claude-sonnet-4-20250514")
        args = ProviderOptions(model=None, embed_model=None)
        assert resolve_model(args, capability="complete") == "anthropic/claude-sonnet-4-20250514"

    def test_resolve_model_embed(self, monkeypatch):
        from llmkit.cli_client import resolve_model
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "ollama/nomic-embed-text")
        args = ProviderOptions(model=None, embed_model=None)
        assert resolve_model(args, capability="embed") == "ollama/nomic-embed-text"

    def test_arg_overrides_env(self, monkeypatch):
        from llmkit.cli_client import resolve_model
        monkeypatch.setenv("LLMKIT_MODEL", "ollama/llava")
        args = ProviderOptions(model="anthropic/claude-sonnet-4-20250514", embed_model=None)
        # The --model flag wins.
        assert resolve_model(args, capability="complete") == "anthropic/claude-sonnet-4-20250514"

    def test_no_model_anywhere_returns_none(self, monkeypatch):
        from llmkit.cli_client import resolve_model
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        args = ProviderOptions(model=None, embed_model=None)
        assert resolve_model(args, capability="complete") is None
        assert resolve_model(args, capability="embed") is None


class TestTemperatureDefault:
    """The CLI default for --temperature is None (don't send).

    Anthropic's 4.7+/5.x model line rejects the legacy sampling
    parameters; the CLI shouldn't send them by default. Users who
    want explicit temperature control opt in with --temperature N.
    """

    def test_complete_omits_temperature_by_default(self, monkeypatch):
        """Without --temperature, the call's options dict has no temperature key."""
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        mock = MockLLMProvider(responses={
            "complete": ChatResponse(text="ok", model="ollama/llama3.2", provider="ollama")
        })
        client.swap_provider("ollama", mock)
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=None, temperature=None, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        # Inspect the call: the mock recorded it.
        last = mock.calls[-1]
        assert last.method == "complete"
        # The options dict does NOT contain 'temperature'.
        assert "temperature" not in last.options

    def test_complete_sends_explicit_temperature(self, monkeypatch):
        """With --temperature 0.5, the call's options dict has temperature=0.5."""
        from llmkit import LLMClient
        from llmkit.cli_commands.run import cmd_complete
        from llmkit.types import ChatResponse
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        mock = MockLLMProvider(responses={
            "complete": ChatResponse(text="ok", model="ollama/llama3.2", provider="ollama")
        })
        client.swap_provider("ollama", mock)
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = CompleteOptions(config=ProviderOptions(model="ollama/llama3.2", ollama_base_url=None), prompt="hi", images=[], system=None, system_file=None, temperature=0.5, max_tokens=None, format_schema=None, show_usage=False, show_timing=False, json=False, debug=False)
        rc = cmd_complete(args)
        assert rc == 0
        last = mock.calls[-1]
        assert last.options.get("temperature") == 0.5


def _make_state():
    """Build a fresh REPL state for tests.

    Returns a ``ReplState`` dataclass directly.
    """
    from llmkit import LLMClient, Message, Role
    from llmkit.cli_state import ReplState
    return ReplState(
        history=[Message(Role.SYSTEM, "be brief")],
        image_queue=[],
        model="ollama/llama3.2",
        show_usage=False,
        show_timing=False,
        temperature=0.0,
        max_tokens=1024,
        stream=False,
        client=LLMClient(),
    )


def _make_args():
    """Build a minimal argparse.Namespace for tests."""
    return ModelsOptions(config=ProviderOptions(), debug=False)


class TestModelsAndCaps:
    """Slash commands /models and /caps.

    /models: list models on the active provider.
    /caps: show the current model's capabilities (Anthropic only;
    Ollama does not expose a capabilities API).
    """

    def _state(self):
        return _make_state()

    def _args(self):
        return _make_args()

    def test_models_lists_provider_models(self, capsys):
        """``/models`` returns the list of models on the active provider."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit.providers.anthropic import AnthropicProvider
        import respx

        s = self._state()
        s.model = "anthropic/claude-sonnet-5"
        # The AnthropicProvider must be in the client's _providers
        # cache so LLMClient.list_models() finds it. Construct it
        # BEFORE the respx mock context so its httpx.Client exists;
        # the respx context intercepts the GET /v1/models call.
        s.client.swap_provider("anthropic", AnthropicProvider(api_key="***"))

        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={
                    "data": [
                        {"id": "claude-sonnet-5", "display_name": "Claude Sonnet 5"},
                        {"id": "claude-haiku-4-5-20251001"},
                    ],
                    "has_more": False,
                },
            )
            result = handle_slash_command("/models", s)

        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "Provider: anthropic" in captured.err
        assert "claude-sonnet-5" in captured.err
        assert "claude-haiku-4-5-20251001" in captured.err
        # The active model gets the asterisk marker.
        assert "(active)" in captured.err

    def test_caps_prints_capabilities_block(self, capsys):
        """``/caps`` shows the current model's canonical capabilities.

        The CLI's /caps command uses the library's render_capabilities
        function, which reads the canonical ModelInfo shape. The
        test asserts the output is consistent for a given canonical
        entry -- not provider-specific.
        """
        from llmkit.cli_slash import handle_slash_command
        from llmkit.providers.anthropic import AnthropicProvider
        import respx

        s = self._state()
        s.model = "anthropic/claude-sonnet-5"
        s.client.swap_provider("anthropic", AnthropicProvider(api_key="***"))

        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={
                    "data": [
                        {
                            "type": "model",
                            "id": "claude-sonnet-5",
                            "display_name": "Claude Sonnet 5",
                            "max_input_tokens": 1000000,
                            "max_tokens": 128000,
                            "capabilities": {
                                "image_input": {"supported": True},
                                "thinking": {"supported": True, "types": {}},
                                "code_execution": {"supported": True},
                            },
                        },
                    ],
                    "has_more": False,
                },
            )
            result = handle_slash_command("/caps", s)

        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # The render function produces a canonical shape -- these
        # assertions are provider-agnostic.
        assert "anthropic/claude-sonnet-5" in captured.err
        assert "Claude Sonnet 5" in captured.err
        # Canonical capability field names appear.
        assert "completion" in captured.err
        assert "vision" in captured.err
        assert "thinking" in captured.err
        # Vision is supported (translated from image_input).
        # We just check the key appears; the per-line assertion is
        # in render_capabilities' own tests.
        assert "max input" in captured.err.lower() or "context window" in captured.err.lower()

    def test_caps_model_not_in_response(self, capsys):
        """``/caps`` on a model the API doesn't return: clear error."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit.providers.anthropic import AnthropicProvider
        import respx

        s = self._state()
        s.model = "anthropic/claude-unknown-99"
        s.client.swap_provider("anthropic", AnthropicProvider(api_key="***"))

        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={"data": [{"id": "claude-sonnet-5"}], "has_more": False},
            )
            result = handle_slash_command("/caps", s)

        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "not found" in captured.err.lower() or "not in" in captured.err.lower()

    def test_caps_ollama_uses_canonical_shape(self, capsys):
        """``/caps`` for Ollama uses the canonical ModelInfo + render.

        Mocks /api/tags AND /api/show so the test doesn't need a
        real Ollama daemon. The output is rendered via the same
        canonical render_capabilities as Anthropic.
        """
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        import respx

        s = self._state()
        s.model = "ollama/llama3.2"
        client = LLMClient()
        with respx.mock() as mock:
            mock.get("http://localhost:11434/api/tags").respond(
                200, json={"models": [{"name": "llama3.2"}]}
            )
            mock.post("http://localhost:11434/api/show").respond(
                200,
                json={
                    "model": "llama3.2",
                    "details": {"family": "llama"},
                    "model_info": {
                        "general.architecture": "llama",
                        "llama.context_length": 4096,
                    },
                    "capabilities": ["completion"],
                },
            )
            s.client = client
            result = handle_slash_command("/caps", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # Canonical render output -- the same shape as Anthropic's
        # /caps output. Provider-agnostic.
        assert "ollama/llama3.2" in captured.err
        assert "context window" in captured.err.lower()
        assert "completion" in captured.err
        # Vision is not in Ollama's capabilities array -> False.
        assert "vision" in captured.err
        assert "not supported" in captured.err

    def test_models_no_client(self, capsys):
        """``/models`` with no client set: clear error, no crash."""
        from llmkit.cli_slash import handle_slash_command
        s = self._state()
        s.client = None
        result = handle_slash_command("/models", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "no client" in captured.err

    def test_models_handles_transport_error(self, monkeypatch, capsys):
        # A transport failure (e.g. Ollama
        # daemon down) must be caught and rendered as a typed error
        # by /models -- no traceback escaping the REPL.
        import httpx
        from llmkit.cli_slash import handle_slash_command
        from llmkit.providers.ollama import OllamaProvider
        s = self._state()
        # Replace the provider with one that simulates a transport
        # error on list_models_full.
        op = OllamaProvider(base_url="http://127.0.0.1:1")
        s.client.swap_provider("ollama", op)
        # Inject a transport error by replacing _get.
        from unittest.mock import MagicMock
        op._transport._client = MagicMock()
        op._transport._client.get.side_effect = httpx.ConnectError("refused")
        result = handle_slash_command("/models", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # The error is rendered, not raised: the LLMKitProviderError
        # wrapping renders it.
        assert "transport error" in captured.err or "refused" in captured.err

    def test_caps_handles_transport_error(self, monkeypatch, capsys):
        # /caps must also handle transport
        # failures gracefully (the typed error face; this test
        # verifies the slash-command handler catches them).
        import httpx
        from llmkit.cli_slash import handle_slash_command
        from llmkit.providers.ollama import OllamaProvider
        from unittest.mock import MagicMock
        s = self._state()
        op = OllamaProvider(base_url="http://127.0.0.1:1")
        s.client.swap_provider("ollama", op)
        op._transport._client = MagicMock()
        op._transport._client.get.side_effect = httpx.ConnectError("refused")
        result = handle_slash_command("/caps", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # No traceback escape; an error message is rendered.
        assert "Traceback" not in captured.err
        assert "Error" in captured.err or "transport" in captured.err


class TestCapsHandlerReturnValue:
    """Regression: /caps handler must ``return True, False`` after printing.

    Without the final ``return True, False`` the handler fell
    through to the unknown-command branch at the end, printing
    a misleading "Unknown command: /caps" line right after the
    actual output.

    These tests pin the behavior: /caps must return ``(True, False)``
    so the REPL's main loop doesn't fall through to subsequent
    handlers.
    """

    def _state(self):
        return _make_state()

    def _args(self):
        return _make_args()

    def test_caps_returns_handled_not_quit(self):
        """``/caps`` must return ``(True, False)`` after printing.

        ``True`` means the command was result.handled (so the REPL doesn't
        fall through to subsequent branches). ``False`` means don't
        quit the REPL.
        """
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        import respx

        s = self._state()
        s.model = "ollama/llama3.2"
        client = LLMClient()
        with respx.mock() as mock:
            mock.get("http://localhost:11434/api/tags").respond(
                200, json={"models": [{"name": "llama3.2"}]}
            )
            mock.post("http://localhost:11434/api/show").respond(
                200,
                json={
                    "model": "llama3.2",
                    "details": {"family": "llama"},
                    "model_info": {"general.architecture": "llama", "llama.context_length": 4096},
                    "capabilities": ["completion"],
                },
            )
            s.client = client
            result = handle_slash_command("/caps", s)
        assert result.handled is True
        assert result.should_quit is False

    def test_caps_anthropic_returns_handled_not_quit(self, monkeypatch):
        """Same test for the Anthropic path."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        from llmkit.providers.anthropic import AnthropicProvider
        import respx

        monkeypatch.setenv("ANTHROPIC_API_KEY", "***")

        s = self._state()
        s.model = "anthropic/claude-sonnet-5"
        client = LLMClient()
        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={
                    "data": [
                        {
                            "id": "claude-sonnet-5",
                            "display_name": "Claude Sonnet 5",
                            "capabilities": {"image_input": {"supported": True}},
                        },
                    ]
                },
            )
            s.client = client
            s.client.swap_provider("anthropic", AnthropicProvider(api_key="***"))
            result = handle_slash_command("/caps", s)
        assert result.handled is True
        assert result.should_quit is False


class TestModelsWithProviderArg:
    """``/models [PROVIDER]`` -- list models on a specific provider.

    Without an argument, lists the active provider's models and
    marks the current model with an asterisk. With an argument,
    lists the requested provider's models (no active-marker
    because the user explicitly asked for a different provider).
    """

    def _state(self):
        return _make_state()

    def _args(self):
        return _make_args()

    def test_models_with_anthropic_arg(self, capsys):
        """``/models anthropic`` from an Ollama-defaulted REPL."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        from llmkit.providers.anthropic import AnthropicProvider
        import respx

        s = self._state()
        s.model = "ollama/llama3.2"  # active is ollama
        client = LLMClient()
        # Pre-populate the client BEFORE the respx context so the
        # provider's httpx.Client exists; respx intercepts the GET.
        client.swap_provider("anthropic", AnthropicProvider(api_key="***"))
        s.client = client

        with respx.mock() as mock:
            mock.get("https://api.anthropic.com/v1/models").respond(
                200,
                json={
                    "data": [
                        {"id": "claude-sonnet-5", "display_name": "Claude Sonnet 5"},
                        {"id": "claude-haiku-4-5-20251001"},
                    ],
                    "has_more": False,
                },
            )
            result = handle_slash_command("/models anthropic", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "Provider: anthropic (requested)" in captured.err
        assert "claude-sonnet-5" in captured.err
        assert "claude-haiku-4-5-20251001" in captured.err
        # When an explicit provider is given, we don't highlight any
        # model as "active" (the user is browsing a different
        # provider's catalog).
        assert "(active)" not in captured.err

    def test_models_without_arg_lists_active(self, capsys):
        """``/models`` (no arg) lists the active provider and marks
        the current model. The code path uses
        ``list_models_full`` so the embed-only annotation can be
        added; we mock both the /api/tags list call and the per-
        model /api/show calls.
        """
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        import respx

        s = self._state()
        s.model = "ollama/llama3.2"
        # Pre-populate the client so list_models() finds the
        # provider; the respx context intercepts the HTTP call.
        client = LLMClient()
        s.client = client
        # Mock the /api/show response for each model with the
        # fields the Ollama translator reads.
        ollama_show = {
            "details": {"family": "llama", "families": ["llama"]},
            "model_info": {"llama.context_length": 4096},
            "capabilities": ["completion"],
        }
        with respx.mock() as mock:
            mock.get("http://localhost:11434/api/tags").respond(
                200, json={"models": [{"name": "llama3.2"}, {"name": "qwen2"}]}
            )
            mock.post("http://localhost:11434/api/show").respond(
                200, json=ollama_show
            )
            result = handle_slash_command("/models", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        assert "Provider: ollama" in captured.err
        assert "llama3.2" in captured.err
        # Active marker on the current model.
        assert "(active)" in captured.err
        assert "* llama3.2  (active)" in captured.err

    def test_models_annotates_embed_only(self, capsys):
        """``/models`` annotates embed-only models with [embed-only]."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient
        import respx

        s = self._state()
        s.model = "ollama/llama3.2"
        client = LLMClient()
        s.client = client
        with respx.mock() as mock:
            mock.get("http://localhost:11434/api/tags").respond(
                200, json={"models": [
                    {"name": "llama3.2"},
                    {"name": "nomic-embed-text"},
                ]}
            )
            # Different show responses for chat vs embed models.
            def show_handler(request):
                body = json.loads(request.content) if request.content else {}
                name = body.get("name", "")
                if "embed" in name:
                    return httpx.Response(
                        200, json={
                            "details": {"family": "nomic-bert"},
                            "model_info": {"bert.context_length": 768},
                            "capabilities": ["embedding"],
                        }
                    )
                return httpx.Response(
                    200, json={
                        "details": {"family": "llama", "families": ["llama"]},
                        "model_info": {"llama.context_length": 4096},
                        "capabilities": ["completion"],
                    }
                )
            mock.post("http://localhost:11434/api/show").mock(side_effect=show_handler)
            handle_slash_command("/models", s)
        captured = capsys.readouterr()
        assert "nomic-embed-text  [embed-only]" in captured.err
        # The chat model should NOT be marked embed-only.
        assert "* llama3.2  (active)" in captured.err
        assert "[embed-only]" not in captured.err.split("llama3.2")[0] + (
            captured.err.split("llama3.2")[1].split("\n")[0] if "llama3.2" in captured.err else ""
        )

    def test_models_unknown_provider_raises(self, capsys):
        """``/models bogus`` raises a ValueError from the client."""
        from llmkit.cli_slash import handle_slash_command
        from llmkit import LLMClient

        s = self._state()
        s.client = LLMClient()
        result = handle_slash_command("/models bogus", s)
        assert result.handled and not result.should_quit
        captured = capsys.readouterr()
        # The error is the typed Unknown provider from the router.
        assert "Unknown provider" in captured.err or "Error:" in captured.err


class TestModelCapabilityCheck:
    """The CLI rejects embed-only models for chat and chat-only
    models for embed, with a clear error and a suggested fallback.
    """

    def test_check_model_capability_embed_only_rejected(self):
        from llmkit import COMPLETE_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        from llmkit.model_info import ModelInfo
        client = LLMClient()
        # Wire a mock provider with a list_models_full that
        # returns an embed-only model.
        class P:
            def list_models_full(self_inner):
                return [
                    ModelInfo(
                        id="text-embedding-3-small",
                        provider="openai",
                        family="text",
                        display_name="text-embedding-3-small",
                        capabilities={"embedding": True, "completion": False},
                    ),
                    ModelInfo(
                        id="gpt-4o-mini",
                        provider="openai",
                        family="gpt",
                        display_name="gpt-4o-mini",
                        capabilities={"completion": True, "vision": True},
                    ),
                ]
        client.swap_provider("openai", P())
        ok, reason = check_model_capability(
            "openai/text-embedding-3-small",
            COMPLETE_CAPABILITY,
            client,
        )
        assert ok is False
        assert "embed-only" in reason
        assert "gpt-4o-mini" in reason  # suggested fallback

    def test_check_model_capability_chat_capable_passes(self):
        from llmkit import COMPLETE_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        from llmkit.model_info import ModelInfo
        client = LLMClient()
        class P:
            def list_models_full(self_inner):
                return [
                    ModelInfo(
                        id="gpt-4o-mini",
                        provider="openai",
                        family="gpt",
                        display_name="gpt-4o-mini",
                        capabilities={"completion": True, "vision": True},
                    ),
                ]
        client.swap_provider("openai", P())
        ok, reason = check_model_capability(
            "openai/gpt-4o-mini",
            COMPLETE_CAPABILITY,
            client,
        )
        assert ok is True
        assert reason == ""

    def test_check_model_capability_unknown_model_failfast(self):
        # Unknown models fail fast with a suggestion
        # instead of silently passing through.
        from llmkit import COMPLETE_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        from llmkit.model_info import ModelInfo
        client = LLMClient()
        class P:
            trust_unknown_models = False
            def list_models_full(self_inner):
                return [
                    ModelInfo(
                        id="some-other-model",
                        provider="openai",
                        family="gpt",
                        display_name="some-other-model",
                        capabilities={"completion": True},
                    ),
                ]
        client.swap_provider("openai", P())
        ok, reason = check_model_capability(
            "openai/totally-unknown",
            COMPLETE_CAPABILITY,
            client,
        )
        assert ok is False
        assert "not found" in reason

    def test_check_model_capability_no_provider_prefix_refuses(self):
        # Bare model name (no /): the fail-closed default refuses --
        # a bare string names no provider, so nothing can verify it
        # (parse_model refuses prefixless strings at the request
        # boundary anyway; the pre-flight is the first gate).
        from llmkit import COMPLETE_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        client = LLMClient()
        ok, reason = check_model_capability(
            "no-prefix",
            COMPLETE_CAPABILITY,
            client,
        )
        assert ok is False
        assert "no provider prefix" in reason

    def test_check_model_capability_bare_string_inherit_rides(self):
        # The explicit inherit opt-out still rides a bare string by
        # request -- the legacy boundary, pinned as the caller's knob.
        from llmkit import COMPLETE_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        client = LLMClient()
        ok, reason = check_model_capability(
            "no-prefix",
            COMPLETE_CAPABILITY,
            client,
            policy="inherit",
        )
        assert ok is True
        assert reason == ""

    def test_check_model_capability_chat_only_rejected_for_embed(self):
        from llmkit import EMBED_CAPABILITY
        from llmkit.cli_helpers.capability import check_model_capability
        from llmkit import LLMClient
        from llmkit.model_info import ModelInfo
        client = LLMClient()
        class P:
            def list_models_full(self_inner):
                return [
                    ModelInfo(
                        id="gpt-4o-mini",
                        provider="openai",
                        family="gpt",
                        display_name="gpt-4o-mini",
                        capabilities={"completion": True, "vision": True},
                    ),
                    ModelInfo(
                        id="text-embedding-3-small",
                        provider="openai",
                        family="text",
                        display_name="text-embedding-3-small",
                        capabilities={"embedding": True, "completion": False},
                    ),
                ]
        client.swap_provider("openai", P())
        ok, reason = check_model_capability(
            "openai/gpt-4o-mini",
            EMBED_CAPABILITY,
            client,
        )
        assert ok is False
        assert "chat-only" in reason
        assert "text-embedding-3-small" in reason  # suggested fallback


class TestChatUnsuitableTag:
    """The annotation tag for models that can't be used for chat."""

    def test_chat_capable_returns_empty(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        assert chat_unsuitable_tag({"completion": True}) == ""
        assert chat_unsuitable_tag({"completion": True, "vision": True}) == ""

    def test_embed_only(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        assert chat_unsuitable_tag({"embedding": True}) == "  [embed-only]"

    def test_audio_only(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        assert chat_unsuitable_tag({"audio_transcribe": True, "completion": False}) == "  [audio]"

    def test_speak_only_tags_audio(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        assert chat_unsuitable_tag({"audio_speak": True, "completion": False}) == "  [audio]"

    def test_image_only(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        assert chat_unsuitable_tag({"vision": True, "completion": False}) == "  [image-only]"

    def test_unknown_caps(self):
        from llmkit.cli_helpers.capability import chat_unsuitable_tag
        # Empty capabilities -- no chat, no other caps. Fall
        # through to the no-chat label.
        assert chat_unsuitable_tag({}) == "  [no-chat]"
        assert chat_unsuitable_tag(None) == "  [no-chat]"


# ---------------------------------------------------------------------------
# cmd_models -- cli_call routing
# ---------------------------------------------------------------------------

class TestCmdModels:
    """cmd_models routes through cli_call.

    These tests exercise cmd_models directly, bypassing the
    argparse + subprocess layers. Covered:
    - success
    - LLMKitError -> exit 1
    - generic Exception -> exit 3
    - empty LLMKIT_PROVIDER falls back to 'mock'
      (the builder reads ``LLMKIT_PROVIDER or "mock"``, so the
      empty string never reaches the provider layer)
    - raw KeyError rides the internal bucket (exit 3),
      never a usage error
    - debug=True re-raises (cli_call contract)
    """

    def test_cmd_models_success(self, monkeypatch, capsys):
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models
        from llmkit.model_info import ModelInfo
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()
        canned = [
            ModelInfo(id="llama3.2", provider="ollama", capabilities={"completion": True}),
            ModelInfo(id="nomic-embed-text", provider="ollama", capabilities={"embedding": True}),
        ]

        class _Provider(MockLLMProvider):
            def list_models_full(self, **kw):
                return canned

        client.swap_provider("ollama", _Provider())

        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider="ollama"), debug=False)
        rc = cmd_models(args)
        assert rc == 0
        captured = capsys.readouterr()
        assert "Provider: ollama" in captured.out
        assert "Models: 2" in captured.out

    def test_cmd_models_survives_generator_provider(
            self, monkeypatch, capsys):
        """list_models_full may return a single-use iterator; the
        count and the listing consume it twice."""
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models
        from llmkit.model_info import ModelInfo
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()

        class _GenProvider(MockLLMProvider):
            def list_models_full(self, **kw):
                # Real ModelInfo rows behind the single-use
                # iterator (the full entry contract).
                return iter([
                    ModelInfo(id="llama3.2", provider="ollama", family="test",
                              display_name="llama3.2",
                              capabilities={"completion": True}),
                ])

        client.swap_provider("ollama", _GenProvider())
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider="ollama"), debug=False)
        rc = cmd_models(args)
        assert rc == 0
        captured = capsys.readouterr()
        assert "Provider: ollama" in captured.out
        assert "Models: 1" in captured.out

    def test_cmd_models_routes_llmkit_error_through_cli_call(
        self, monkeypatch, capsys
    ):
        # LLMKitError -> exit 1, printed via print_error.
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models
        from llmkit.errors import LLMKitProviderError
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()

        class BrokenProvider(MockLLMProvider):
            def list_models_full(self, **kw):
                raise LLMKitProviderError(
                    "ollama", 500, "internal server error"
                )

        client.swap_provider("ollama", BrokenProvider())
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider="ollama"), debug=False)
        rc = cmd_models(args)
        assert rc == 1
        captured = capsys.readouterr()
        assert "internal server error" in captured.err

    def test_cmd_models_routes_generic_exception_through_cli_call(
        self, monkeypatch, capsys
    ):
        # Generic Exception -> exit 1, printed as
        # "Error: TypeName: message".
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()

        class BrokenProvider(MockLLMProvider):
            def list_models_full(self, **kw):
                raise RuntimeError("connection refused")

        client.swap_provider("ollama", BrokenProvider())
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider="ollama"), debug=False)
        rc = cmd_models(args)
        assert rc == 3
        captured = capsys.readouterr()
        assert "Error: RuntimeError: connection refused" in captured.err

    def test_cmd_models_debug_raises(self, monkeypatch):
        # debug=True re-raises the exception (cli_call
        # contract).
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models
        from llmkit.providers.mock import MockLLMProvider

        client = LLMClient()

        class BrokenProvider(MockLLMProvider):
            def list_models_full(self, **kw):
                raise RuntimeError("kaboom")

        client.swap_provider("ollama", BrokenProvider())
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider="ollama"), debug=True)
        with pytest.raises(RuntimeError, match="kaboom"):
            cmd_models(args)

    def test_cmd_models_empty_env_var_falls_back_to_mock(
        self, monkeypatch, capsys
    ):
        # LLMKIT_PROVIDER='' is falsy, so it falls back to
        # 'mock' (the default). The mock provider returns its
        # 4 mock models.
        from llmkit import LLMClient
        from llmkit.cli_commands.info import cmd_models

        monkeypatch.setenv("LLMKIT_PROVIDER", "")
        # bare LLMClient() raises (fail-closed). The CLI
        # passes mock explicitly; this test constructs the same.
        client = LLMClient(
            default_provider="mock",
            default_model="mock/helmsman",
            default_embed_model="mock/compass",
        )
        from llmkit import cli_client
        monkeypatch.setattr(cli_client, "_build_client", lambda args: client)

        args = ModelsOptions(config=ProviderOptions(provider=None), debug=False)
        rc = cmd_models(args)
        assert rc == 0
        captured = capsys.readouterr()
        assert "Provider: mock" in captured.out
        assert "helmsman" in captured.out


class TestPhase72Flags:
    """--seed / --retries / --stream-timeout (complete+chat)
    and chat --format-schema. Flag wiring verified at the parser and
    client-call level (mock provider)."""

    def test_complete_flags_reach_client(self, monkeypatch):
        """--seed/--retries pass through to client.complete."""
        import llmkit.cli as cli_mod
        from llmkit import cli_client
        from llmkit.cli_commands import run as cli_run
        from llmkit.types import ChatResponse

        captured = {}

        class _RecClient:
            def complete(self, messages, *, model=None, options=None,
                         format_schema=None, seed=None, retries=None):
                captured.update(seed=seed, retries=retries)
                return ChatResponse(
                    text="ok", raw={}, model=model or "mock/helmsman",
                    finish_reason="stop", usage=None,
                )

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(cli_client, "_build_client", lambda args: _RecClient())
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        args = options_for(cli_mod.build_parser().parse_args(
            ["complete", "hi", "--seed", "42", "--retries", "6"]
        ))
        code = cli_run.cmd_complete(args)
        assert code == 0
        assert captured["seed"] == 42
        assert captured["retries"] == 6

    def test_complete_stream_flags_reach_client(self, monkeypatch):
        """--seed/--retries pass through to client.complete_stream too."""
        import llmkit.cli as cli_mod
        from llmkit import cli_client
        from llmkit.cli_commands import run as cli_run
        from llmkit.types import StreamChunk

        captured = {}

        class _RecClient:
            def complete_stream(self, messages, *, model=None, options=None,
                                format_schema=None, seed=None, retries=None):
                captured.update(seed=seed, retries=retries)
                yield StreamChunk(text="hi", raw={}, finish_reason="stop",
                                  usage=None)

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(cli_client, "_build_client", lambda args: _RecClient())
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        args = options_for(cli_mod.build_parser().parse_args(
            ["complete", "hi", "--stream", "--seed", "7", "--retries", "2"]
        ))
        code = cli_run.cmd_complete(args)
        assert code == 0
        assert captured["seed"] == 7
        assert captured["retries"] == 2

    def test_stream_timeout_flows_to_provider_configs(self):
        """--stream-timeout lands in provider_configs for every real
        provider (the _build_client mechanism)."""
        import llmkit.cli as cli_mod
        from llmkit import cli_client

        args = options_for(cli_mod.build_parser().parse_args(
            ["complete", "hi", "--stream-timeout", "120"]
        )).config
        client = cli_client._build_client(args)
        try:
            for key in ("ollama", "anthropic", "openai", "gemini"):
                assert key in client._provider_configs
                assert client._provider_configs[key]["stream_timeout"] == 120
        finally:
            client.close()

    def test_stream_timeout_absent_by_default(self):
        """No flag -> no stream_timeout entries (900s library default
        applies)."""
        import llmkit.cli as cli_mod
        from llmkit import cli_client

        args = options_for(cli_mod.build_parser().parse_args(["complete", "hi"])).config
        client = cli_client._build_client(args)
        try:
            for key in ("ollama", "anthropic", "openai", "gemini"):
                cfg = client._provider_configs.get(key, {})
                assert "stream_timeout" not in cfg
        finally:
            client.close()

    def test_chat_format_schema_reaches_state(self, monkeypatch, tmp_path):
        """chat --format-schema loads once at startup into ReplState."""
        import json as _json

        import llmkit.cli as cli_mod
        from llmkit import cli_client
        from llmkit.cli_commands import chat as cli_chat

        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        f = tmp_path / "schema.json"
        f.write_text(_json.dumps(schema))

        captured = {}

        class _RecClient:
            def complete(self, messages, *, model=None, options=None,
                         format_schema=None, retries=None):
                captured["format_schema"] = format_schema
                from llmkit.types import ChatResponse
                return ChatResponse(text="done", raw={}, model=model or "m",
                                     finish_reason="stop", usage=None)

            def complete_stream(self, *a, **kw):
                raise AssertionError("stream not requested")

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(cli_client, "_build_client", lambda args: _RecClient())
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        # One real user turn, then quit -- the schema must reach
        # client.complete on that turn.
        inputs = iter(["hello", "/quit"])
        monkeypatch.setattr("builtins.input", lambda *_: next(inputs))
        args = options_for(cli_mod.build_parser().parse_args(
            ["chat", "--format-schema", str(f)]
        ))
        code = cli_chat.cmd_chat(args)
        assert code == 0
        from llmkit.types import ResponseSchema

        rs = captured["format_schema"]
        assert isinstance(rs, ResponseSchema)
        assert rs.schema == schema
        assert rs.strict is True
        assert rs.name == "schema"  # filename stem

    def test_chat_bad_format_schema_is_usage_error(self, tmp_path, monkeypatch):
        """Unreadable schema file -> EXIT_USAGE_ERROR, REPL never starts."""
        import llmkit.cli as cli_mod
        from llmkit.cli_commands import chat as cli_chat

        started = {"repl": False}
        monkeypatch.setattr(
            "builtins.input", lambda *_: started.__setitem__("repl", True)
        )
        args = options_for(cli_mod.build_parser().parse_args(
            ["chat", "--format-schema", str(tmp_path / "nope.json")]
        ))
        code = cli_chat.cmd_chat(args)
        assert code == 2
        assert started["repl"] is False



class TestPrepareChatExtraction:
    """``cmd_chat`` was decomposed -- setup extracted to
    ``_prepare_chat``. The setup function is unit-testable without
    running the readline loop."""

    def _args(self, **overrides):
        defaults = dict(
            system=None, system_file=None, image=[],
            temperature=0.0, max_tokens=None,
            show_usage=False, show_timing=False,
            model="ollama/llama3.2",
            ollama_base_url=None, anthropic_api_key=None,
            debug=False, stream=False, format_schema=None,
            provider=None, retries=None,
        )
        defaults.update(overrides)
        import dataclasses
        from llmkit.cli_options import ChatOptions, ProviderOptions
        pf = {f.name for f in dataclasses.fields(ProviderOptions)}
        own = {f.name for f in dataclasses.fields(ChatOptions)} - {"config"}
        return ChatOptions(
            config=ProviderOptions(**{k: v for k, v in defaults.items() if k in pf}),
            **{k: v for k, v in defaults.items() if k in own},
        )

    def test_prepare_chat_returns_state(self, monkeypatch):
        from llmkit import LLMClient
        from llmkit import cli_client
        from llmkit.cli_commands import chat as cli_chat
        monkeypatch.setattr("llmkit.cli_client.check_model_capability",
                            lambda *a, **k: (True, ""))
        monkeypatch.setattr(cli_client, "_build_client",
                            lambda args: LLMClient())
        state = cli_chat._prepare_chat(self._args())
        assert state is not None
        assert state.model == "ollama/llama3.2"
        assert state.client is not None

    def test_prepare_chat_returns_none_on_bad_system_file(self, capsys):
        from llmkit.cli_commands import chat as cli_chat
        state = cli_chat._prepare_chat(
            self._args(system_file="/nonexistent/nope.txt")
        )
        assert state is None


class TestBuildClientEmbedWarning:
    """``_build_client``'s mock-provider warning checks the
    embed model too (``args.embed_model`` / ``LLMKIT_EMBED_MODEL``):
    the embed subcommand maps --model to dest=embed_model, so
    ``args.model`` is always None on an embed call (args.embed_model
    is the axis to read)."""

    def _args(self, **overrides):
        defaults = dict(
            provider=None, model=None, embed_model=None,
            ollama_base_url=None, anthropic_api_key=None,
            openai_api_key=None, openai_base_url=None,
            openai_organization=None, anthropic_base_url=None,
            gemini_base_url=None, stream_timeout=None, debug=False,
        )
        defaults.update(overrides)
        import dataclasses
        from llmkit.cli_options import ProviderOptions
        pf = {f.name for f in dataclasses.fields(ProviderOptions)}
        return ProviderOptions(**{k: v for k, v in defaults.items() if k in pf})

    def test_embed_model_env_suppresses_mock_warning(self, monkeypatch, capsys):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "ollama/nomic-embed-text")
        from llmkit import cli_client
        client = cli_client._build_client(self._args())
        assert client is not None
        captured = capsys.readouterr()
        assert "using mock provider" not in captured.err

    def test_embed_model_flag_suppresses_mock_warning(self, monkeypatch, capsys):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        from llmkit import cli_client
        client = cli_client._build_client(
            self._args(embed_model="ollama/nomic-embed-text")
        )
        assert client is not None
        captured = capsys.readouterr()
        assert "using mock provider" not in captured.err

    def test_no_config_still_warns(self, monkeypatch, capsys):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        from llmkit import cli_client
        client = cli_client._build_client(self._args())
        assert client is not None
        captured = capsys.readouterr()
        assert "using mock provider" in captured.err


class TestEnvConstantsPublicRoot:
    """The ``LLMKIT_*`` env-var name constants are re-exported at
    the public root so the CLI layer can use them without importing
    the internal ``llmkit.constants`` module
    (contract: CLI imports only the public API)."""

    def test_env_constants_exported_at_root(self):
        import llmkit
        assert llmkit.LLMKIT_PROVIDER == "LLMKIT_PROVIDER"
        assert llmkit.LLMKIT_MODEL == "LLMKIT_MODEL"
        assert llmkit.LLMKIT_EMBED_MODEL == "LLMKIT_EMBED_MODEL"

    def test_cli_does_not_import_llmkit_constants(self):
        import ast
        from pathlib import Path
        path = Path(__file__).resolve().parent.parent / "src" / "llmkit" / "cli_client.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "llmkit.constants":
                raise AssertionError(
                    "cli_client.py imports llmkit.constants directly; "
                    "use the llmkit public root"
                )


# ---------------------------------------------------------------------------
# embed-images honors the read_image_file 20MB cap
# ---------------------------------------------------------------------------


class TestEmbedImagesCap:
    """_cmd_embed_images used to read files with Path.read_bytes()
    directly, bypassing the MAX_IMAGE_BYTES guard that chat/complete
    image loading uses. Now it goes through read_image_file()."""

    def test_oversized_image_rejected(self, tmp_path, capsys):
        from llmkit import cli
        from llmkit.cli_commands import run as cli_run
        from llmkit.cli_helpers.images import MAX_IMAGE_BYTES

        big = tmp_path / "big.png"
        big.write_bytes(b"\x00" * (MAX_IMAGE_BYTES + 1))
        args = EmbedImagesOptions(config=ProviderOptions(model=None, provider=None), images=[str(big)], text=None, debug=False)
        rc = cli_run.cmd_embed_images(args)
        assert rc == cli.EXIT_USAGE_ERROR
        err = capsys.readouterr().err
        assert "exceeds the" in err, err

    def test_missing_image_rejected(self, tmp_path, capsys):
        from llmkit import cli
        from llmkit.cli_commands import run as cli_run

        args = EmbedImagesOptions(config=ProviderOptions(model=None, provider=None), images=[str(tmp_path / "nope.png")], text=None, debug=False)
        rc = cli_run.cmd_embed_images(args)
        assert rc == cli.EXIT_USAGE_ERROR
        err = capsys.readouterr().err
        assert "cannot read image" in err or "not found" in err, err


class TestEstimateSubcommand:
    """spec 108: the estimate subcommand (offline universal estimator)."""

    def test_estimate_offline_point_and_range(self):
        r = _run_cli("estimate", "The quick brown fox jumps over the lazy dog.")
        assert r.returncode == 0
        assert "tokens (est. range" in r.stdout
        # unknown model -> the honesty note rides along
        assert "universal calibration" in r.stdout

    def test_estimate_known_model_no_note(self):
        r = _run_cli("estimate", "word " * 40, "--model", "claude-opus-5")
        assert r.returncode == 0
        assert "universal calibration" not in r.stdout

    def test_estimate_json_shape(self):
        r = _run_cli("estimate", "hello world " * 10, "--json")
        assert r.returncode == 0
        d = json.loads(r.stdout)
        assert set(d) == {"tokens", "low", "high", "confidence"}
        assert d["low"] <= d["tokens"] <= d["high"]

    def test_estimate_file_input(self, tmp_path):
        f = tmp_path / "in.txt"
        f.write_text("config file content for estimation " * 10)
        r = _run_cli("estimate", "--file", str(f))
        assert r.returncode == 0
        assert "tokens" in r.stdout

    def test_estimate_stdin(self):
        r = _run_cli("estimate", env={})
        # subprocess: feed stdin
        r = subprocess.run(
            [*LLMKIT_CMD, "estimate"],
            input="piped text for stdin estimation test",
            capture_output=True, text=True, timeout=30,
        )
        assert r.returncode == 0
        assert "tokens" in r.stdout

    def test_estimate_exact_on_mock_not_supported(self):
        # mock provider has no exact mechanism -> honest LLMKitNotSupportedError
        r = _run_cli("estimate", "hello", "--exact",
                     env={"LLMKIT_PROVIDER": "mock", "LLMKIT_MODEL": "mock/helmsman"})
        assert r.returncode != 0
        assert "does not support exact_tokens" in r.stderr

    def test_estimate_exact_requires_a_model(self):
        # exact counting is tokenizer-specific: with no model configured the
        # command refuses at the door instead of building an unrunnable client.
        r = _run_cli("estimate", "hello", "--exact",
                     env={"LLMKIT_PROVIDER": "mock", "LLMKIT_MODEL": ""})
        assert r.returncode == 2  # EXIT_USAGE_ERROR
        assert "needs a model" in r.stderr

    def test_estimate_empty_input_is_usage_error(self):
        r = _run_cli("estimate", "")
        assert r.returncode == 2  # EXIT_USAGE_ERROR
        assert "empty input" in r.stderr


class TestTranscribeSubcommand:
    """spec 106 v2: the transcribe subcommand (local ONNX whisper)."""

    def test_transcribe_requires_model(self, tmp_path):
        f = tmp_path / "a.wav"
        f.write_bytes(b"RIFF....")
        r = _run_cli("transcribe", str(f),
                     env={"LLMKIT_TRANSCRIBE_MODEL": "",
                          "LLMKIT_PROVIDER": "", "LLMKIT_MODEL": ""})
        assert r.returncode == 2  # EXIT_USAGE_ERROR
        assert "requires a model" in r.stderr

    def test_transcribe_missing_file_is_usage_error(self):
        r = _run_cli("transcribe", "/nonexistent/audio.wav",
                     "--transcribe-model", "onnx/whisper-tiny")
        assert r.returncode == 2  # EXIT_USAGE_ERROR
        assert "cannot read" in r.stderr

    def test_transcribe_golden_fixture(self):
        """Full path on the checked-in fixture when the model is cached."""
        import os
        model_dir = os.environ.get("LLMKIT_ONNX_MODEL_DIR") or os.path.expanduser("~/.cache/llmkit/onnx")
        if not (os.path.isdir(os.path.join(model_dir, "whisper-tiny"))):
            pytest.skip("whisper-tiny model files absent")
        r = _run_cli(
            "transcribe", "tests/fixtures_speech_fox.wav",
            "--transcribe-model", "onnx/whisper-tiny", "--json",
            env={"LLMKIT_ONNX_MODEL_DIR": model_dir},
        )
        assert r.returncode == 0
        d = json.loads(r.stdout)
        assert d["text"] == "The quick brown fox jumps over the lazy dog."
        assert d["language"] == "en"

    def test_transcribe_mock_note_suppressed(self, tmp_path):
        """A --transcribe-model set means the mock-provider note must NOT
        print (transcription never touches the chat provider)."""
        import os
        model_dir = os.environ.get("LLMKIT_ONNX_MODEL_DIR") or os.path.expanduser("~/.cache/llmkit/onnx")
        if not (os.path.isdir(os.path.join(model_dir, "whisper-tiny"))):
            pytest.skip("whisper-tiny model files absent")
        r = _run_cli(
            "transcribe", "tests/fixtures_speech_fox.wav",
            "--transcribe-model", "onnx/whisper-tiny",
            env={"LLMKIT_ONNX_MODEL_DIR": model_dir},
        )
        assert r.returncode == 0
        assert "mock provider" not in r.stderr


def test_models_invalid_provider_config_maps_clean(monkeypatch, capsys):
    # A builder raise in cmd_models unwraps through the shared
    # handler: clean error text, exit 2 -- never a traceback.
    import llmkit.cli_client as cli_client
    from llmkit.cli_commands import info as cli_info
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser
    from llmkit.errors import LLMKitConfigurationError

    def _boom(config):
        raise LLMKitConfigurationError("bad provider config")

    monkeypatch.setattr(cli_client, "build_client_tracked", _boom)
    opts = options_for(build_parser().parse_args(["models"]))
    code = cli_info.cmd_models(opts)
    assert code == 2
    assert "Error" in capsys.readouterr().err


def test_prepare_chat_builder_failure_maps_the_provider_bucket(monkeypatch, capsys):
    # _prepare_chat threads cli_handle_error_debug's mapped code: a
    # builder LLMKitConfigurationError maps to the usage bucket (2)
    # and a provider failure keeps its bucket (1), instead of both
    # collapsing through the old None return.
    import llmkit.cli_client as cli_client
    from llmkit.cli_commands import chat as cli_chat
    from llmkit.cli_helpers.cli_call import EXIT_PROVIDER_ERROR, EXIT_USAGE_ERROR
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser
    from llmkit.errors import LLMKitConfigurationError, LLMKitProviderError

    def _boom(config):
        raise LLMKitConfigurationError("bad provider config")

    monkeypatch.setattr(cli_client, "build_client_tracked", _boom)
    opts = options_for(
        build_parser().parse_args(["chat", "--model", "mock/helmsman"]))
    assert cli_chat._prepare_chat(opts) == EXIT_USAGE_ERROR
    assert "Error" in capsys.readouterr().err

    def _provider_boom(config):
        raise LLMKitProviderError("mock", 500, "down")

    monkeypatch.setattr(cli_client, "build_client_tracked", _provider_boom)
    opts2 = options_for(
        build_parser().parse_args(["chat", "--model", "mock/helmsman"]))
    assert cli_chat._prepare_chat(opts2) == EXIT_PROVIDER_ERROR
    assert "Error" in capsys.readouterr().err


def test_estimate_binary_file_maps_usage_error(tmp_path, capsys):
    # UnicodeDecodeError is a ValueError, not an OSError: a binary
    # --file is a caller mistake and rides the clean UsageError face,
    # not a traceback.
    from llmkit.cli_commands import run as cli_run
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    p = tmp_path / "blob.bin"
    p.write_bytes(b"\xff\xfe not utf-8")
    opts = options_for(
        build_parser().parse_args(["estimate", "--file", str(p)]))
    assert cli_run.cmd_estimate(opts) == 2
    assert "Error" in capsys.readouterr().err


def test_estimate_stdin_binary_maps_usage_error(monkeypatch, capsys):
    # The stdin branch carries the same face as --file: piped binary
    # bytes hit UnicodeDecodeError (a ValueError, not an OSError) and
    # ride the clean UsageError exit.
    import sys as _sys

    from llmkit.cli_commands import run as cli_run
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    class _BrokenStdin:
        # The bounded stdin read passes its size cap; the fake still
        # raises on the first read (the decode face is the contract).
        def read(self, size=-1):
            raise UnicodeDecodeError(
                "utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(_sys, "stdin", _BrokenStdin())
    opts = options_for(build_parser().parse_args(["estimate"]))
    assert cli_run.cmd_estimate(opts) == 2
    assert "cannot read stdin" in capsys.readouterr().err


def test_capability_listing_failure_routes_through_error_map(
    monkeypatch, capsys,
):
    # A capability-listing failure rides the CLI's uniform error map
    # (one stderr line, exit 1) -- never an edge traceback.
    from llmkit import cli_client
    from llmkit.cli_commands import run as cli_run
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser
    from llmkit.errors import LLMKitProviderError

    class _C:
        pass

    monkeypatch.setattr(
        cli_client, "build_client_tracked", lambda config: _C())

    def _boom(*_a, **_k):
        raise LLMKitProviderError("mock", 503, "listing down")

    monkeypatch.setattr(cli_client, "require_capability", _boom)
    opts = options_for(
        build_parser().parse_args(
            ["complete", "--model", "mock/helmsman", "hi"]))
    assert cli_run.cmd_complete(opts) == 1
    assert "Error" in capsys.readouterr().err


def test_estimate_stdin_rides_the_text_cap(monkeypatch, capsys):
    """The estimate stdin face rides the same byte cap as --file: a
    huge pipe is a usage error, never an unbounded read."""
    import io

    from llmkit.cli_commands.run import cmd_estimate
    from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    opts = options_for(build_parser().parse_args(["estimate"]))
    monkeypatch.setattr(
        "sys.stdin", io.StringIO("x" * (DEFAULT_MAX_TEXT_BYTES + 64)))
    rc = cmd_estimate(opts)
    assert rc == EXIT_USAGE_ERROR
    assert "stdin input exceeds" in capsys.readouterr().err
