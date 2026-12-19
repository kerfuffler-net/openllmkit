"""Enforcement: the CLI consumes only the public API.

The CLI must import from the ``llmkit`` package root (or its own
cli* modules) exactly like any external consumer -- never from
library submodules (llmkit.errors, llmkit.messages, llmkit.provider,
llmkit.constants, ...). This test parses every CLI-layer module with
ast and fails on any deep import, at module level or inside
functions. It keeps the migration honest: the next refactor cannot
quietly reintroduce an internal-reach import.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"

# Every Python module in the CLI layer.
# cli_slash is a package: the facade is
# cli_slash/__init__.py plus per-domain submodules.
_CLI_MODULES = sorted(
    [ _SRC / "cli.py", _SRC / "cli_client.py", _SRC / "cli_state.py",
      _SRC / "cli_parser.py",
      *_SRC.glob("cli_commands/*.py"), *_SRC.glob("cli_slash/*.py"), *_SRC.glob("cli_helpers/*.py") ]
)

# Import roots allowed for CLI modules:
# - "llmkit" (the public package root)
# - "llmkit.cli*" (the CLI's own layer: cli_helpers, cli_parser,
#   cli_slash, cli_state -- all start with "cli")
_ALLOWED_PREFIXES = ("llmkit.cli",)
# Exact modules the CLI may also reach (re-ruled with the root-namespace slimming, ruling 2):
# llmkit.provider holds the ProviderCapabilities declaration reader the capability check needs.
_ALLOWED_MODULES = frozenset({"llmkit.provider", "llmkit.providers", "llmkit.capabilities", "llmkit.security", "llmkit.model_info", "llmkit.models", "llmkit.diagnostics"})


def _iter_imports(tree: ast.Module):
    """All ImportFrom nodes anywhere in the module (module level and
    function-local -- internal reaches hide in lazy imports)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            yield node


def test_cli_layer_imports_only_public_api():
    problems = []
    for path in _CLI_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in _iter_imports(tree):
            module = node.module or ""
            if not module.startswith("llmkit"):
                continue
            if module == "llmkit":
                continue  # the public root -- always allowed
            if any(module.startswith(p) for p in _ALLOWED_PREFIXES):
                continue  # the CLI's own layer
            if module in _ALLOWED_MODULES:
                continue
            problems.append(
                f"{path.name}: line {node.lineno}: "
                f"'from {module} import ...' -- internal library module; "
                f"use the llmkit package root"
            )
    assert not problems, (
        "CLI-layer internal-reach imports:\n"
        + "\n".join(problems)
    )


def test_cli_layer_inventory_covers_expected_modules():
    """Guard against the test silently skipping files (e.g. after a
    rename): the CLI layer is exactly these modules."""
    names = {p.name for p in _CLI_MODULES}
    # cli_slash/ is a package: its files are __init__.py + _help.py,
    # _session.py, _models.py, _config.py.
    slash = {p.name for p in (_SRC / "cli_slash").glob("*.py")}
    assert {
        "cli.py",
        "cli_client.py",
        "info.py",
        "run.py",
        "chat.py",
        "__init__.py",
        "cli_state.py",
        "cli_parser.py",
        "repl.py",
        "stream.py",
        "complete.py",
        "capability.py",
        "cli_call.py",
        "model_parsing.py",
        "output.py",
        "images.py",
    } <= names, f"missing CLI modules in enforcement sweep: {names}"
    assert {
        "__init__.py", "_help.py", "_session.py", "_models.py", "_config.py",
    } <= slash, f"missing cli_slash package files in sweep: {slash}"

class TestShellCompletions:
    """Argcomplete wiring.

    The completion protocol: the shell sets _ARGCOMPLETE + COMP_LINE/
    COMP_POINT, argcomplete writes candidates to fd 8 and exits.
    This test drives the real main() through a subprocess with fd 8
    open, the way bash does.
    """

    def test_completion_protocol_yields_subcommand(self, tmp_path):
        import os
        import subprocess
        import sys

        outpath = str(tmp_path / "fd8.out")
        raw = os.open(outpath, os.O_WRONLY | os.O_CREAT)
        # fd 8 is the argcomplete protocol's magic fd. The pytest process
        # may already hold it (e.g., a global-capture tempfile under
        # py3.14 + pytest 9); a blind dup2 silently closes whatever was
        # there and poisons capture for the rest of the session. Save
        # what is there, restore it after.
        saved_fd8 = None
        try:
            os.fstat(8)
            saved_fd8 = os.dup(8)
        except OSError:
            pass  # fd 8 free: the dup2 below is safe
        os.dup2(raw, 8)
        os.close(raw)

        env = dict(os.environ)
        env["_ARGCOMPLETE"] = "1"
        env["COMP_LINE"] = "llmkit comp"
        env["COMP_POINT"] = "11"  # len("llmkit comp")
        env["_ARGCOMPLETE_COMP_WORDBREAKS"] = " \t\"'"

        r = subprocess.run(
            [sys.executable, "-c",
             "import sys; from llmkit.cli import main; sys.exit(main())"],
            capture_output=True, text=True, env=env, pass_fds=(8,),
        )
        # Restore fd 8 before anything else: the protocol exchange is
        # done, and leaving a stale fd 8 behind poisons pytest's capture
        # for every test that runs after this one.
        try:
            os.close(8)
        except OSError:
            pass
        if saved_fd8 is not None:
            os.dup2(saved_fd8, 8)
            os.close(saved_fd8)
        assert r.returncode == 0
        candidates = open(outpath).read()
        assert "complete" in candidates

    def test_main_noop_without_argcomplete_env(self, monkeypatch):
        """Without _ARGCOMPLETE, autocomplete() is a no-op and the
        CLI proceeds normally (the graceful-skip contract)."""
        import llmkit.cli as cli_mod

        monkeypatch.delenv("_ARGCOMPLETE", raising=False)
        # No SystemExit, no crash -- just normal version output path.
        code = cli_mod.main(["--version"])
        assert code == 0

    def test_argcomplete_missing_is_silent(self, monkeypatch):
        """argcomplete not installed -> ImportError swallowed, CLI
        works identically."""
        import builtins

        import llmkit.cli as cli_mod

        real_import = builtins.__import__

        def _blocked(name, *args, **kwargs):
            if name == "argcomplete":
                raise ImportError("simulated missing argcomplete")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        # Force re-run of the function-level import.
        code = cli_mod.main(["--version"])
        assert code == 0
