"""Ctrl-C during the capability check or during
bench escaped the CLI as a traceback. Every subcommand now maps KeyboardInterrupt to the standard
[interrupted] message and EXIT_INTERRUPTED (130), at the one place all of them pass through (main)."""
from __future__ import annotations

from unittest import mock

import pytest

import llmkit.cli as cli
from llmkit import cli_client
from llmkit.cli_helpers.cli_call import EXIT_INTERRUPTED


def _boom(*a, **k):
    raise KeyboardInterrupt()


@pytest.mark.parametrize("argv", [
    ["complete", "--model", "mock/helmsman", "hi"],
    # embed requires --embed-model now (the
    # mock fallback is removed), so the fixture passes one explicitly
    # to reach the capability check.
    ["embed", "--model", "mock/compass", "hi"],
])
def test_ctrl_c_in_the_capability_check_exits_130(argv, capsys):
    with mock.patch.object(cli_client, "require_capability", _boom):
        assert cli.main(argv) == EXIT_INTERRUPTED
    assert "[interrupted]" in capsys.readouterr().err


def test_ctrl_c_during_bench_exits_130(capsys):
    with mock.patch.object(cli_client, "build_client_tracked", _boom):
        assert cli.main(["bench", "mock/helmsman"]) == EXIT_INTERRUPTED
    assert "[interrupted]" in capsys.readouterr().err
