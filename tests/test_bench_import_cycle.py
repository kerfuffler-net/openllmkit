"""cli.py imported cli_bench at module top while cli_bench.cmd_bench imported llmkit.cli lazily (a cycle
hidden by a function-local import). cmd_bench now takes the client builder from its caller, so cli_bench never imports
llmkit.cli."""
from __future__ import annotations

import ast
import inspect

import llmkit.cli_bench as cb


def test_cli_bench_does_not_import_the_cli_module():
    tree = ast.parse(inspect.getsource(cb))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "llmkit.cli", node.lineno
        elif isinstance(node, ast.Import):
            assert all(a.name != "llmkit.cli" for a in node.names)


def test_cmd_bench_uses_the_builder_it_is_given():
    seen = []

    def builder(args):
        seen.append(args)
        raise KeyboardInterrupt

    from llmkit.cli_options import BenchOptions

    ns = BenchOptions()
    try:
        cb.cmd_bench(ns, builder)
    except KeyboardInterrupt:
        pass
    assert seen == [ns.config]
