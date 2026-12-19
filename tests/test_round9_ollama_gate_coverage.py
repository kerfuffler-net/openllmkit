"""Every OllamaProvider method that takes format_schema must reach the cloud
structured-output gate through a shared preflight, so a new method cannot silently skip it (Ollama Cloud's failure mode
is a silent 200 with non-JSON text). Structural pin plus a behavioral one per entry point."""
from __future__ import annotations

from llmkit.request import CompletionRequest
import ast
import asyncio
import inspect

import pytest

from llmkit import Message, LLMKitNotSupportedError, Role
from llmkit.providers.ollama import provider as mod
from llmkit.providers.ollama.provider import OllamaProvider

M = [Message(Role.USER, "hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
PREFLIGHTS = {"_complete_preflight", "_stream_preflight"}


def _methods_with_format_schema():
    tree = ast.parse(inspect.getsource(mod))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OllamaProvider")
    for fn in cls.body:
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and not fn.name.endswith("_preflight"):
            args = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
            if "request" in args:
                yield fn


def test_every_method_taking_a_schema_goes_through_a_gated_preflight():
    found = list(_methods_with_format_schema())
    assert {f.name for f in found} >= {"complete", "acomplete", "complete_stream", "acomplete_stream"}
    for fn in found:
        if fn.name == "_request_fields":
            # The shared request-field builder, not an entry point:
            # the four variants own the gate + preflight calls.
            continue
        called = {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert called & PREFLIGHTS, f"{fn.name} does not call a gated preflight"


def test_every_variant_runs_the_gate_first():
    # The gate rides the SHARED PREFLIGHTS (omission-proof: every
    # caller passes through one), and the async twins keep their
    # loop-safe preamble (the gate's async twin off the event loop;
    # the preflight's sync arm is their run_gate=False face).
    for name in ("_complete_preflight", "_stream_preflight"):
        src = inspect.getsource(getattr(OllamaProvider, name))
        assert "_check_cloud_structured_output(" in src, name
    src = inspect.getsource(OllamaProvider.acomplete)
    assert "_acheck_cloud_structured_output(" in src, "acomplete"
    src = inspect.getsource(OllamaProvider.acomplete_stream)
    assert "_acheck_cloud_structured_output(" in src, "acomplete_stream"
    for name in ("complete", "complete_stream"):
        src = inspect.getsource(getattr(OllamaProvider, name))
        # The sync variants carry no direct gate: it rides the
        # preflight they call.
        assert "_check_cloud_structured_output(" not in src, name


@pytest.fixture
def prov():
    p = OllamaProvider(base_url="http://127.0.0.1:9")
    yield p
    p.close()


def test_all_four_entry_points_refuse_before_any_network(prov):
    m = "glm-5.2:cloud"
    with pytest.raises(LLMKitNotSupportedError):
        prov.complete(CompletionRequest(m, M, format_schema=SCHEMA))
    with pytest.raises(LLMKitNotSupportedError):
        list(prov.complete_stream(CompletionRequest(m, M, format_schema=SCHEMA)))
    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(prov.acomplete(CompletionRequest(m, M, format_schema=SCHEMA)))

    async def go():
        async for _ in prov.acomplete_stream(CompletionRequest(m, M, format_schema=SCHEMA)):
            pass
    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(go())
