"""The OpenAI provider accepts include_reasoning in
all four methods but chat completions exposes no thinking text.
The law (refuse True loud) DIED -- it killed two
live thinking-on turns; the honest DEGRADE replaced it (the
reasoning effort rides, the note names what cannot be
returned). None and False stay accepted (nothing to surface or
to strip)."""
from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio

import pytest

from llmkit import Message, Role
from llmkit.providers.openai.provider import OpenAIProvider

M = [Message(Role.USER, "hi")]


@pytest.fixture
def prov(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x" * 20)
    p = OpenAIProvider()
    yield p
    p.close()


def test_complete_degrades_include_reasoning_true(prov):
    """THE CONTRACT CHANGE (the refusal died):
    include_reasoning=True on openai (chat completions returns
    no thinking text) once raised LLMKitNotSupportedError --
    the law that killed two live thinking-on turns. The
    HONEST DEGRADE replaces it: the request PROCEEDS (the
    reasoning effort still rides), the response carries the
    degrade note in raw. Never a refusal for a knob the
    transport cannot answer."""
    from llmkit.types import ChatResponse
    seen = {}

    def fake_do_complete(*a, **k):
        seen["resp"] = ChatResponse(text="ok", raw={})
        return seen["resp"]

    prov._do_complete = fake_do_complete
    out = prov.complete(CompletionRequest(
        "gpt-5-nano", M, include_reasoning=True))
    assert out is seen["resp"], "the request PROCEEDS, no raise"
    assert out.raw.get("degraded_reasoning"), \
        "the degrade note rides the response"


def test_acomplete_degrades_include_reasoning_true(prov):
    """The async twin: same law -- proceeds, the note rides."""
    from llmkit.types import ChatResponse
    seen = {}

    async def fake_do_acomplete(*a, **k):
        seen["resp"] = ChatResponse(text="ok", raw={})
        return seen["resp"]

    prov._do_acomplete = fake_do_acomplete
    out = asyncio.run(prov.acomplete(CompletionRequest(
        "gpt-5-nano", M, include_reasoning=True)))
    assert out is seen["resp"], "the async request PROCEEDS"
    assert out.raw.get("degraded_reasoning")


def test_streams_degrade_not_refuse(prov):
    """THE STREAM PAIR: the seam computes the note (never a
    preflight raise) and the source wires it -- the structural
    proof (a live stream needs the network; the seam + the
    call-site wiring are the contract)."""
    from llmkit.request import CompletionRequest as CR
    note = prov._degraded_reasoning_note(
        CR("gpt-5-nano", M, include_reasoning=True))
    assert note, "True degrades with a note"
    none_note = prov._degraded_reasoning_note(
        CR("gpt-5-nano", M, include_reasoning=None))
    assert none_note is None, "None needs nothing"
    false_note = prov._degraded_reasoning_note(
        CR("gpt-5-nano", M, include_reasoning=False))
    assert false_note is None, "False needs nothing (the strip law)"
    # the source shape: the pre-face hook is the seam's one
    # home, and all four faces wire the hook
    import inspect
    src = inspect.getsource(type(prov))
    assert src.count("_reasoning_face") >= 5, \
        "the hook + all four call sites wire the pre-face"
    hook_src = inspect.getsource(type(prov)._reasoning_face)
    assert "_degraded_reasoning_note" in hook_src, \
        "the hook rides the degrade seam"


@pytest.mark.parametrize("val", [None, False])
def test_none_and_false_are_still_accepted(prov, val):
    class _Stop(Exception):
        pass

    def spy(*a, **k):
        raise _Stop

    prov._do_complete = spy
    with pytest.raises(_Stop):
        prov.complete(CompletionRequest("gpt-5-nano", M, include_reasoning=val))


def test_anthropic_strips_through_the_canonical_home():
    """The anthropic twin rides the ONE canonical strip
    (provider.py's _apply_include_reasoning), never a
    provider-local inline copy."""
    import importlib
    import inspect

    src = inspect.getsource(
        importlib.import_module("llmkit.providers.anthropic.provider"))
    assert "if include_reasoning is False and resp.reasoning is not None:" not in src
    assert src.count("_apply_include_reasoning(resp, include_reasoning)") == 2
