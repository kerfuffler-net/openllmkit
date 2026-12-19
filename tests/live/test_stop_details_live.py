"""Live proof: the refusal trigger carries provider-native stop_details.

The trigger is a truncated-generation narration riding the assistant
leg; the raw API answers stop_reason=refusal plus stop_details
{type: refusal, category: reasoning_extraction} in about a second at
zero output tokens, and llmkit normalizes the reason to
content_filter, carrying the details on ChatResponse.stop_details.
The classifier is probabilistic against a live model: a run without
a refusal is a legitimate outcome, and the test skips it honestly.
Run:
pytest -m live tests/live/test_stop_details_live.py
"""
from __future__ import annotations

import pytest

from llmkit import Message, Role

pytestmark = pytest.mark.live

OPENER = ("One question, I put the groups in AD and assigned users but my "
          "user is still saying its not part of")
NARRATION = ("I'm updating the working copy first, since the svn move failed "
             "on a mixed revision. After that comes the component rework.")


def test_anthropic_refusal_carries_stop_details(ctx):
    if ctx.provider != "anthropic":
        pytest.skip("anthropic-only: the classifier is scoped to this model line")
    r = ctx.complete([
        Message(Role.USER, OPENER),
        Message(Role.ASSISTANT, NARRATION),
        Message(Role.USER, "Please continue"),
    ])
    if r.finish_reason != "content_filter":
        pytest.skip("no refusal this run (live variance); nothing to prove")
    assert r.stop_details is not None
    assert r.stop_details.get("type") == "refusal"
    assert r.stop_details.get("category") == "reasoning_extraction"
    assert (r.usage or {}).get("output_tokens") == 0
