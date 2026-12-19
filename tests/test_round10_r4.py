"""R4 -- the Anthropic prompt-cache seam.

Two-phase marking (plan every mark, then apply
in one pass -- a plan-time failure degrades to the CLEAN payload,
never a half-marked wire shape); the degrade stays best-effort but
warns ONCE per distinct error; the remembered identity is
(role, sha256 digest) -- nothing reconstructable, no image bytes.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
import logging
from unittest.mock import MagicMock

from llmkit import ImageBlock, Message, Role, TextBlock
from llmkit.providers.anthropic import AnthropicProvider

_EPHEMERAL = {"type": "ephemeral"}


def _mock_response(status=200, json_payload=None):
    r = MagicMock()
    r.status_code = status
    r.text = json.dumps(json_payload or {})
    r.json.return_value = json_payload or {}
    return r


def _ok_body():
    return {"content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def _provider():
    p = AnthropicProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _mock_response(200, _ok_body())
    return p


def _sent_payload(p):
    p._transport._client.post.assert_called()
    return p._transport._client.post.call_args.kwargs["json"]


def _marks_in(payload):
    n = 0
    for m in payload.get("messages") or []:
        blocks = m.get("content")
        if isinstance(blocks, list):
            n += sum(1 for b in blocks
                     if isinstance(b, dict) and "cache_control" in b)
    sys_field = payload.get("system")
    if isinstance(sys_field, list):
        n += sum(1 for b in sys_field
                 if isinstance(b, dict) and "cache_control" in b)
    tools = payload.get("tools")
    if isinstance(tools, list):
        n += sum(1 for t in tools
                 if isinstance(t, dict) and "cache_control" in t)
    return n


class _EqBomb:
    """The mid-plan failure injector: the identity comparison raises
    while PLANNING (before any payload mutation under the fix)."""

    def __eq__(self, other):
        raise RuntimeError("comparison broke")


def test_mid_plan_failure_ships_a_clean_payload():
    """Red today: the head wrap mutates the payload BEFORE the history
    comparison runs, so a comparison failure ships a half-marked
    wire shape. The fix plans every mark first."""
    p = _provider()
    p._cache_prev = [(Role.USER, _EqBomb())]
    resp = p.complete(CompletionRequest("claude-sonnet-4-5",
                      [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]))
    assert resp.text == "ok", "the degrade never fails the call"
    payload = _sent_payload(p)
    assert _marks_in(payload) == 0, "a half-marked payload reached the wire"
    assert isinstance(payload["system"], str), "the head wrap never happened"


def test_seam_degrade_warns_once(caplog):
    """The old catch-all was silent; a caching bug vanished. The
    degrade stays best-effort but warns once per distinct error."""
    p = _provider()

    def boom(payload, messages):
        raise RuntimeError("caching seam broke")

    p._apply_prompt_caching = boom  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            p.complete(CompletionRequest("claude-sonnet-4-5",
                       [Message(Role.SYSTEM, "s"), Message(Role.USER, "hi")]))
    warns = [r for r in caplog.records if "prompt caching" in r.message]
    assert len(warns) == 1

# --- M43: the remembered identity is digests, never references ----

def _digest_like(s):
    return (isinstance(s, str) and len(s) == 64
            and all(c in "0123456789abcdef" for c in s))


def test_remembered_identity_is_digests_not_references():
    """Red today: _cache_prev holds (role, content) tuples -- the
    caller's content objects (image bytes included) stay alive on
    the provider instance for its lifetime. The ruling: keep
    nothing reconstructable -- (role, sha256 hex digest)."""
    p = _provider()
    img = ImageBlock(data=b"\x89PNG-secret-bytes", media_type="image/png")
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.USER, [TextBlock(text="hi"), img])]))
    prev = p._cache_prev
    assert prev is not None and len(prev) == 1, "the non-system turn"
    role, ident = prev[0]
    assert role == Role.USER
    assert _digest_like(ident), (
        f"expected a sha256 hex digest, got {ident!r}")


def test_digest_identity_still_matches_the_prefix():
    """Guard: hashing preserves the prefix-matching semantics -- a
    repeated conversation still lands the history mark on the
    common-prefix boundary (identical content, identical digests)."""
    p = _provider()
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1")]))
    p.complete(CompletionRequest("claude-sonnet-4-5",
               [Message(Role.SYSTEM, "s"), Message(Role.USER, "u1"),
                Message(Role.ASSISTANT, "a1")]))
    payload = _sent_payload(p)
    msgs = payload["messages"]
    assert msgs[0]["content"][-1]["cache_control"] == dict(_EPHEMERAL), \
        "the common prefix matched by digest -> the history mark"
