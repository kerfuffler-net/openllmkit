"""The cap that went out, and where it came from, is observable.

A debug log line per request build on the client's logger. When a cap
ships (``output cap <n> source=<s>``), its source is ``caller`` (the
caller's option won) or ``resolved:<ladder source>`` (the resolved row's
cap shipped). When the row-gated ``output_cap`` keyword ships nothing (a
caller option without a resolved row, or a bare bundled ladder), the log
says ``no output_cap sent`` and states the would-have-carried cap. No
response field (a public name) is added.
"""
from __future__ import annotations

import logging


from llmkit import ChatResponse, ClientConfig, LLMClient, Message, Role, StreamChunk
from llmkit.model_info import ModelInfo

MSGS = [Message(Role.USER, "hi")]
LOGGER = "llmkit.llmclient"


class _P:
    provider_key = "anthropic"

    def complete(self, request):
        model = request.model
        return ChatResponse(text="ok", raw={}, model=model, provider="anthropic", usage=None)

    def complete_stream(self, request):
        yield StreamChunk(text="ok", raw={}, final=True)

    def close(self):
        pass


def _client():
    c = LLMClient(config=ClientConfig(default_provider="anthropic", default_model="anthropic/claude-zz"))
    c.swap_provider("anthropic", _P())
    return c


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER
            and ("output cap" in r.getMessage() or "no output_cap sent" in r.getMessage())]


def _resolve_to(monkeypatch, client, info):
    import llmkit.model_resolve as _mr

    monkeypatch.setattr(
        _mr, "resolve_outcome",
        lambda p, m, **kw: _mr.ResolveOutcome(info=info, degraded=False))
    client.resolve_model_info("claude-zz", provider="anthropic")


def test_unresolved_model_logs_no_output_cap_sent(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    _client().complete(MSGS)
    (line,) = _lines(caplog)
    assert "no output_cap sent" in line
    assert "the bundled ladder would carry" in line


def test_resolved_row_logs_resolved_plus_the_ladder_source(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    c = _client()
    _resolve_to(monkeypatch, c, ModelInfo(id="claude-zz", provider="anthropic", context_window=131_072))
    caplog.clear()
    c.complete(MSGS)
    (line,) = _lines(caplog)
    assert "13107" in line and "source=resolved:calculated" in line


def test_caller_cap_without_a_row_logs_the_not_sent_face(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    _client().complete(MSGS, options={"max_tokens": 77})
    (line,) = _lines(caplog)
    assert "77" in line and "rides options" in line


def test_the_stream_path_logs_too(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    list(_client().complete_stream(MSGS))
    assert len(_lines(caplog)) == 1


def test_nothing_is_logged_above_debug(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    _client().complete(MSGS)
    assert _lines(caplog) == []


def test_the_response_has_no_new_public_field():
    r = _client().complete(MSGS)
    assert not hasattr(r, "output_cap") and not hasattr(r, "cap_source")
