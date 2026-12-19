"""Mirrors for the wave-I typed-contract cures: the output-cap knob ships
the winning cap the log already names (caller > resolved row), the no-row
faces log the not-sent truth, and the estimate/seed boundaries refuse
typed."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from llmkit.client_engine import _output_cap_kw
from llmkit.model_info import ModelInfo


def test_caller_cap_wins_over_resolved_row():
    # the caller's explicit cap is what ships when a resolved row also
    # carries a default cap (the log's caller > resolved law)
    row = ModelInfo(id="m1", provider="openai", context_window=131_072,
                    default_max_tokens=4321)
    log = MagicMock()
    client = SimpleNamespace(_log=log)
    provider = SimpleNamespace(provider_key="openai")
    kw = _output_cap_kw(
        client, provider, "m1", options={"max_tokens": 123}, row=row)
    assert kw["output_cap"] == 123
    assert kw["model_info"] is row
    assert log.debug.call_args.args[1] == 123
    assert "source=caller" in log.debug.call_args.args[0]


def test_resolved_row_cap_when_no_caller_cap():
    # unchanged face: no caller option -> the resolved row's cap ships
    row = ModelInfo(id="m1", provider="openai", context_window=131_072,
                    default_max_tokens=4321)
    log = MagicMock()
    client = SimpleNamespace(_log=log)
    provider = SimpleNamespace(provider_key="openai")
    kw = _output_cap_kw(client, provider, "m1", options=None, row=row)
    assert kw["output_cap"] == 4321
    assert log.debug.call_args.args[:3] == (
        "output cap %s source=resolved:%s (%s/%s)", 4321, "bundle")


def test_no_row_ships_no_cap_and_logs_honestly():
    # the output_cap keyword is row-gated BY CONTRACT (providers and
    # test doubles without the keyword never see it); the log states
    # the not-sent face instead of claiming a cap went out
    log = MagicMock()
    client = SimpleNamespace(_log=log)
    provider = SimpleNamespace(provider_key="openai")
    kw = _output_cap_kw(
        client, provider, "acme-1", options={"max_tokens": 7}, row=None)
    assert kw == {}
    assert "no output_cap sent" in log.debug.call_args.args[0]
    assert "rides options" in log.debug.call_args.args[0]
