"""The capability pre-flight's policy knob: verify / refuse / skip.

``check_model_capability``'s tri-state ``policy`` -- ``inherit`` (the
documented fail-open boundary, the default), ``on`` (fail-closed: an
unverifiable model refuses), ``off`` (the caller opted out: no listing
I/O, unverified trust).
"""

from __future__ import annotations

import types

import pytest

from llmkit.cli_helpers.capability import check_model_capability
from llmkit.constants import COMPLETE_CAPABILITY
from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)


class _BrokenListing:
    def list_models_full(self, *, provider=None):
        raise LLMKitProviderError("mock", None, "listing transport down")


class _CountingBrokenListing(_BrokenListing):
    def __init__(self):
        self.calls = 0

    def list_models_full(self, *, provider=None):
        self.calls += 1
        raise LLMKitProviderError("mock", None, "listing transport down")


class _EmptyListing:
    def list_models_full(self, *, provider=None):
        return []


class _RowListing:
    def list_models_full(self, *, provider=None):
        return [types.SimpleNamespace(id="m1", capabilities={"completion": False})]


def test_inherit_is_the_default_and_fail_open():
    ok, reason = check_model_capability(
        "mock/m1", COMPLETE_CAPABILITY, _BrokenListing())
    assert ok is True and reason == ""
    ok2, _ = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                    _BrokenListing(), policy="inherit")
    assert ok2 is True


def test_inherit_announces_the_skip_on_stderr(capsys):
    check_model_capability("mock/m1", COMPLETE_CAPABILITY, _BrokenListing())
    err = capsys.readouterr().err
    assert "capability check skipped" in err
    assert "unverified for 'completion'" in err


def test_fail_closed_refuses_on_cannot_verify():
    ok, reason = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                        _BrokenListing(), policy="on")
    assert ok is False
    assert "could not be verified" in reason
    assert "fail-closed" in reason


def test_fail_closed_returns_the_refusal_without_printing(capsys):
    check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                           _BrokenListing(), policy="on")
    assert capsys.readouterr().err == ""


def test_fail_closed_covers_the_empty_listing_face():
    ok, reason = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                        _EmptyListing(), policy="on")
    assert ok is False
    assert "could not be verified" in reason


def test_off_skips_without_any_listing_io():
    client = _CountingBrokenListing()
    ok, reason = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                        client, policy="off")
    assert ok is True and reason == ""
    assert client.calls == 0


def test_off_forfeits_real_verdicts():
    # The opt-out's cost, pinned: a model the check would refuse
    # passes unverified under ``off``.
    client = _RowListing()
    ok_off, _ = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                       client, policy="off")
    ok_checked, _ = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                           client)
    assert ok_off is True
    assert ok_checked is False


def test_unknown_policy_refuses_typed():
    with pytest.raises(LLMKitRequestError, match="unknown policy"):
        check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                               _BrokenListing(), policy="sometimes")


class _NotSupportedListing:
    def list_models_full(self, *, provider=None):
        raise LLMKitNotSupportedError("mock", "completion", "no listing API")


class _NoMethodListing:
    pass


class _NoIdListing:
    def list_models_full(self, *, provider=None):
        return [types.SimpleNamespace(capabilities={"completion": True})]


def test_fail_closed_covers_every_degradation_face():
    # The fail-closed contract holds on every can't-verify face:
    # missing method, announced absence, transport errors, empty
    # list, missing .id.
    for client, why in (
        (_NoMethodListing(), "list_models_full"),
        (_NotSupportedListing(), "unsupported"),
        (_BrokenListing(), "raised"),
        (_EmptyListing(), "empty model list"),
        (_NoIdListing(), "no .id"),
    ):
        ok, reason = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                            client, policy="on")
        assert ok is False
        assert "could not be verified" in reason


def test_fail_closed_refuses_a_bare_string():
    ok, reason = check_model_capability("m1", COMPLETE_CAPABILITY,
                                        _BrokenListing(), policy="on")
    assert ok is False
    assert "no provider prefix" in reason


def test_known_capability_validates_before_the_off_shortcut():
    # Caller-input refusals are not bypassable by the knob: ``off``
    # still refuses an unknown capability name.
    with pytest.raises(LLMKitRequestError, match="unknown capability"):
        check_model_capability("mock/m1", "nonsense-capability",
                               _BrokenListing(), policy="off")


def test_off_bare_string_rides_without_io():
    client = _CountingBrokenListing()
    ok, reason = check_model_capability("m1", COMPLETE_CAPABILITY,
                                        client, policy="off")
    assert ok is True and reason == ""
    assert client.calls == 0
