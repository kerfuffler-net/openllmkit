"""The capability pre-flight's policy knob: verify / refuse / skip.

``check_model_capability``'s tri-state ``policy`` -- ``on`` (fail-closed:
an unverifiable model refuses; the default), ``off`` (the caller opted
out: no listing I/O, unverified trust), ``inherit`` (the explicit
fail-open opt-out: proceed on trust with a visible skip).
"""

from __future__ import annotations

import types

import pytest

from llmkit.cli_helpers.capability import check_model_capability
from llmkit.constants import COMPLETE_CAPABILITY, TRANSCRIBE_CAPABILITY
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


def test_default_is_fail_closed_and_inherit_is_the_explicit_opt_out():
    ok, reason = check_model_capability(
        "mock/m1", COMPLETE_CAPABILITY, _BrokenListing())
    assert ok is False and "fail-closed" in reason
    ok2, _ = check_model_capability("mock/m1", COMPLETE_CAPABILITY,
                                    _BrokenListing(), policy="inherit")
    assert ok2 is True


def test_inherit_announces_the_skip_on_stderr(capsys):
    check_model_capability("mock/m1", COMPLETE_CAPABILITY, _BrokenListing(),
                           policy="inherit")
    err = capsys.readouterr().err
    assert "capability check skipped" in err
    assert "unverified for 'completion'" in err


def test_speak_preflight_refuses_transcription_only_rows():
    """The audio doors grade independently at the pre-flight: SPEAK
    reads audio_speak, TRANSCRIBE reads transcription/audio_transcribe.
    A transcription-only row (audio_speak False) refuses SPEAK; a row
    carrying both door keys grades both doors."""
    import types

    from llmkit import SPEAK_CAPABILITY

    def _row(mid, caps):
        return types.SimpleNamespace(id=mid, capabilities=caps)

    class _Listing:
        def __init__(self, *models):
            self._models = list(models)

        def list_models_full(self, *, provider=None):
            return list(self._models)

    client = _Listing(
        _row("asr", {"completion": False, "audio_speak": False,
                     "transcription": True}),
        _row("aud", {"completion": False, "audio_transcribe": True,
                     "audio_speak": True}),
    )

    ok, reason = check_model_capability(
        "mock/asr", SPEAK_CAPABILITY, client)
    assert ok is False and "is not a synthesis model" in reason

    ok2, _ = check_model_capability(
        "mock/aud", SPEAK_CAPABILITY, client)
    ok3, _ = check_model_capability(
        "mock/aud", TRANSCRIBE_CAPABILITY, client)
    assert ok2 is True and ok3 is True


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


def test_listing_only_double_gets_a_verdict_not_a_bare_error():
    # The client double the module anticipates (a listing surface,
    # no get_provider access at all): the unknown-model verdict path
    # returns its honest (ok, reason) verdict, never a bare
    # AttributeError out of the contract.

    class _ListingOnly:
        def list_models_full(self, *, provider=None):
            # Non-empty and lacking the queried id: the listing stage
            # passes, the unknown-model verdict path runs (the face
            # this pin governs).
            return [types.SimpleNamespace(
                id="other", capabilities={"completion": True})]

    ok, reason = check_model_capability(
        "mock/m1", COMPLETE_CAPABILITY, _ListingOnly())
    assert (ok, isinstance(reason, str)) == (False, True)
    assert "not found" in reason


def test_broken_capabilities_entry_reports_its_true_cause():
    # A truthy non-dict capabilities face is its own broken shape
    # (the scan's read-level faces): the verdict names the malformed
    # shape, never the missing-.id message the broad catch used to
    # report for every failure in the pass.
    class _CapsRow:
        id = "m1"
        capabilities = ["completion"]

    class _OneRowListing:
        def list_models_full(self, *, provider=None):
            return [_CapsRow()]

    ok, reason = check_model_capability(
        "mock/m1", COMPLETE_CAPABILITY, _OneRowListing())
    assert ok is False
    assert "malformed capabilities shape" in reason
    assert "no .id" not in reason
