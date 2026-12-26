"""The bundled-verification rung's pins (the B2 cure's own proof).

A provider that announces no live listing API (a local engine like
onnx) verifies its capability from the bundled catalog instead of
being unverifiable. These pins hold the rung's law: a bundled row
grades the capability under the fail-closed default, a non-capable
bundled row refuses, a model the bundle does not hold still refuses
(fall-through to the policy verdict), and the rung never fires under
the explicit ``inherit`` opt-out.
"""

from __future__ import annotations

from llmkit.cli_helpers.capability import check_model_capability
from llmkit.constants import COMPLETE_CAPABILITY, TRANSCRIBE_CAPABILITY
from llmkit.errors import LLMKitNotSupportedError


class _Announcing:
    """The no-listing face: list_models_full is unsupported BY DESIGN,
    raising typed at call time (the onnx shape)."""

    @staticmethod
    def list_models_full(provider=None):
        raise LLMKitNotSupportedError(
            "onnx", "model info", hint="list_models() carries the ids")


def test_bundled_row_verifies_under_the_default():
    # The bundle holds whisper-tiny with transcription: True.
    ok, reason = check_model_capability(
        "onnx/whisper-tiny", TRANSCRIBE_CAPABILITY, _Announcing())
    assert ok is True and reason == ""


def test_bundled_row_without_the_capability_refuses():
    # The bundle holds whisper-tiny with completion: False -- a
    # bundled verdict, not a skip.
    ok, reason = check_model_capability(
        "onnx/whisper-tiny", COMPLETE_CAPABILITY, _Announcing())
    assert ok is False
    assert "is not" in reason or "False" in reason


def test_model_absent_from_the_bundle_still_refuses():
    # No bundled row for the model: nothing to verify from, so the
    # fail-closed policy verdict rides (the rung falls through).
    ok, reason = check_model_capability(
        "onnx/no-such-model", TRANSCRIBE_CAPABILITY, _Announcing())
    assert ok is False
    assert "could not be verified" in reason


def test_inherit_skips_the_rung_entirely():
    # The legacy opt-out never verifies: a bundled-capable model
    # rides unverified under inherit (the rung is gated off by name).
    ok, reason = check_model_capability(
        "onnx/whisper-tiny", COMPLETE_CAPABILITY, _Announcing(),
        policy="inherit")
    assert ok is True and reason == ""


def test_bundled_rung_is_consulted_not_skipped_under_on():
    # The rung's verdict differs from the skip verdict: under ``on``
    # a non-capable bundled row refuses WITH the bundled reason, not
    # the "could not be verified" face.
    ok, reason = check_model_capability(
        "onnx/whisper-tiny", COMPLETE_CAPABILITY, _Announcing())
    assert ok is False
    assert "could not be verified" not in reason
