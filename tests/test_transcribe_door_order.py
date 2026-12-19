"""The transcribe door's order: caller-input faces fire before the
engine build (the config-dependent, possibly session-opening step).
"""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.providers.onnx.transcription_api import OnnxTranscriptionApi


class _FakeEngine:
    """The engine contract's minimal face: a 4-tuple return."""

    def __init__(self, host):
        self._host = host

    def transcribe(self, audio: bytes, *, language=None):
        assert isinstance(audio, (bytes, bytearray))
        return "hi", "en", 1.0, None


class _OrderingHost(OnnxTranscriptionApi):
    """Counts engine builds and fakes the engine; no onnxruntime."""

    def __init__(self):
        self.builds = 0

    def _transcriber_for(self, model: str):
        self.builds += 1
        return _FakeEngine(self)


class _NoBuildHost(OnnxTranscriptionApi):
    """_transcriber_for raises (the no-transcription-task face)."""

    def __init__(self):
        self.builds = 0

    def _transcriber_for(self, model: str):
        self.builds += 1
        raise LLMKitConfigurationError(
            f"onnx provider: model {model!r} has no transcription "
            'task_config (expected a task: "transcription" entry in '
            "onnx_models.json)"
        )


def test_bad_options_refuse_before_the_engine_build():
    host = _NoBuildHost()
    with pytest.raises(LLMKitRequestError):
        host.transcribe("m", b"audio", options={"temperature": 0.5})
    assert host.builds == 0


def test_untyped_audio_refuses_before_the_engine_build():
    host = _NoBuildHost()
    with pytest.raises(LLMKitRequestError):
        host.transcribe("m", 42)
    assert host.builds == 0


def test_non_bytes_batch_item_refuses_before_the_engine_build():
    host = _NoBuildHost()
    with pytest.raises(LLMKitRequestError):
        host.transcribe("m", [b"ok", "not-bytes"])
    assert host.builds == 0


def test_valid_input_builds_then_decodes():
    host = _OrderingHost()
    result = host.transcribe("m", b"audio")
    assert result.text == "hi"
    assert host.builds == 1


def test_batch_builds_once_and_returns_list():
    host = _OrderingHost()
    results = host.transcribe("m", [b"a", b"b"])
    assert [r.text for r in results] == ["hi", "hi"]
    assert host.builds == 1
