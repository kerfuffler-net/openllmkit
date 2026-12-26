"""Regression pins: the CLI capability/ordering and boundary-guard batch.

Transcribe/speak/embed-images refuse an unsupported capability up front and
run the cheap model gate before their file reads; Message refuses empty-string
turns beside the empty-list face; provider_configs value shapes fail closed at
validate() and at the build door; the estimate faces ride the typed
validators; blank SSE data lines are the SSE-spec no-op; gemini page tokens
are percent-escaped.
"""

from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from llmkit import LLMClient, SPEAK_CAPABILITY, TRANSCRIBE_CAPABILITY
from llmkit.cli_helpers.capability import check_model_capability
from llmkit.client_config import ClientConfig
from llmkit.density import estimate_request, estimate_tokens
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role, validate_messages
from llmkit.model_info import ModelInfo

# --------------------------------------------------------------- messages


def test_messages_empty_string_content_refused():
    for role in (Role.SYSTEM, Role.USER, Role.ASSISTANT):
        with pytest.raises(LLMKitRequestError, match="content may not be empty"):
            validate_messages([Message(role, "")])


def test_messages_empty_list_and_tool_faces_unchanged():
    with pytest.raises(LLMKitRequestError, match="empty content list"):
        validate_messages([Message(Role.USER, [])])
    with pytest.raises(LLMKitRequestError, match="Role.TOOL messages must carry"):
        validate_messages([Message(Role.TOOL, "x")])


def test_messages_unknown_role_keeps_boundary_face():
    with pytest.raises(LLMKitRequestError, match="unknown role None"):
        validate_messages([Message(None, "")])


# ------------------------------------------------- provider_configs shapes


def test_provider_configs_validate_wants_dict_values():
    with pytest.raises(LLMKitConfigurationError, match="must be a dict, got int"):
        ClientConfig(provider_configs={"x": 5}).validate()
    with pytest.raises(
        LLMKitConfigurationError, match="provider_configs must be a dict"
    ):
        ClientConfig(provider_configs=5).validate()
    # None means "empty"; a stored type-less entry is legal at validate --
    # building it is the build door's refusal.
    ClientConfig(provider_configs=None).validate()
    ClientConfig(provider_configs={"anthropic": {"api_key": "t"}}).validate()


def test_get_provider_value_shape_fails_closed_before_build():
    c = LLMClient(config=ClientConfig())
    c._provider_configs["bad"] = 5
    with pytest.raises(
        LLMKitConfigurationError,
        match=r"provider_configs\['bad'\] must be a dict, got int",
    ):
        c.get_provider("bad")
    # The type-field face keeps its original message at the build door.
    c._provider_configs["anthropic"] = {"api_key": "x"}
    with pytest.raises(
        LLMKitConfigurationError, match="missing the required 'type' field"
    ):
        c.get_provider("anthropic")


# ------------------------------------------------------------------ density


def test_estimate_request_validates_before_serializing():
    with pytest.raises(
        LLMKitRequestError, match="messages must be a list of Message, got None"
    ):
        estimate_request(None)
    with pytest.raises(LLMKitRequestError, match="got str"):
        estimate_request("hello")
    with pytest.raises(LLMKitRequestError, match="got generator"):
        estimate_request(m for m in [])
    est = estimate_request([Message(Role.USER, "hi")], model="openai/gpt-4o-mini")
    assert est.tokens > 0


def test_estimate_tokens_model_type_guard():
    with pytest.raises(LLMKitRequestError, match="expected model as a str or None, got int"):
        estimate_tokens("a b c", model=123)
    with pytest.raises(LLMKitRequestError, match="expected model as a str or None, got int"):
        estimate_request([Message(Role.USER, "hi")], model=123)


# --------------------------------------------------------------------- sse


def test_sse_blank_data_lines_are_noops_not_errors():
    from llmkit.stream_pump import SSEState, _process_sse_line

    # A blank line with nothing buffered dispatches nothing (the pump's
    # documented empty-data deviation rides the dispatch face).
    sse = SSEState()
    assert list(_process_sse_line(sse, "", "openai")) == []
    # "data:" with an empty payload buffers zero chars; the dispatch
    # blank line then finds a whitespace-only buffer -- no event, no error.
    assert list(_process_sse_line(sse, "data:", "openai")) == []
    assert list(_process_sse_line(sse, "", "openai")) == []
    # Malformed NON-blank data still raises the typed malformed error
    # (the dispatch blank line parses the buffered payload).
    with pytest.raises(
        LLMKitMalformedResponseError, match="Malformed JSON in stream"
    ):
        bad = SSEState()
        for line in ("data: nope", ""):
            list(_process_sse_line(bad, line, "openai"))


def test_sse_framing_adoption_boundary_faces():
    """The framing's two wire-boundary faces the adoption rides:
    consecutive data fields JOIN into one frame (SSE spec), and a
    blank-less trailing frame still dispatches through the flush."""
    from llmkit.stream_pump import (
        SSEKind,
        SSEState,
        _flush_final_event,
        _process_sse_line,
    )

    # Join face: two consecutive data fields buffer into ONE frame;
    # the joined document (payload + newline + [DONE]) is not a valid
    # JSON object, so the dispatch refuses typed.
    joined = SSEState()
    with pytest.raises(
        LLMKitMalformedResponseError, match="Malformed JSON in stream"
    ):
        for line in ('data: {"n": 1}', "data: [DONE]", ""):
            list(_process_sse_line(joined, line, "openai"))

    # Trailing flush face: a blank-less trailing [DONE] still arrives
    # as the observable DONE terminator (nothing dropped).
    trailing = SSEState()
    assert list(_process_sse_line(trailing, "data: [DONE]", "openai")) == []
    flushed = list(_flush_final_event(trailing, "openai"))
    assert len(flushed) == 1
    assert flushed[0].kind is SSEKind.DONE


# -------------------------------------------------------------- capability


def test_capability_audio_rows_verdict_and_unknown_typed():
    voice_a = ModelInfo(
        id="voice-a",
        provider="mock",
        family="mock",
        display_name="Voice A",
        context_window=128_000,
        max_output_tokens=8192,
        capabilities={"completion": True, "audio_transcribe": False,
                      "audio_speak": False},
    )
    voice_t = ModelInfo(
        id="voice-t",
        provider="mock",
        family="mock",
        display_name="Voice T",
        context_window=128_000,
        max_output_tokens=8192,
        capabilities={"completion": True, "audio_transcribe": True},
    )
    voice_s = ModelInfo(
        id="voice-s",
        provider="mock",
        family="mock",
        display_name="Voice S",
        context_window=128_000,
        max_output_tokens=8192,
        capabilities={"completion": True, "audio_speak": True},
    )
    class _Canned:
        # A minimal list_models_full double: the scripted shape
        # accepts the provider kwarg the check passes.
        def __init__(self, models):
            self._models = models

        def list_models_full(self, provider=None):
            return list(self._models)

    client = _Canned([voice_a, voice_t, voice_s])
    # The doors grade independently: each capable row passes its own
    # door and refuses the other's. The tag face ("not a X model")
    # needs a capable alternative in the list; with none, the refusal
    # names the False capability value instead.
    ok, reason = check_model_capability("mock/voice-t", TRANSCRIBE_CAPABILITY, client)
    assert ok and reason == ""
    ok, reason = check_model_capability("mock/voice-t", SPEAK_CAPABILITY, client)
    assert not ok and "not a synthesis model" in reason
    ok, reason = check_model_capability("mock/voice-s", SPEAK_CAPABILITY, client)
    assert ok and reason == ""
    ok, reason = check_model_capability("mock/voice-s", TRANSCRIBE_CAPABILITY, client)
    assert not ok and "not a transcription model" in reason
    ok, reason = check_model_capability("mock/voice-a", SPEAK_CAPABILITY, client)
    assert not ok and "not a synthesis model" in reason
    ok, reason = check_model_capability("mock/voice-a", TRANSCRIBE_CAPABILITY, client)
    assert not ok and "not a transcription model" in reason
    with pytest.raises(LLMKitRequestError, match="unknown capability"):
        check_model_capability("mock/voice-a", "made-up-capability", client)


# ----------------------------------------------------------------- gemini


def _mock_response(status: int = 200, json_payload: dict | None = None):
    r = MagicMock()
    r.status_code = status
    r.text = str(json_payload or {})
    r.content = r.text.encode("utf-8")
    r.json.return_value = json_payload or {}
    return r


def test_gemini_page_token_percent_escaped():
    from llmkit.providers.gemini.provider import GeminiProvider

    client = GeminiProvider(api_key="test-key")
    token = "T1&x=1+z"
    entry = {
        "name": "models/a-1",
        "inputTokenLimit": 100,
        "supportedGenerationMethods": ["generateContent"],
    }
    page2 = {"models": [dict(entry, name="models/b-2", inputTokenLimit=200)]}
    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = [
        _mock_response(200, {"models": [entry], "nextPageToken": token}),
        _mock_response(200, page2),
    ]
    infos = list(client.list_models_full())
    assert [i.id for i in infos] == ["a-1", "b-2"]
    urls = [
        c.args[0] if c.args else c.kwargs["url"]
        for c in client._transport._client.get.call_args_list
    ]
    assert urls[1].endswith("pageToken=T1%26x%3D1%2Bz"), urls[1]
    assert token not in urls[1]  # the raw token never rides the wire


# --------------------------------------------------------------------- CLI


def _cli(args: list[str], env_extra: dict | None = None):
    e = os.environ.copy()
    for k in (
        "LLMKIT_PROVIDER",
        "LLMKIT_MODEL",
        "LLMKIT_TRANSCRIBE_MODEL",
        "LLMKIT_EMBED_MODEL",
        "LLMKIT_SPEAK_MODEL",
    ):
        e[k] = ""
    if env_extra:
        e.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "llmkit", *args],
        capture_output=True,
        text=True,
        env=e,
        timeout=60,
    )


def test_transcribe_refuses_missing_model_before_reading_files():
    r = _cli(
        ["transcribe", "/nonexistent/audio.wav", "--transcribe-model", "mock/voice-a"]
    )
    assert r.returncode == 2
    assert "cannot read" in r.stderr  # the read face still rides for a set model


def test_transcribe_missing_model_face_before_any_read():
    r = _cli(["transcribe", "/nonexistent/audio.wav"])
    assert r.returncode == 2
    assert "transcribe requires a model" in r.stderr
    assert "cannot read" not in r.stderr  # the cheap gate fired BEFORE the reads


def test_embed_images_missing_model_face_before_any_read():
    r = _cli(["embed-images", "/nonexistent/x.png"])
    assert r.returncode == 2
    assert "embed-images requires a model" in r.stderr
    assert "cannot read" not in r.stderr


def test_complete_missing_model_face_before_reads():
    r = _cli(["complete", "hi"])
    assert r.returncode == 2
    assert "--model is required" in r.stderr
def test_cli_capability_refusal_transcribe():
    """The CLI capability check rides the real mock rows through the
    client door."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        with open(wav, "wb") as f:
            f.write(b"RIFFxxxx")
        env = {"LLMKIT_TRANSCRIBE_MODEL": "mock/helmsman"}
        r = _cli(["transcribe", wav], env_extra=env)
        assert r.returncode != 0
        assert "has 'transcription': False" in r.stderr
        assert "no transcription-capable models" in r.stderr


def test_cli_capability_refusal_speak():
    env = {"LLMKIT_SPEAK_MODEL": "mock/helmsman"}
    r = _cli(["speak", "hello world"], env_extra=env)
    assert r.returncode != 0
    assert "has 'synthesis': False" in r.stderr
    assert "no synthesis-capable models" in r.stderr


def test_cli_empty_flag_is_no_model():
    env = {"LLMKIT_TRANSCRIBE_MODEL": ""}
    r = _cli(
        ["transcribe", "/nonexistent/x.wav", "--transcribe-model", ""],
        env_extra=env,
    )
    assert r.returncode == 2
    assert "transcribe requires a model" in r.stderr
    assert "cannot read" not in r.stderr
