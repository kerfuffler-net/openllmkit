"""Pins for the boundary contracts: the OpenAI
stream/response envelope (a tool-call delta index must be the int
correlation key it is buffered under, the stream delta and the
response message must be objects, content must be a string where the
surface hands out text), validate_content's required-Role boundary,
configure_logging's docstring naming every accepted level, the onnx
data/lifecycle boundaries (recipe root, single-tensor image feed,
piper voice API, async teardown), and the transcribe pairing guard."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR
from llmkit.diagnostics import configure_logging
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role, _validate_content, validate_messages
from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.providers.onnx.speak_piper import _require_piper
from llmkit.providers.openai.convert import _openai_response_to_chat
from llmkit.providers.openai.sse import _accumulate_tool_call_delta, _extract_delta


def _resp(data):
    return _openai_response_to_chat("openai", "gpt-x", data)


class TestStreamDeltaObjectFace:
    def test_non_object_delta_refuses_typed(self):
        with pytest.raises(LLMKitMalformedResponseError, match="non-object delta"):
            _extract_delta({"delta": "nope", "finish_reason": "stop"}, "openai")
        with pytest.raises(LLMKitMalformedResponseError, match="non-object delta"):
            _extract_delta({"delta": [1, 2]}, "openai")

    def test_delta_content_non_string_refuses_typed(self):
        with pytest.raises(LLMKitMalformedResponseError, match="not a string"):
            _extract_delta({"delta": {"content": 7}}, "openai")

    def test_delta_happy_faces_pass(self):
        text, tcs, fr = _extract_delta(
            {"delta": {"content": "x"}, "finish_reason": "stop"}, "openai"
        )
        assert (text, tcs, fr) == ("x", None, "stop")
        # None and "" content stay the legitimate empty faces.
        assert _extract_delta({"delta": {}})[0] == ""
        assert _extract_delta({"delta": {"content": None}})[0] == ""

    def test_call_site_passes_profile_key(self):
        # A provider-keyed profile flows through; the guard's error
        # carries it (default stays "openai" for direct callers).
        with pytest.raises(LLMKitMalformedResponseError, match="non-object delta"):
            _extract_delta({"delta": 1}, "custom-key")


class TestToolCallIndexFace:
    def test_string_index_refuses_typed(self):
        in_flight = {}
        with pytest.raises(LLMKitMalformedResponseError, match="not an int"):
            _accumulate_tool_call_delta(
                in_flight, {"index": "0", "id": "a",
                            "function": {"name": "f", "arguments": "{}"}},
                "openai",
            )
        assert in_flight == {}

    def test_unhashable_index_refuses_typed_not_bare_typeerror(self):
        in_flight = {}
        with pytest.raises(LLMKitMalformedResponseError, match="not an int"):
            _accumulate_tool_call_delta(
                in_flight, {"index": ["0"]}, "openai",
            )
        assert in_flight == {}

    def test_bool_index_refuses_typed(self):
        # bool is an int subclass but not a legitimate correlation key.
        with pytest.raises(LLMKitMalformedResponseError, match="not an int"):
            _accumulate_tool_call_delta({}, {"index": True}, "openai")

    def test_int_index_happy_face_passes(self):
        in_flight = {}
        _accumulate_tool_call_delta(
            in_flight, {"index": 0, "id": "a",
                        "function": {"name": "f", "arguments": "{}"}},
            "openai",
        )
        assert in_flight[0]["id"] == "a"


class TestResponseMessageObjectFace:
    def test_non_object_message_refuses_typed(self):
        data = {"choices": [{"message": "oops", "finish_reason": None}]}
        with pytest.raises(LLMKitMalformedResponseError, match="non-object message"):
            _resp(data)

    def test_response_content_non_string_refuses_typed(self):
        data = {"choices": [{"message": {"content": 42}}]}
        with pytest.raises(
            LLMKitMalformedResponseError, match="not a string"
        ):
            _resp(data)

    def test_response_happy_face_passes(self):
        resp = _resp(
            {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
        )
        assert resp.text == "hi"


class TestValidateContentRoleContract:
    def test_roleless_call_refuses_at_the_boundary(self):
        # validate_messages is the only caller and passes a real Role;
        # the None default is gone with the boundary that never used it.
        with pytest.raises(TypeError):
            _validate_content("hello")

    def test_empty_content_message_names_the_role(self):
        with pytest.raises(LLMKitRequestError, match=r"role system:"):
            validate_messages([Message(Role.SYSTEM, "")])


class TestLoggingDocTruth:
    def test_configure_logging_doc_names_every_level(self):
        # The docstring lists exactly the set the validator accepts.
        assert '``"critical"``' in configure_logging.__doc__


class TestOnnxRecipeRootGuard:
    def test_non_object_recipe_root_refuses_typed(self, tmp_path, monkeypatch):
        from llmkit.providers.onnx import provider as onnx_mod

        monkeypatch.setattr(
            onnx_mod.json, "load", lambda f: ["not", "an", "object"]
        )
        with pytest.raises(LLMKitConfigurationError, match="not an object"):
            OnnxProvider(model_dir=str(tmp_path))


class TestEmbedImagesSingleTensorGuard:
    def test_multi_feed_image_contract_refuses_typed(self, monkeypatch):
        from llmkit.providers.onnx import provider as onnx_mod

        p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
        monkeypatch.setattr(p, "_session_for", lambda m: object())
        monkeypatch.setattr(
            p,
            "_io_contract_for",
            lambda m: {
                "input": {"modality": "image", "tensor": {"names": ["x", "y"]}},
                "output": {},
            },
        )
        with pytest.raises(LLMKitConfigurationError, match="multi-feed"):
            p.embed_images("m", [b"img"])


class TestPiperVoiceApiGuard:
    def test_piper_without_voice_api_refuses_typed(self, monkeypatch):
        import sys
        import types as pytypes

        monkeypatch.setitem(sys.modules, "piper", pytypes.ModuleType("piper"))
        with pytest.raises(LLMKitConfigurationError, match="PiperVoice"):
            _require_piper()


class TestOnnxAsyncTeardown:
    def test_aclose_clears_buffers_and_bridges(self):
        from llmkit.providers.onnx import provider as onnx_mod

        class _Transport:
            def close(self):
                pass

            async def aclose(self):
                pass

        p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
        p._session_lock = threading.Lock()
        p._sessions = {"m": object()}
        p._transcribers = {"t": object()}
        p._speakers = {"s": object()}
        p._transport = _Transport()
        asyncio.run(p.aclose())
        assert p._sessions == {}
        assert p._transcribers == {}
        assert p._speakers == {}


class TestTranscribePairingGuard:
    def test_count_mismatch_refuses_instead_of_truncating(self, monkeypatch, capsys):
        from llmkit.cli_commands import run as run_mod

        class _FakeClient:
            def transcribe(self, audio, *, model, language):
                return [SimpleNamespace(text="one")]

        monkeypatch.setattr(
            run_mod.cli_client, "resolve_model",
            lambda *a, **k: "onnx/whisper-tiny")
        monkeypatch.setattr(
            run_mod.cli_client, "read_all_inputs",
            lambda paths, loader: [b"a"] * len(paths))
        monkeypatch.setattr(
            run_mod.cli_client, "build_client_tracked",
            lambda cfg: _FakeClient())
        monkeypatch.setattr(
            run_mod.cli_client, "require_capability",
            lambda m, c, cl: True)
        opts = SimpleNamespace(
            audio=["a.wav", "b.wav", "c.wav"],
            config="cfg.toml", language=None, json=False)
        rc = run_mod.cmd_transcribe(opts)
        assert rc == EXIT_USAGE_ERROR  # the refusal is the contract; it does not truncate
        assert "refusing to pair" in capsys.readouterr().err
