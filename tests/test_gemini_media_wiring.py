"""Tests for the Gemini provider's media wiring (spec 117): the
payload shapes, the response-side media lift, the canonical result
faces, and the bundled capability rows -- transport-stubbed, no
network."""

from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmkit import AudioBlock, Message, Role
from llmkit.client_engine import _speak_options, _SpeakOp
from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitRequestTooLargeError,
)
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.gemini.media import (
    _audio_container_mime,
    _mime_rate,
    _audio_sample_rate,
    _build_image_payload,
    _build_media_payload,
    _build_music_payload,
    _pcm_to_wav,
    _synthesis_result,
)
from llmkit.providers.gemini.parse import _media_from_parts
from llmkit.types import SynthesisResult


_MINI_WAV = _pcm_to_wav(b"\x00\x01" * 8, 24000)


def _image_envelope(mime: str = "image/png", b64: str = "aGVsbG8=") -> dict:
    return {
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"inlineData": {"mimeType": mime, "data": b64}}]},
        }],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 8},
    }


def _stub_post(provider: GeminiProvider, envelope: dict) -> MagicMock:
    """Stub the sync transport POST; returns the mock for assertions."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = envelope
    resp.text = json.dumps(envelope)
    resp.content = resp.text.encode("utf-8")
    provider._transport.post = MagicMock(return_value=resp)
    return provider._transport.post


def _stub_apost(provider: GeminiProvider, envelope: dict) -> AsyncMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = envelope
    resp.text = json.dumps(envelope)
    provider._transport.apost = AsyncMock(return_value=resp)
    provider._transport.apost.return_value.content = json.dumps(
        envelope).encode("utf-8")
    return provider._transport.apost


class TestImageGenerationWiring:
    def test_payload_rides_the_image_modality(self):
        payload = _build_image_payload(
            "gemini-3.1-flash-image", [Message(Role.USER, "a red circle")]
        )
        assert payload["generationConfig"]["responseModalities"] == ["IMAGE"]
        assert payload["contents"][0]["parts"] == [{"text": "a red circle"}]

    def test_e2e_media_lifts_on_the_response(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_post(p, _image_envelope())
        resp = p.generate_image("gemini-3.1-flash-image", "a red circle")
        called_url = post.call_args[0][0]
        assert called_url.endswith(":generateContent")
        body = post.call_args[1]["json"]
        assert body["generationConfig"]["responseModalities"] == ["IMAGE"]
        assert len(resp.media) == 1
        assert resp.media[0].media_type == "image/png"
        assert resp.media[0].data == b"hello"

    def test_prose_beside_media_not_conflated(self):
        env = _image_envelope()
        env["candidates"][0]["content"]["parts"].insert(0, {"text": "here it is"})
        envelope_parts = env["candidates"][0]["content"]["parts"]
        media = _media_from_parts(envelope_parts, "gemini")
        assert len(media) == 1

    def test_multi_media_refuses_at_typed_door(self):
        p = GeminiProvider(api_key="test-key")
        env = _image_envelope()
        env["candidates"][0]["content"]["parts"] = [
            {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}},
            {"inlineData": {"mimeType": "image/png", "data": "ZGVkZQ=="}},
        ]
        _stub_post(p, env)
        with pytest.raises(LLMKitProviderError, match="exactly one generated image"):
            p.generate_image("gemini-3.1-flash-image", "x")

    def test_empty_text_refuses(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="non-empty"):
            p.generate_image("gemini-3.1-flash-image", "")


    def test_edit_arm_rides_inline_data_beside_text(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_post(p, _image_envelope())
        png = b"\x89PNG\r\n\x1a\n" + b"pretend-pixels"
        resp = p.generate_image(
            "gemini-3.1-flash-image", "make it night",
            input=png, input_mime="image/png")
        body = post.call_args[1]["json"]
        parts = body["contents"][0]["parts"]
        assert parts[0] == {"text": "make it night"}
        assert parts[1]["inlineData"]["mimeType"] == "image/png"
        assert parts[1]["inlineData"]["data"] == base64.b64encode(
            png).decode("ascii")
        assert body["generationConfig"]["responseModalities"] == ["IMAGE"]
        assert len(resp.media) == 1

    def test_edit_arm_missing_mime_refuses_typed(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="input_mime is required"):
            p.generate_image(
                "gemini-3.1-flash-image", "x", input=b"\x89PNG\r\n\x1a\nx")

    @pytest.mark.asyncio
    async def test_edit_arm_async_rides_the_same_arm(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_apost(p, _image_envelope())
        png = b"\x89PNG\r\n\x1a\n" + b"pretend"
        resp = await p.agenerate_image(
            "gemini-3.1-flash-image", "make it night",
            input=png, input_mime="image/png")
        body = post.call_args[1]["json"]
        parts = body["contents"][0]["parts"]
        assert parts[1]["inlineData"]["data"] == base64.b64encode(
            png).decode("ascii")
        assert len(resp.media) == 1


class TestAsyncMediaTwin:
    @pytest.mark.asyncio
    async def test_agenerate_image_lifts_media(self):
        p = GeminiProvider(api_key="test-key")
        _stub_apost(p, _image_envelope())
        resp = await p.agenerate_image("gemini-3.1-flash-image", "a red circle")
        assert len(resp.media) == 1
        assert resp.media[0].data == b"hello"

    @pytest.mark.asyncio
    async def test_aspeak_carries_the_voice_seat(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_apost(
            p, _image_envelope("audio/L16;codec=pcm;rate=24000", "AAAA" * 32)
        )
        r = await p.aspeak("gemini-3.8-flash-tts", "hello", options={"voice": "Kore"})
        assert r.sample_rate == 24000
        body = post.call_args[1]["json"]
        assert body["generationConfig"]["speechConfig"]["voiceConfig"][
            "prebuiltVoiceConfig"]["voiceName"] == "Kore"


class TestMusicWiring:
    def test_payload_rides_the_audio_modality_bare(self):
        payload = _build_music_payload(
            "lyria-3.5", [Message(Role.USER, "a calm loop")]
        )
        gc = payload["generationConfig"]
        assert gc["responseModalities"] == ["AUDIO"]
        assert payload["contents"][0]["parts"] == [{"text": "a calm loop"}]
        assert "speechConfig" not in gc

    def test_e2e_media_lifts_on_the_response(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_post(p, _image_envelope(mime="audio/mpeg"))
        resp = p.generate_audio("lyria-3.5", "a calm loop")
        called_url = post.call_args[0][0]
        assert called_url.endswith(":generateContent")
        body = post.call_args[1]["json"]
        assert body["generationConfig"]["responseModalities"] == ["AUDIO"]
        assert len(resp.media) == 1
        assert resp.media[0].media_type == "audio/mpeg"
        assert resp.media[0].data == b"hello"

    def test_multi_media_refuses_at_typed_door(self):
        p = GeminiProvider(api_key="test-key")
        env = _image_envelope(mime="audio/mpeg")
        env["candidates"][0]["content"]["parts"] = [
            {"inlineData": {"mimeType": "audio/mpeg", "data": "aGVsbG8="}},
            {"inlineData": {"mimeType": "audio/mpeg", "data": "ZGVkZQ=="}},
        ]
        _stub_post(p, env)
        with pytest.raises(
            LLMKitProviderError, match="exactly one generated audio"
        ):
            p.generate_audio("lyria-3.5", "x")

    def test_empty_text_refuses(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="non-empty"):
            p.generate_audio("lyria-3.5", "")

    @pytest.mark.asyncio
    async def test_agenerate_audio_lifts_media(self):
        p = GeminiProvider(api_key="test-key")
        _stub_apost(p, _image_envelope(mime="audio/mpeg"))
        resp = await p.agenerate_audio("lyria-3.5", "a calm loop")
        assert len(resp.media) == 1
        assert resp.media[0].media_type == "audio/mpeg"


class TestSpeakWiring:
    def test_payload_rides_audio_modality_and_voice(self):
        payload = _build_media_payload("gemini-3.8-flash-tts", "hi", voice_name="Kore")
        gc = payload["generationConfig"]
        assert gc["responseModalities"] == ["AUDIO"]
        assert gc["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"] == {
            "voiceName": "Kore"
        }

    def test_e2e_synthesis_result_face(self):
        p = GeminiProvider(api_key="test-key")
        _stub_post(p, _image_envelope("audio/L16;codec=pcm;rate=24000", "AAAA" * 32))
        r = p.speak("gemini-3.8-flash-tts", "greetings")
        assert isinstance(r, SynthesisResult)
        assert r.audio.startswith(b"RIFF")
        assert r.sample_rate == 24000
        assert r.duration > 0

    def test_voice_knob_rides(self):
        p = GeminiProvider(api_key="test-key")
        post = _stub_post(p, _image_envelope("audio/L16;codec=pcm;rate=24000", "AAAA" * 32))
        p.speak("gemini-3.8-flash-tts", "hi", options={"voice": "Kore"})
        body = post.call_args[1]["json"]
        assert body["generationConfig"]["speechConfig"]["voiceConfig"][
            "prebuiltVoiceConfig"]["voiceName"] == "Kore"

    def test_unknown_options_refuse_loud(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="unsupported"):
            p.speak("m", "hi", options={"speed": 1.0})
        with pytest.raises(LLMKitRequestError, match="non-empty string"):
            p.speak("m", "hi", options={"voice": 42})

    def test_malformed_media_part_refuses_typed(self):
        p = GeminiProvider(api_key="test-key")
        env = _image_envelope("audio/pcm", "AAAA")
        env["candidates"][0]["content"]["parts"] = [  # no inlineData at all
            {"text": "the model heard no speech"}
        ]
        _stub_post(p, env)
        with pytest.raises(LLMKitProviderError, match="media"):
            p.speak("m", "hi")


class TestTranscribeWiring:
    def test_audio_rides_inline_data(self):
        from llmkit.providers.gemini.media import _build_media_payload_for_audio_input
        payload = _build_media_payload_for_audio_input(
            "gemini-3.8-flash-tts",
            [Message(Role.USER, [AudioBlock(data=b"pcm", media_type="audio/pcm")])],
            language="en",
        )
        parts = payload["contents"][0]["parts"]
        assert "Transcribe this audio in en" in parts[0]["text"]
        assert parts[1]["inlineData"]["mimeType"] == "audio/pcm"
        assert parts[1]["inlineData"]["data"]  # base64 of b"pcm"

    def test_e2e_transcription_result(self):
        p = GeminiProvider(api_key="test-key")
        env = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "hello brave new world"}]},
            }],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 5},
        }
        post = _stub_post(p, env)
        r = p.transcribe("gemini-3.8-flash-tts", _MINI_WAV)
        assert r.text == "hello brave new world"
        assert r.usage["input_tokens"] == 3
        # The transcribe wire names no duration face: None is the
        # honest unknown, never a fabricated zero.
        assert r.duration is None
        body = post.call_args[1]["json"]
        assert body["contents"][0]["parts"][0]["inlineData"]["data"]  # the base64 rode

    def test_empty_transcript_refuses_typed(self):
        p = GeminiProvider(api_key="test-key")
        env = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": ""}]},
            }],
        }
        _stub_post(p, env)
        with pytest.raises(LLMKitProviderError, match="returned no text"):
            p.transcribe("m", _MINI_WAV)

    def test_list_input_keeps_order(self):
        p = GeminiProvider(api_key="test-key")
        calls = []

        def fake_post(url, **kw):
            calls.append(kw)
            resp = MagicMock()
            resp.status_code = 200
            env = {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": f"t{len(calls)}"}]},
                }],
            }
            resp.json.return_value = env
            resp.text = ""
            return resp

        p._transport.post = MagicMock(side_effect=fake_post)
        rs = p.transcribe("m", [_MINI_WAV, _MINI_WAV])
        assert [r.text for r in rs] == ["t1", "t2"]


class TestCanonicalAudioFaces:
    def test_pcm_wraps_to_wav(self):
        w = _pcm_to_wav(b"\x00\x01" * 48, 24000)
        assert w[:4] == b"RIFF"
        assert len(w) == 44 + 96

    def test_rate_faces(self):
        assert _audio_sample_rate("audio/L16;codec=pcm;rate=24000") == 24000
        assert _audio_sample_rate("data:audio;rate=48000;x") == 48000
        assert _audio_sample_rate("audio/mpeg") is None  # a rate-less stream
        assert _audio_sample_rate("video/mp4") is None

    def test_rateless_media_type_refuses_typed(self):
        with pytest.raises(LLMKitNotSupportedError, match="no honest rate"):
            _synthesis_result("gemini", "m", "data:audio/x", b"\x00\x01" * 8)
        with pytest.raises(LLMKitNotSupportedError, match="no honest rate"):
            _synthesis_result("gemini", "m", "data:audio;rate=0", b"\x00\x01" * 8)
        with pytest.raises(LLMKitNotSupportedError, match="no honest rate"):
            _synthesis_result("gemini", "m", "data:audio;rate=-5", b"\x00\x01" * 8)


class TestBundledCapabilityRows:
    def test_image_rows_declare_image_output(self):
        doc = json.load(
            open("src/llmkit/data/gemini_models.json", encoding="utf-8")
        )
        models = doc["models"]
        for mid in (
            "gemini-3-pro-image", "gemini-3.1-flash-image",
            "gemini-3.1-flash-lite-image", "gemini-nano-banana-2.1",
            "gemini-nano-banana-3", "nano-banana-pro-preview",
        ):
            assert models[mid]["capabilities"]["image_output"] is True, mid
        assert models["gemini-3-pro-image"]["capabilities"]["image_edit"] is True


class TestContainerMimeAndDoors:
    def test_container_mime_faces(self):
        wav = _pcm_to_wav(b"\x00\x01" * 8, 24000)
        assert _audio_container_mime(wav) == "audio/wav"
        assert _audio_container_mime(b"ID3\x04" + b"\x00" * 20) == "audio/mpeg"
        assert _audio_container_mime(b"OggS0000") == "audio/ogg"
        assert _audio_container_mime(b"\xff\xfb\x00\x00") == "audio/mpeg"
        assert _audio_container_mime(b"fLaC0000") == "audio/flac"
        with pytest.raises(LLMKitRequestError, match="no mime face"):
            _audio_container_mime(b"not-audio-bytes")

    def test_mime_rate_parameter_boundary(self):
        assert _mime_rate("audio/L16;codec=pcm;rate=24000") == 24000
        assert _mime_rate("data:audio;rate=48000") == 48000
        assert _mime_rate("audio/L16;bitrate=320000") is None
        assert _mime_rate("audio/L16;samplerate=44100") is None
        assert _mime_rate("audio/L16;rate=0") is None
        assert _mime_rate("audio/L16;rate=-5") is None

    def test_speak_uses_dict_guard(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="options must be a dict"):
            p.speak("m", "hi", options=["voice"])
        with pytest.raises(LLMKitRequestError, match="options must be a dict"):
            p.generate_image("m", "hi", options=["size"])

    def test_transcribe_uses_dict_guard(self):
        p = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMKitRequestError, match="options must be a dict"):
            p.transcribe("m", b"RIFF\x00\x00\x00\x00WAVE", options=42)

    def test_wav_payload_rides_through_with_its_own_rate(self):
        p = GeminiProvider(api_key="test-key")
        wav48 = _pcm_to_wav(b"\x00\x01" * 96, 48000)
        _stub_post(
            p, _image_envelope("audio/wav", base64.b64encode(wav48).decode())
        )
        r = p.speak("m", "hi")
        assert r.sample_rate == 48000


class TestCliVoiceHop:
    def test_speak_options_carries_voice(self):
        from llmkit.cli_options import options_for
        from llmkit.cli_parser import build_parser
        opts = options_for(
            build_parser().parse_args(["speak", "hi", "--voice", "Kore"])
        )
        assert opts.voice == "Kore"


class TestMockImageDoor:
    def test_mock_canvas_rides_the_client_door(self):
        from llmkit import LLMClient
        c = LLMClient()
        r = c.generate_image("one red circle", model="mock/canvas")
        assert len(r.media) == 1
        assert r.media[0].media_type == "image/png"


class TestEngineDoorGuards:
    def test_generate_image_refuses_oversize_prompt(self):
        from llmkit import LLMClient
        c = LLMClient(max_message_bytes=32)
        with pytest.raises(LLMKitRequestTooLargeError, match="exceeds the message cap"):
            c.generate_image("x" * 64, model="mock/canvas")

    def test_image_cap_rides_the_row_window(self):
        from llmkit import LLMClient
        c = LLMClient()
        with pytest.raises(LLMKitRequestTooLargeError, match="exceeds the message cap"):
            c.generate_image(
                "x" * 5_000_000, model="gemini/gemini-3.1-flash-image"
            )

    def test_generate_image_refuses_non_dict_options(self):
        from llmkit import LLMClient
        c = LLMClient()
        with pytest.raises(LLMKitRequestError, match="options must be a dict or None"):
            c.generate_image("x", model="mock/canvas", options=["size"])

    def test_speak_refuses_non_str_before_delegation(self):
        from llmkit import LLMClient
        from llmkit.client_engine import _SpeakOp, _execute_speak_sync
        c = LLMClient()
        with pytest.raises(LLMKitRequestError, match="text must be a non-empty string"):
            _execute_speak_sync(c, _SpeakOp(model=None, text=17))


class TestEngineVoiceThread:
    def test_voice_rides_to_options(self):
        assert _speak_options(_SpeakOp(model="m", text="t", voice="Kore")) == {
            "voice": "Kore"
        }

    def test_bad_voice_refuses_typed(self):
        with pytest.raises(LLMKitRequestError, match="non-empty string"):
            _speak_options(_SpeakOp(model="m", text="t", voice=17))
