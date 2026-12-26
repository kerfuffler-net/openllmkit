"""Tests for the media-generation contract (spec 117): the typed
generate_image intent and its row gate, the mock's record faces, the
AudioBlock boundary faces, and the byte cap's audio accounting."""

from __future__ import annotations

import asyncio

import pytest

import llmkit
from llmkit import (
    AsyncLLMClient,
    AudioBlock,
    ChatResponse,
    ClientConfig,
    LLMClient,
    Message,
    Role,
)
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
    LLMKitRequestTooLargeError,
)
from llmkit.messages import validate_messages
from llmkit.providers.mock import MockLLMProvider


class TestGenerateImageEndToEnd:
    """The row gate rides the catalog: a client-level call proves the
    image_output row survives compose() -- its absence cannot fail
    quietly here."""

    def test_client_generate_image_returns_prose_and_media(self):
        client = LLMClient(default_provider="mock")
        try:
            resp = client.generate_image("a red dot", model="mock/canvas")
            assert isinstance(resp, ChatResponse)
            assert len(resp.media) == 1
            assert isinstance(resp.media[0], llmkit.MediaBlock)
            assert resp.media[0].media_type == "image/png"
            assert isinstance(resp.media[0].data, bytes)
            assert resp.media[0].data
        finally:
            client.close()

    def test_client_generate_image_refuses_not_capable_model(self):
        # mock/helmsman rides no bundled catalog row, so the engine gate
        # passes (absent row = the provider's face decides) and the
        # provider's own row gate refuses -- one face, typed.
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(LLMKitNotSupportedError):
                client.generate_image("no icon", model="mock/helmsman")
        finally:
            client.close()


class TestEngineGates:
    def test_options_non_dict_refuses_typed(self):
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(LLMKitRequestError, match="options must be a dict"):
                client.generate_image("x", model="mock/canvas", options=["nope"])
        finally:
            client.close()

    def test_empty_text_refuses_typed_before_resolution(self):
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(LLMKitRequestError, match="non-empty string"):
                client.generate_image("", model="mock/canvas")
        finally:
            client.close()

    def test_usage_less_response_survives_the_retry_loop(self):
        # A provider returning no usage rides the same face complete()
        # already passes to the retry logger -- pinned here.
        mock = MockLLMProvider()
        mock.responses["generate_image"] = ChatResponse(
            text="scripted", raw={}, model="mock/canvas", provider="mock",
            usage=None, finish_reason="stop",
        )
        client = LLMClient(default_provider="mock")
        try:
            client.swap_provider("mock", mock)
            resp = client.generate_image("x", model="mock/canvas")
            assert resp.text == "scripted"
            assert resp.usage is None
        finally:
            client.close()


class TestMockGenerateFaces:
    def test_async_twin_records_its_own_method(self):
        async def _face():
            client = AsyncLLMClient(default_provider="mock")
            try:
                await client.agenerate_image("async dot", model="mock/canvas")
                mock = client.get_provider("mock")
                assert mock.calls[-1].method == "agenerate_image"
                assert mock.calls[-1].model == "canvas"
            finally:
                await client.aclose()
        asyncio.run(_face())

    def test_scripted_chatresponse_rides_through(self):
        mock = MockLLMProvider()
        scripted = ChatResponse(
            text="scripted", raw={}, model="mock/canvas", provider="mock",
            usage=None, finish_reason="stop",
        )
        mock.responses["generate_image"] = scripted
        assert mock.generate_image("canvas", "x") is scripted

    def test_scripted_dict_refuses_loud(self):
        mock = MockLLMProvider()
        mock.responses["generate_image"] = {"text": "silently wrong"}
        with pytest.raises(LLMKitConfigurationError, match="ChatResponse"):
            mock.generate_image("canvas", "x")
        assert mock.calls[-1].raised_error is not None

    def test_unknown_model_id_rides_trust_doctrine(self):
        mock = MockLLMProvider()
        resp = mock.generate_image("llava", "x")
        assert len(resp.media) == 1


class TestAudioBlockBoundary:
    def test_validate_messages_accepts_audio_blocks(self):
        validate_messages([Message(Role.USER, [AudioBlock(data=b"abc")])])

    def test_non_bytes_data_refuses_typed(self):
        with pytest.raises(LLMKitRequestError, match="AudioBlock.data must be bytes"):
            validate_messages([Message(Role.USER, [AudioBlock(data=None)])])

    def test_empty_media_type_refuses_typed(self):
        with pytest.raises(
            LLMKitRequestError, match="AudioBlock.media_type must be a non-empty string"
        ):
            validate_messages([Message(Role.USER, [AudioBlock(data=b"a", media_type="")])])

    def test_unknown_block_label_names_every_member(self):
        with pytest.raises(LLMKitRequestError) as err:
            validate_messages([Message(Role.USER, [{"oops": 1}])])
        assert "AudioBlock" in str(err.value)


class TestMessageCapCountsAudio:
    def test_audio_bytes_count_toward_the_cap(self):
        cfg = ClientConfig(default_provider="mock", max_message_bytes=32)
        client = LLMClient(cfg)
        try:
            with pytest.raises(LLMKitRequestTooLargeError):
                client.complete(
                    [Message(Role.USER, [AudioBlock(data=b"z" * 64)])],
                    model="mock/helmsman",
                )
        finally:
            client.close()

    def test_small_audio_rides_under_the_cap(self):
        cfg = ClientConfig(default_provider="mock", max_message_bytes=4096)
        client = LLMClient(cfg)
        try:
            resp = client.complete(
                [Message(Role.USER, [AudioBlock(data=b"z" * 32)])],
                model="mock/helmsman",
            )
            assert resp.text
        finally:
            client.close()


class TestBlocksInHomeAlls:
    def test_star_import_face_carries_the_new_blocks(self):
        import llmkit.messages as m
        import llmkit.types as t
        assert "AudioBlock" in m.__all__
        assert "MediaBlock" in t.__all__


class TestEngineEditHelpers:
    """The edit face's engine helpers, pinned directly: the gate
    fires before any I/O (the ordering law), the sniff reads magic
    bytes only, and the resolver turns a path into the pair the
    provider wire rides."""

    def test_edit_gate_verdicts(self):
        from llmkit.client_engine import _edit_input_gate

        with pytest.raises(LLMKitNotSupportedError, match="image_edit"):
            _edit_input_gate(
                {"image_output": True, "image_edit": False},
                "gemini", "gemini-3.1-flash-image")
        assert _edit_input_gate(None, "gemini", "m") is None
        assert _edit_input_gate(
            {"image_edit": True}, "gemini", "gemini-3-pro-image") is None

    def test_resolver_faces(self, tmp_path):
        from llmkit.client_engine import _resolve_image_input

        data, mime = _resolve_image_input(b"\x89PNG\r\n\x1a\nabc")
        assert (data, mime) == (b"\x89PNG\r\n\x1a\nabc", "image/png")
        assert _resolve_image_input(b"\xff\xd8\xff\xe0x")[1] == "image/jpeg"
        assert _resolve_image_input(
            b"RIFF\x00\x00\x00\x00WEBPVP8 ")[1] == "image/webp"
        png = tmp_path / "in.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\nfrom-file")
        got, got_mime = _resolve_image_input(str(png))
        assert got == b"\x89PNG\r\n\x1a\nfrom-file" and got_mime == "image/png"
        with pytest.raises(LLMKitRequestError, match="could not be read"):
            _resolve_image_input(str(tmp_path / "missing.png"))
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        with pytest.raises(LLMKitRequestError, match="is empty"):
            _resolve_image_input(str(empty))

    def test_sniff_refuses_unknown_magic(self):
        from llmkit.client_engine import _sniff_image_mime

        with pytest.raises(LLMKitRequestError, match="recognized image format"):
            _sniff_image_mime(b"GIF89a\x01\x00\x01\x00")


class TestGenerateImageEditFace:
    """The edit face: input bytes/paths resolve engine-side (the read
    and magic-byte sniff happen at the door), the row's image_edit
    gate refuses typed before any spend, and the resolved pair rides
    to the provider. The generation face (no input) is byte-unchanged
    by this class's absence of it."""

    def test_input_shape_refuses_typed(self):
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(
                LLMKitRequestError, match="non-empty image bytes"
            ):
                client.generate_image(
                    "x", model="mock/canvas", input=b"")
            with pytest.raises(
                LLMKitRequestError, match="bytes or a path"
            ):
                client.generate_image(
                    "x", model="mock/canvas", input=17)
        finally:
            client.close()

    def test_bytes_input_rides_e2e(self):
        client = LLMClient(default_provider="mock")
        try:
            resp = client.generate_image(
                "edit this", model="mock/canvas",
                input=b"\x89PNG\r\n\x1a\nfake")
            assert isinstance(resp, ChatResponse)
            assert len(resp.media) == 1
            # The resolved pair reached the provider (not a silent
            # fallback to the generation face).
            assert client._providers["mock"].calls[-1].inputs == (
                (b"\x89PNG\r\n\x1a\nfake", "image/png"),)
        finally:
            client.close()

    def test_path_input_reads_and_sniffs_magic(self, tmp_path):
        png = tmp_path / "input.png"
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"pixels"
        png.write_bytes(png_bytes)
        client = LLMClient(default_provider="mock")
        try:
            resp = client.generate_image(
                "same pose", model="mock/canvas", input=str(png))
            assert len(resp.media) == 1
            # The pair is the READ bytes (the engine resolved the
            # path), not the path string itself.
            assert client._providers["mock"].calls[-1].inputs == (
                (png_bytes, "image/png"),)
        finally:
            client.close()

    def test_unknown_magic_refuses_typed(self):
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(
                LLMKitRequestError, match="recognized image format"
            ):
                client.generate_image(
                    "x", model="mock/canvas", input=b"GIF89a" + b"00")
        finally:
            client.close()

    def test_edit_gate_refuses_row_without_the_key(self):
        # mock/sketch generates but carries no image_edit: the edit
        # face refuses typed (the door fires before any artifact;
        # helmsman's generation gate never sees this face).
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(LLMKitNotSupportedError, match="image_edit"):
                client.generate_image(
                    "edit this", model="mock/sketch",
                    input=b"\x89PNG\r\n\x1a\nfake")
        finally:
            client.close()

    def test_edit_face_async_parity(self):
        async def _face():
            client = AsyncLLMClient(default_provider="mock")
            try:
                resp = await client.agenerate_image(
                    "edit this", model="mock/canvas",
                    input=b"\x89PNG\r\n\x1a\nfake")
                assert len(resp.media) == 1
            finally:
                await client.aclose()

        asyncio.run(_face())


class TestGenerateAudioFace:
    """The music door: generate_audio rides the audio_output
    capability through the same gates as the image door (the row gate
    fires before any spend; the mock's canvas carries the key, sketch
    carries image_output without it -- the live refusal face)."""

    def test_shape_refuses_typed(self):
        client = LLMClient(default_provider="mock")
        try:
            with pytest.raises(
                LLMKitRequestError, match="non-empty string"
            ):
                client.generate_audio("", model="mock/canvas")
            with pytest.raises(
                LLMKitRequestError, match="dict or None"
            ):
                client.generate_audio(
                    "x", model="mock/canvas", options=["fast"])
        finally:
            client.close()

    def test_rides_e2e_on_stamped_row(self):
        client = LLMClient(default_provider="mock")
        try:
            resp = client.generate_audio(
                "a four-bar loop in D", model="mock/canvas")
            assert isinstance(resp, ChatResponse)
            assert len(resp.media) == 1
            assert resp.media[0].media_type == "audio/mpeg"
            record = client._providers["mock"].calls[-1]
            assert record.method == "generate_audio"
        finally:
            client.close()

    def test_row_gate_refuses_row_without_the_key(self):
        client = LLMClient(default_provider="mock")
        try:
            # sketch carries image_output without audio_output; the
            # mock's bundled-catalog world is empty, so the engine's
            # row gate passes the absent row and the PROVIDER gate
            # fires -- pinned to the exact door's phrase.
            with pytest.raises(
                LLMKitNotSupportedError,
                match="does not declare audio_output; use mock/canvas",
            ):
                client.generate_audio("x", model="mock/sketch")
            assert client._providers["mock"].calls[-1].method == (
                "generate_audio")
        finally:
            client.close()

    def test_async_parity(self):
        async def _face():
            client = AsyncLLMClient(default_provider="mock")
            try:
                resp = await client.agenerate_audio(
                    "loop it", model="mock/canvas")
                assert len(resp.media) == 1
            finally:
                await client.aclose()

        asyncio.run(_face())


def test_media_generation_records_usage_like_every_other_engine():
    # The media epilogue records the provider's per-modality usage
    # like every other engine (uniform accounting): one call, one
    # accumulation on client.usage. The learner skips the pair
    # (messages=None) -- the estimator cannot model media input.
    client = LLMClient(default_provider="mock")
    try:
        resp = client.generate_image("a red dot", model="mock/canvas")
        assert resp.usage is not None
        assert resp.usage.get("output_tokens", 0) > 0
        assert client.usage.input_tokens == resp.usage.get("input_tokens")
        assert client.usage.output_tokens == resp.usage.get("output_tokens")
    finally:
        client.close()


def test_media_generation_records_usage_async_parity():
    async def _face():
        client = AsyncLLMClient(default_provider="mock")
        try:
            resp = await client.agenerate_audio("loop it", model="mock/canvas")
            assert resp.usage is not None
            assert resp.usage.get("output_tokens", 0) > 0
            assert client.usage.output_tokens == resp.usage.get("output_tokens")
        finally:
            await client.aclose()

    asyncio.run(_face())
