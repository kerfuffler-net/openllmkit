"""The Gemini media/codec helpers: one canonical home.

The audio and image media faces the typed doors ride: PCM->WAV
wrapping, container snarfing, rate parsing, the synthesis and
transcription canonical faces, the media-part extractor, and the
TTS/STT/image/music payload builders. One-way chain: helper modules import
convert/parse, never the provider module.
"""

from __future__ import annotations

import re

from typing import Any

from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role
from llmkit.types import SynthesisResult, TranscriptionResult

from llmkit.providers.gemini.parse import _media_from_parts, _parse_response
from llmkit.providers.gemini.convert import _build_chat_payload

from llmkit.constants import SPEAK_CAPABILITY


# The TTS models ship a fixed 24 kHz PCM stream; a bare audio/ mime
# rides that rate, a data:-prefixed face carries its own.
_AUDIO_SAMPLE_RATE = 24000


# The canonical WAV header this wrapper composes for raw PCM.
_WAV_HEADER_BYTES = 44

# A rate parameter names itself at a parameter boundary: a ``;rate=N``
# parameter or the mime-head's first parameter -- never a ``rate=``
# tail inside ``bitrate=`` or ``samplerate=``.
_PARAM_RATE_RE = re.compile(r"(?:^|;)rate=(\d+)")


def _pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw PCM (16-bit mono little-endian) in a minimal canonical
    WAV (RIFF) header.

    Bytes already carrying a RIFF/WAVE container ride through
    unchanged.
    """
    if pcm[:4] in (b"RIFF", b"RIFX"):
        return pcm
    data_size = len(pcm)
    channels, width = 1, 2
    header = (
        b"RIFF"
        + (36 + data_size).to_bytes(4, "little")
        + b"WAVE"
        + b"fmt "
        + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + sample_rate.to_bytes(4, "little")
        + (sample_rate * channels * width).to_bytes(4, "little")
        + (channels * width).to_bytes(2, "little")
        + (width * 8).to_bytes(2, "little")
        + b"data"
        + data_size.to_bytes(4, "little")
    )
    return header + pcm


def _audio_container_mime(audio: bytes) -> str:
    """The audio container face the bytes carry: WAV, MP3, FLAC, Ogg.

    The typed STT door rides the container's honest mime on the wire
    -- a bare ``audio/wav`` claim over MP3 bytes is the lie that gets
    the request refused server-side. Anything else refuses typed;
    ``client.transcribe`` accepts container-bearing bytes only.
    """
    if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        return "audio/wav"
    if audio[:3] == b"ID3" or (
        len(audio) >= 2 and audio[0] == 0xFF and (audio[1] & 0xE0) == 0xE0
    ):
        return "audio/mpeg"
    if audio[:4] == b"OggS":
        return "audio/ogg"
    if audio[:4] == b"fLaC":
        return "audio/flac"
    raise LLMKitRequestError(
        "gemini transcribe: the audio container "
        f"{bytes(audio[:8])!r} has no mime face this door claims "
        "(WAV/MP3/FLAC/Ogg); pass a supported container"
    )


def _mime_rate(mime: str) -> "int | None":
    """The ``rate=`` face in a mime's parameter section (a ``;`` or
    mime-head boundary names it; ``bitrate=`` tails are not rates)."""
    match = _PARAM_RATE_RE.search(mime)
    if match is None:
        return None
    rate = int(match.group(1))
    if not 0 < rate <= 1_000_000:
        # Outside the honest PCM range (incl. 0 and negatives): the
        # caller refuses loud, never a ZeroDivision/Oversize lie.
        return None
    return rate


def _audio_sample_rate(mime: str) -> "int | None":
    """The PCM rate a synthesis face's mime carries.

    ``rate=N`` faces parse their rate (bounded to the honest
    1..1,000,000 PCM range); bare ``audio/*`` that names PCM or L16
    (the TTS models' voice stream) rides the module constant.
    ``None`` means nothing honest is named -- the caller refuses
    loud, never a guessed header.
    """
    if mime.startswith("data:"):
        return _mime_rate(mime)
    if mime.startswith("audio/"):
        if "rate=" in mime:
            return _mime_rate(mime)
        if "pcm" in mime.lower() or "l16" in mime.lower():
            # The TTS models' fixed little-endian PCM stream: the
            # wire names the family, the rate rides the model.
            return _AUDIO_SAMPLE_RATE
        # A container mime (mp3, ogg, wav, ...) names no PCM rate.
        return None
    return None


def _synthesis_result(
    provider_key: str, model: str, mt: str, payload: bytes,
) -> SynthesisResult:
    """One TTS response's canonical face.

    Raw PCM wraps in the canonical WAV header (SynthesisResult's
    container law); a container that already carries a RIFF/WAVE
    header rides through with the fmt chunk's own rate read (a real
    WAV at 48 kHz reports 48000, never the bare mime's default). A
    media_type with no rate in 1..1,000,000, an audio face the
    wrapper doesn't claim, or a malformed wrapped rate refuses
    typed -- never a guessed header.
    """
    if not (mt.startswith("audio/") or mt.startswith("data:")):
        raise LLMKitNotSupportedError(
            provider_key, SPEAK_CAPABILITY,
            f"speech synthesized {mt!r}; the wire named no audio face "
            "this wrapper claims",
        )
    if len(payload) >= 44 and payload[:4] == b"RIFF" and payload[8:12] == b"WAVE":
        wav_rate = int.from_bytes(payload[24:28], "little")
        if not 0 < wav_rate <= 1_000_000:
            raise LLMKitProviderError(
                provider_key, None,
                "synthesis payload carries a malformed WAV rate "
                f"{wav_rate}; refusing the corrupt container",
            )
        return SynthesisResult(
            audio=payload,
            model=model,
            duration=round((len(payload) - _WAV_HEADER_BYTES) / 2 / wav_rate, 3),
            sample_rate=wav_rate,
        )
    rate = _audio_sample_rate(mt)
    if rate is None:
        raise LLMKitNotSupportedError(
            provider_key, SPEAK_CAPABILITY,
            f"media_type {mt!r} carries none or no honest rate; an "
            "audio face with a rate outside 1..1,000,000 has no "
            "honest SynthesisResult face",
        )
    audio = _pcm_to_wav(payload, rate)
    samples = max(0, (len(audio) - _WAV_HEADER_BYTES) // 2)
    return SynthesisResult(
        audio=audio,
        model=model,
        duration=round(samples / rate, 3),
        sample_rate=rate,
    )


def _extract_media_part(
    provider_key: str, data: dict[str, Any],
) -> "tuple[str, bytes]":
    """One typed media door's single media part, typed.

    A missing/non-object candidates or content face, an undecodable
    payload, or anything other than exactly one media part refuses
    typed (the payload law); a text-only speech response -- the model
    heard nothing -- refuses the same way, never a silent
    first-part pick.
    """
    # Malformed-envelope gate: a non-object body (array/scalar) refuses
    # typed before the dict readers -- the candidates guard below
    # fires only on a dict body.
    if not isinstance(data, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"media response body is a {type(data).__name__}, "
            "not an object (malformed envelope)",
        )
    candidates = data.get("candidates") or []
    if not candidates or not isinstance(candidates, list):
        raise LLMKitProviderError(
            provider_key, None,
            "200 response carries no candidates (malformed envelope)",
        )
    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"candidates[0] is a {type(candidate).__name__}, "
            "not an object (malformed envelope)",
        )
    content = candidate.get("content") or {}
    if not isinstance(content, dict):
        raise LLMKitProviderError(
            provider_key, None,
            f"response content is a {type(content).__name__}, "
            "not an object (malformed payload)",
        )
    media = _media_from_parts(content.get("parts") or [], provider_key)
    if len(media) != 1:
        raise LLMKitProviderError(
            provider_key, None,
            f"expected exactly one media part, got {len(media)} "
            "(the typed media doors claim one audio or image face "
            "per response)",
        )
    block = media[0]
    return block.media_type, block.data


def _transcription_result(
    provider_key: str, model: str,
    data: dict[str, Any], language: str | None,
) -> TranscriptionResult:
    """One STT response's canonical face: the transcript text beside
    its canonical usage, the requested language echoed in
    ``language`` (the wire has no detection face).

    A no-text response refuses typed -- a SPEECH model transcribing
    non-audio is a wire shape this face does not claim, never a
    silent empty transcript.
    """
    parsed = _parse_response(provider_key, model, data)
    if not parsed.text:
        raise LLMKitProviderError(
            provider_key, None,
            "gemini transcription returned no text; a SPEECH model "
            "transcribing non-audio is a wire shape this face refuses "
            "(the model heard no speech)",
        )
    return TranscriptionResult(
        text=parsed.text,
        language=language,
        model=parsed.model or model,
        usage=parsed.usage,
        duration=None,
        note=None,
    )


def _build_image_payload(
    model: str,
    messages: list[Message],
    **kwargs: Any,
) -> dict[str, Any]:
    """One image-generation request payload: the completion template's
    full payload face (its riders ride through unmodified), with the
    IMAGE response modality forced on. The chat payload's own option
    validation keeps shared options honest."""
    payload = _build_chat_payload(model, messages, **kwargs)
    generation = payload.setdefault("generationConfig", {})
    generation["responseModalities"] = ["IMAGE"]
    return payload


def _build_music_payload(
    model: str,
    messages: list[Message],
    **kwargs: Any,
) -> dict[str, Any]:
    """One music-generation request payload: the completion template's
    full payload face, with the AUDIO response modality forced on (the
    music arm of the media-generation doors; no voice seat -- the
    lyria wire takes no speechConfig)."""
    payload = _build_chat_payload(model, messages, **kwargs)
    generation = payload.setdefault("generationConfig", {})
    generation["responseModalities"] = ["AUDIO"]
    return payload


def _build_media_payload(
    model: str,
    text: str,
    *,
    voice_name: str | None = None,
) -> dict[str, Any]:
    """One TTS request payload: the generateContent shape with an
    AUDIO response modality and the voice's seat inside speechConfig
    (the wire's prebuiltVoiceConfig form)."""
    payload = _build_chat_payload(model, [Message(Role.USER, text)])
    generation = payload.setdefault("generationConfig", {})
    generation["responseModalities"] = ["AUDIO"]
    if voice_name is not None:
        generation["speechConfig"] = {
            "voiceConfig": {
                "prebuiltVoiceConfig": {"voiceName": voice_name}
            }
        }
    return payload


def _build_media_payload_for_audio_input(
    model: str,
    messages: "list[Message]",
    language: str | None = None,
) -> dict[str, Any]:
    """One STT request payload: the audio rides inlineData (the
    AudioBlock's conversion); a language prompt steers the wire's
    transcription (it has no detection face)."""
    payload = _build_chat_payload(model, messages)
    if language:
        contents = payload.get("contents")
        if contents:
            part = contents[0]
            part["parts"] = [
                {"text": f"Transcribe this audio in {language}."}
            ] + part.get("parts", [])
    return payload
