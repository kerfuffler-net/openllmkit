# 117 — Media generation: the response face, the input block, the intent

Generated media (images, audio, music) rides the completion family's
existing shapes; nothing media-specific forks the surface. The design
was verified live against both keyed providers (2026-12-20 probes: the
Gemini families all ride `generateContent`; OpenAI's image generation
rides the Responses API's built-in tool; TTS/STT ride their dedicated
endpoints) before this spec landed.

## The pieces

### MediaBlock (response face, `llmkit.types`)

`MediaBlock` carries one generated-media artifact: `media_type` (the
MIME string exactly as the provider named it — `image/png`,
`audio/mpeg`, `audio/L16;codec=pcm;rate=24000`) and `data` (raw
bytes). Callers write the bytes out; the library never re-encodes.

`ChatResponse.media` is `list[MediaBlock]`, appended last on the
dataclass (positional constructions without the field stay
value-compatible; an empty list means the turn carried no media —
honest presence, not a guess). Text and media mix in one reply: a
music model returns its caption and its audio in one turn. Media does
NOT ride the streaming face in 1.2 — streaming media needs a chunk
shape (future work, flagged in 020's non-goals spirit).

### AudioBlock (input face, `llmkit.messages`)

`AudioBlock(data, media_type="audio/wav")` joins the
`ContentBlock` union; the derived isinstance tuple accepts it with no
further edit. Providers translate audio input to their native shape
(Gemini: `inlineData` beside the image face). Audio-in serves both
transcription-style turns and multimodal turns (ask about the audio).

### generate_image / generate_audio (the two new intents)

```python
# Today: the mock and the gemini provider both carry the face.
resp = client.generate_image("one red circle on white", model="mock/canvas")

resp = client.generate_image(
    "one red circle on white", model="gemini/gemini-3.1-flash-image",
)  # options ride the chat payload's known set (image-specific knobs
#   arrive with a provider decision, never silently dropped)
resp.media[0].data   # the bytes; resp.text carries any prose
```

- Returns `ChatResponse`: the wire IS a completion; there is no
  separate result type.
- The default chain rides the completion default (`default_model`,
  `LLMKIT_MODEL`); retries/carriers ride the standard completion retry
  loop (`retries` / `retry_budget` / `retry_backoff` accepted).
- The row gate is typed and eager: a model row present in the catalog
  whose `image_output` is False refuses
  `LLMKitNotSupportedError` BEFORE any wire call or retry spend. A row
  absent from the catalog carries no verdict (the provider's own face
  decides, like every catalog-absent face).
- The ABC default (on `LLMProvider`) raises
  `LLMKitNotSupportedError`; providers with generation-capable rows
  override. The mock and the gemini provider carry implementations
  (the gemini image rows declare `image_output`, the TTS rows ride
  `speak`, and transcription rides the same `generateContent` wire).
- The engine records the per-call usage through the media epilogue
  like every other engine: the provider's per-modality token face
  accumulates on `client.usage` (the learner skips media requests --
  the estimator cannot model media input), and the returned
  `ChatResponse.usage` also carries it for the caller.
- The mock's `CallRecord` rides no prompt field (the record face
  is `method`/`model`/`options`; tests assert on it).
- The edit face (`input`): a reference image (raw bytes or a file
  path) rides beside the prompt — the engine reads paths at the door
  and sniffs the media type from magic bytes (PNG/JPEG/WEBP), the row
  must also declare `image_edit` (the gate refuses typed before any
  spend), and the wire carries the reference as one `inlineData` part
  beside the text part.

### generate_audio / agenerate_audio (the music door)

Decided at implementation (the retiring non-goal was 1.2's park):
the lyria face rides its own `generate_audio` intent on the same
completion wire — the `audio_output` capability gates it, the payload
forces the AUDIO response modality with no voice seat (music takes no
`speak`-side speechConfig), and the result is a completion whose
`media` carries the artifact and whose `text` carries any narration.
Distinct task, distinct door from voice synthesis: `speak` stays the
voice route.

## Speech and STT: no new intent

`transcribe` and `speak` already exist as provider-generic typed
intents (result types `TranscriptionResult` / `SynthesisResult`,
local-route semantics on the ONNX arc). A `generate_speech` name would
be a third name for one concern. Gemini's batch-4 implementation
overrides these provider methods with the wire's shapes. The voice
face rides the engine's `voice` knob (request-time; a provider that
reads the voice from its model id refuses the knob typed).

## Capability vocabulary

`IMAGE_GENERATION_CAPABILITY = "image_output"` (root-exported) names
the capability; the catalog row rides `CAPABILITY_FIELDS` (missing
rows read False — bundled data needs no edit to carry the vocabulary).
`IMAGE_EDIT_CAPABILITY = "image_edit"` (the edit face's gate;
imported from `llmkit.constants`, not root-exported) and
`AUDIO_GENERATION_CAPABILITY = "audio_output"` (the music door's gate;
root-exported) join the same vocabulary; the two-door law holds —
music generation and voice synthesis are distinct tasks with distinct
rows.
`SPEAK_CAPABILITY`/`TRANSCRIBE_CAPABILITY` continue to cover the
audio doors.

## Root namespace

Root gains `AudioBlock`, `MediaBlock`,
`IMAGE_GENERATION_CAPABILITY`, `AUDIO_GENERATION_CAPABILITY`
(51 → 55); the slim-namespace pin rides the new set. No re-exports
are added.

## Non-goals (1.2)

- Image prompts ride the message cap (`max_message_bytes`) as a
  one-part user message; provider doors keep option type-guards
  (dict-or-None) so a non-dict options face refuses typed before
  the payload build. The typed STT door accepts container-bearing
  bytes only (WAV/MP3/FLAC/Ogg, refused otherwise); the synthesis
  wrapper requires an honest rate (1..1,000,000) and reads a
  wrapped WAV's own fmt rate. Media rides `candidates[0]` only.
- Known parks (1.3's call, tracked here): `_media_from_parts`
  skips non-dict `inlineData` parts silently;
  empty list transcription input returns `[]` vacuously;
  `bytearray` audio is accepted at the provider but capped as
  bytes at the engine; a bare `audio/*` synthesis mime rides the
  wire's fixed 24 kHz stream (the TTS wire emits LE PCM, so an
  `audio/L16` big-endian source must convert before the door);
  a wrapped WAV's duration assumes a canonical 44-byte header.
- Streaming media chunks.
- OpenAI's adapter (1.3; the contract fits it — image via the
  Responses tool face, TTS/STT via their endpoints — with no reshape).
