# 106 -- ONNX Provider (Local Inference: Embeddings + Transcription)

**Status:** the v2 I/O surface is live.
The v2 surface (data-driven I/O contract for
embedding modalities + the transcription task, greedy Whisper ASR) is
implemented and live-validated (whisper-tiny transcription engine with
golden tests against the `openai-whisper` reference; nomic text
embedding landed after v2 with the `bert_wordpiece` transform). v1
behavior for `clip-vit-b32-vision` is preserved exactly.

**Scope decisions:**

- Greedy decoding only (no beam search, no timestamps, no no-speech
  probability). Whisper itself defaults to greedy; all additions are
  post-v1 features.
- Target model family: Whisper (HuggingFace optimum ONNX exports),
  starting with `whisper-tiny` for CPU feasibility.
- New dependencies ship as the `whisper` optional extra:
  `onnxruntime`, `tokenizers`, `soundfile`, `scipy`, `numpy`
  (`tokenizers` is required lazily at transcription time; the
  KV-cache manager is vendored in llmkit, ~150 lines). No transformers,
  no torch, no librosa (mel-spectrogram is hand-rolled on scipy/numpy and
  golden-tested against `openai-whisper`'s reference implementation).
- The embedding `io` contract replaces (does not coexist with) the v1
  `preprocess`/`embedding_dim` entry keys -- no legacy path, no
  fallback (AGENTS.md red line).
- Speech synthesis: the `speak` optional extra carries the
  piper engine (GPL-3.0-or-later, lazily imported; llmkit includes
  none of it -- see NOTICE). The recipes are data (`task:
  "synthesis"` rows naming weights + a voice config); the bundled
  `hfc_female` + `hfc_male` rows are the current roster. No streaming, no batch, no GPU -- greedy synthesis only.

## Purpose

One provider (`onnx`), one `model_dir`, one lookup. Model files run
in-process on `onnxruntime` (CPU). The provider serves three task
modes (embedding, transcription, synthesis), selected by data:

- **`task: "embedding"`** -- image / audio / text raw bytes (or strings)
  in, unit-normalized vectors out. Data-driven I/O contract; adding a
  model is a JSON entry + weights file, no code.
- **`task: "transcription"`** -- audio bytes in, text out. A generic
  encoder/decoder ASR loop written once; models are data (encoder +
  decoder-with-past ONNX graphs + HF tokenizer files).

The provider is **fail-loud, no-search** throughout: every referenced
file must exist under `model_dir`; missing files, dim mismatches, and
modality/task mismatches all raise with the offending value named.

## Motivation

v1 shipped image embeddings only, because that was the
immediate project need (MVP). The hard-coded image I/O contract
(one `[N,3,H,W]` float32 input, one unit-normalized vector output,
image-only preprocess) blocked any second model type. The near-term
need is **text transcription** (audio -> text via local Whisper), and
the library's doctrine -- model knowledge is data, not code (the one
resolve() ladder over schema-4 rows, spec 050) -- applies here too:
the I/O contract
becomes data, and the decoder loop is written once, model-agnostic.

ONNX (the interchange format) runs anything exportable to it; this spec
covers the three task shapes llmkit needs on CPU. Other exportable models
(classifiers, segmentation, non-Whisper ASR, small LLMs) are not
impossible but are out of scope until a concrete need exists.

## Grounding

v1 grounding: real CLIP ViT-B/32 ONNX export ran in-process on
onnxruntime CPU at ~22ms/image; preprocessing (resize/crop/normalize)
from data worked; zero network.

Validation notes:

- onnxruntime exposes per-model input/output names, shapes, and types
  (`session.get_inputs()/get_outputs()`); a graph may have multiple
  outputs, so output selection must be data, not a hard-coded index.
- `openai-whisper` is the **reference implementation** for golden
  tests (mel features and decoded text), not a runtime dependency.
- Audio stack available without new deps: `scipy` (FFT/mel),
  `soundfile` (decode). Missing: `librosa`, `tokenizers`.
- Standard Whisper ONNX exports (Xenova/whisper-tiny, the
  transformers.js/optimum-lineage export this spec consumes) ship
  `onnx/encoder_model.onnx` (32.9 MB fp32) +
  `onnx/decoder_model_merged.onnx` (113.7 MB fp32 -- the merged
  decoder graph whose `use_cache_branch` input selects between the
  prefill and the cached step) + the tokenizer
  set at repo root (`tokenizer.json` 2.4 MB, `merges.txt`,
  `added_tokens.json`, `special_tokens_map.json`, `config.json`,
  `generation_config.json`, `normalizer.json`). A consumer copies the
  files into `<model_dir>/whisper-tiny/` and the JSON entry resolves
  them by bare relative name. Quantized variants (`_int8`, `_q4`,
  `_bnb4`) exist in the same repos for the speed-sensitive case; the
  provider is agnostic to which variant a model id maps to (it is a
  data choice).
- HF's own runtime for the decoder loop (optimum/transformers) would
  drag in torch-family machinery; instead we vendor a small KV-cache
  manager (see "Decoder loop").

## Design

### Task modes and the entry schema

The model entry carries a `task` key (replacing the v1 implicit
image-only assumption):

```json
{
  "schema_version": 4,
  "provider": "onnx",
  "defaults": {"embed_images": true, "completion": false,
                "embedding": false, "transcription": false},
  "families": [],
  "models": {
    "clip-vit-b32-vision": {
      "capabilities": {"embed_images": true, "completion": false,
                       "embedding": false},
      "task": "embedding",
      "io": {
        "input": {
          "modality": "image",
          "transform": "image_resize_normalize",
          "params": {"resize": 224, "center_crop": true,
                      "mean": [0.48145466, 0.45782706, 0.40821073],
                      "std": [0.26862954, 0.26130258, 0.27577711]},
          "tensor": {"name": "pixel_values", "shape": ["N", 3, 224, 224],
                      "dtype": "float32"}
        },
        "output": {
          "select": "image_embeds", "postprocess": "unit_normalize",
          "embedding_dim": 512
        }
      }
    },
    "whisper-tiny": {
      "capabilities": {"transcription": true, "completion": false,
                       "embedding": false, "embed_images": false},
      "task": "transcription",
      "task_config": {
        "encoder": "encoder_model.onnx",
        "decoder": "decoder_model_merged.onnx",
        "tokenizer": "whisper-tiny",
        "mel": {"sample_rate": 16000, "n_mels": 80, "n_fft": 400,
                 "hop_length": 160, "duration": 30},
        "chunk_seconds": 30,
        "max_new_tokens": 448,
        "default_language": null
      }
    },
    "nomic-embed-text-v1.5": {
      "capabilities": {"embedding": true, "completion": false,
                       "embed_images": false, "transcription": false},
      "task": "embedding",
      "io": {
        "input": {
          "modality": "text",
          "transform": "bert_wordpiece",
          "params": {"tokenizer_file": "tokenizer.json",
                      "max_length": 512, "special_token": ""},
          "tensor": {"names": ["input_ids", "attention_mask",
                      "token_type_ids"], "shape": ["N", "T"],
                      "dtype": "int64"}
        },
        "output": {
          "select": "last_hidden_state",
          "postprocess": "masked_mean_pool_normalize",
          "embedding_dim": 768
        }
      }
    }
  }
}
```

Field contract (all under the model entry):

- `task` (str): `"embedding"` | `"transcription"` | `"synthesis"`.
  Selects the execution engine. Unknown values fail the load
  (strict-key rules, spec 050, plus an enum check); an entry with no
  `task` key skips this check (io-bearing entries need no task).
- `io` (dict, required for `task: "embedding"`): the I/O contract.
  Absent on transcription entries (the ASR I/O shape is fixed by the
  task, not per-model data).
  - `io.input.modality` (str): `"image"` | `"audio"` | `"text"`. The
    public API method must match (see API below).
  - `io.input.transform` (str): a named transform from the registry.
  - `io.input.params` (dict): transform parameters. The transform code
    is generic (resize/crop/normalize, mel-spectrogram, tokenize); the
    numbers are data.
  - `io.input.tensor` (dict): the graph's input contract --
    `name` (str), `shape` (list; dim 0 is the batch axis, symbolic
    dims allowed), `dtype` (str, e.g. `"float32"`, `"int64"`).
    Validated against `session.get_inputs()[0]` at session build --
    session-build validation is what makes a wrong name fail loud
    rather than silently (the `names` form validates every listed
    name the same way).
    (The CLIP values -- `pixel_values` /
    `image_embeds` -- are verified against the real weights in the
    bundled data; text models may use a `names` list instead of a
    single `name` for multi-feed graphs, e.g. the BERT triple. The
    `names` entries are FEED ROLES (`input_ids`, `attention_mask`,
    `token_type_ids`); the feeds build by name -- the list's order
    never encodes a role.)
  - `io.output.select` (str | int): output name or 0-based index (a
    graph may have several outputs; index 0 is NOT assumed).
  - `io.output.postprocess` (str, required): named postprocess row in
    the v1 registry (`"unit_normalize"`; `"raw"` is the identity for
    non-embedding uses). Registry rows carry their dispatch contract
    (`consumes_masks`) beside the function: the dispatch reads the
    row, never the name's prefix.
  - `io.output.embedding_dim` (int, optional): declared output dim;
    live-validated (session build for static shapes, runtime for
    dynamic) -- the v1 check, preserved.
- `task_config` (dict, required for `task: "transcription"` and
  `task: "synthesis"`; an entry declaring either task without a
  mapping task_config refuses at LOADING, beside the io checks):
  - `encoder` / `decoder` (str): `.onnx` FILE NAMES relative to
    the model's directory under `model_dir` (see Model resolution).
    Bare names — the entry does NOT repeat the model-id prefix;
    the loader resolves them against `<model_dir>/<model-id>/`.
  - `tokenizer` (str): directory name (relative to `model_dir`)
    containing the HF tokenizer set (`tokenizer.json` +
    `merges.txt` + `added_tokens.json` + `special_tokens_map.json`
    + `config.json` + `generation_config.json` + `normalizer.json`
    -- the files a standard Whisper export ships; the directory is
    copied as a unit).
  - `mel` (dict): the mel-spectrogram parameters for this model
    (`sample_rate`, `n_mels`, `n_fft`, `hop_length`, `duration`).
    Model-specific, so DATA (the "models are data" claim stays
    honest; other ASR families can differ). The mel transform code
    is generic and reads these; golden-tested against
    `openai-whisper` for the Whisper values. There is no
    `win_length` knob: the window is the hann window at `n_fft`
    (hardcoded in the transform, as in the reference).
  - `chunk_seconds` (int, metadata): audio chunking (Whisper: 30).
    NOT read by the transcriber -- chunking derives from
    `mel.duration` (`duration * sample_rate // hop_length`).
  - `max_new_tokens` (int): generation cap per chunk, spent AFTER
    the chunk's prompt (prompt rows and generated rows share the
    decoder position table). The transcriber refuses a recipe whose
    cap does not clear the continuation prompt's ceiling (223-token
    cap + 1 + 4 base = 228 rows) at build.
  - `default_language` (str | null): language forced when the caller
    does not pass one (Whisper multilingual; `null` = auto-detect via
    the first-token path, greedy).

The v1 keys `preprocess` and `embedding_dim` (top-level entry keys) are
REMOVED and replaced by `io.input.transform`/`params` and
`io.output.embedding_dim`. Schema 4 (spec 050) carries them through
the provider-extras mechanism: onnx entry extras are `task`, `io`,
`task_config` (no `preprocess`, no `embedding_dim` at entry level);
allowed in no other provider's file.

### I/O registries (data selects, code implements)

Two module-level registries live in `providers/onnx/embed_io.py` (beside the shared output-index and runtime-dimension checks), which `embedding_api.py` and `provider.py` import:

```python
TRANSFORMS: dict[str, Callable[..., np.ndarray | dict[str, Any]]]  # (payload, params) -> batch tensor (image) | the BERT triple dict (text)
POSTPROCESSES: dict[str, PostprocessContract]                      # row: .fn (output ndarray, masks=None) -> results; .consumes_masks dispatch
```

v1/v2 entries:

| registry | name | input -> output | notes |
|---|---|---|---|
| TRANSFORMS | `image_resize_normalize` | image bytes -> `[N,3,H,W]` f32 | the v1 CLIP recipe (resize, center-crop, /255, (x-mean)/std, HWC->CHW); moves from code into a registry entry, behavior unchanged |
| TRANSFORMS | `bert_wordpiece` | text strings -> the BERT triple `{input_ids, attention_mask, token_type_ids}` (int64 rows; the transform emits unpadded rows -- embed() pads to the BATCH MAX, or to the CONTRACT'S STATIC sequence dim when `io.input.tensor.shape[1]` declares one: shorter rows zero-pad, longer rows refuse typed) | `tokenizers.Tokenizer` from the model's co-located `tokenizer.json` (resolved model_dir-relative, fail-loud no-search); params: `tokenizer_file`, `max_length` (default 512), `special_token`, `query_prefix`/`document_prefix` (the model's usage prefixes; `resolve_input_prefix` selects by the call's `input_type`) -- default EMPTY for ollama parity with journaled vectors. The io contract's multi-feed `names` tensor shape feeds the triple; validated: seam-vs-direct cosine 1.000000, remote parity vs ollama's nomic-embed-text 1.0000 (drop-in swap; zero re-index). |
| POSTPROCESSES | `unit_normalize` | `[N, D]` -> list of unit vectors | the v1 behavior (dot == cosine) |
| POSTPROCESSES | `raw` | `[N, D]` -> list of rows | identity |
| POSTPROCESSES | `masked_mean_pool_normalize` | `[N, T, D]` + masks -> list of unit vectors | token-level hidden states -> sentence vectors: masked mean pool over attended positions, then unit-normalize (dot == cosine). LANDED with bert_wordpiece (nomic-embed-text-v1.5). |

Note: the mel-spectrogram path is NOT a TRANSFORMS registry entry --
it is `whisper_mel.log_mel`, called by the Whisper transcriber
(`log_mel` pads the audio and internally calls `log_mel_segment`;
the transcription task's I/O shape is fixed by the task, not
selected by data).

Unknown transform/postprocess names fail the load (name named), not the
first call. A new model family that needs a genuinely new transform is
a code edit (registry entry + tests) -- that is the expected escape
hatch and is deliberate: transforms are algorithm, params are data.

### Local file resolution (provider-specific; not model-fact resolution)

Finding the model's WEIGHTS on disk is provider-specific and stays
here. Resolving the model's FACTS goes through the client's one
ladder (spec 050): `task`, `io`, `task_config` are ORDINARY row
fields (schema-4 provider extras) merged field-by-field by resolve()
exactly like capabilities -- no separate resolution path; the
engine passes the resolved row to the provider, and session build
validates the row's io against the real weights.

- `model_dir` as v1: `model_dir=` kwarg -> `LLMKIT_ONNX_MODEL_DIR` env
  default -> hard error naming both.
- **Embedding models:** single file `<model_dir>/<model-id>.onnx`
  (v1 behavior, unchanged for CLIP).
- **Transcription models:** a directory `<model_dir>/<model-id>/`
  holding `task_config`'s referenced files. Every referenced file
  must exist under `model_dir`; a missing file fails loud at
  session build.
- `list_models()` is the live listing (v1): `<model-id>.onnx` files
  ride the disk glob; transcription and synthesis models ride their
  recipe entries and list only when the serving files exist under
  `model_dir` (the tokenizer for transcription, the weights+config
  pair for synthesis), sorted. The listing advertises what files
  exist; the io gate decides what can serve. `list_models_full()`
  raises `LLMKitNotSupportedError` (the base default; no onnx
  override ships -- the disk truth has no ModelInfo translation
  yet, so the client's resolve() (spec 050) over the bundled rows
  is the composition path). A JSON entry whose files cannot
  resolve is not listed and fails loud at session build (not hidden).

### Decoder loop (transcription, greedy, generic)

Written once in the provider (not per model). Whisper-style
encoder/decoder ASR, greedy:

1. **Chunk:** audio -> decode (soundfile) -> resample to `sample_rate`
   if needed -> mel transform (`whisper_mel.log_mel`) ->
   encoder graph -> memory key/value cache (encoder output).
2. **Per chunk, decode:**
   - language (once per file, OUTSIDE the decode loop): if
     `default_language` is null, `detect_language` runs ONE encoder
     pass over the first chunk of mel (padded/truncated to
     `chunk_frames` = `duration * sample_rate // hop_length` columns
     -- the full 30s chunk, not a 3s window) and a single `[[sot]]`
     decoder prefill with every non-language token masked to `-inf`,
     argmax over the language-token set. This mirrors
     `openai-whisper`'s "outside the decode loop" placement (so it
     does not interfere with kv-caching); the result is written into
     every chunk's prompt. The tokenizer exposes the candidate set
     (`language_token_by_code`).
   - prefill: the merged decoder graph (`use_cache_branch=False`)
     with encoder cross-attention, empty past, prompt =
     `[sot, language token (the detected one, or the forced
     `default_language` token), transcribe, notimestamps]` (the
     reference's `sot_sequence_including_notimestamps`) +
     continuation tokens (below).
   - continuation prompt (the reference's `condition_on_previous_text`
     default, ON): `[sot_prev] + last-223 text tokens` -- the
     reference's cap (`n_text_ctx//2 - 1`; 448 -> 223). Keeps
     long-audio output coherent; it is "prepend last-N tokens to the
     prompt", no extra machinery.
   - loop: sample argmax from the decoder logits (KV-cache manager
     carries past_key_values between steps, `use_cache_branch=True`)
     until the EOT token, the generated budget (`max_new_tokens`
     minus the prompt length), or the repeat guard (the 6-token tail
     seen 3 times forces EOT -- a hallucination loop never reaches
     it alone). Every step applies
     the reference's 88-token suppress set (non_speech +
     sot/translate/transcribe/sot_lm/sot_prev/nocaptions) to the
     logits, plus `SuppressBlank` on the first generated step only
     (blank + eot masked) — locked against the `openai-whisper`
     reference (`whisper_transcribe.py`).
3. **Assemble:** detokenize per-chunk token sequences
   (`tokenizers.Tokenizer.decode`, filtering to text tokens below
   EOT), concatenate with whitespace, strip the leading language
   marker.

**KV-cache manager (vendored):** `providers/onnx/whisper_kv_cache.py`,
a small class owning per-step past key/value tensors for the merged
decoder graph: slice the graph's `past_key_values` inputs/outputs by
layer, cache, and re-pack for the next step. This is the one
genuinely new code surface in v2. It is **golden-tested**: decoder
output on a fixed fixture must equal `openai-whisper`'s token sequence
(greedy) for whisper-tiny. Tied embeddings and attention masks follow
the ONNX graph's declared inputs -- nothing model-specific is
hard-coded beyond the standard Whisper merged-decoder export
convention (`decoder_model_merged.onnx` with the `use_cache_branch`
flag input) that the standard exports guarantee, asserted at session
build so a non-conforming graph fails loud.

**Dependencies:** the `whisper` extra ships `onnxruntime`,
`tokenizers`, `soundfile`, `scipy`, `numpy` (no transformers/torch).
`tokenizers` is required lazily at transcription time via
`_require_tokenizers` -- missing -> `LLMKitConfigurationError` with
the install hint `pip install llmkit[whisper]` (loud, no silent
degradation).

### Public API (follows the existing pattern exactly)

ABC (`provider.py`) additions, each with a `LLMKitNotSupportedError` default
like `embed_images`:

- `transcribe(self, model, audio: bytes | list[bytes], options=None)
  -> TranscriptionResult | list[TranscriptionResult]` -- batch
  semantics mirror `embed_images` (one input = one result, list
  in/list out).
- `aembed_audio(self, model, audios: list[bytes]) ->
  list[list[float]]` + sync `embed_audio` -- mirrors `embed_images`
  one-for-one. **Not Yet Implemented (Future):** no such method
  exists today on the ABC, the onnx provider, the client, or in
  `CAPABILITY_FIELDS`; audio embeddings remain in llmkit's scope but
  have not been built.
- `embed` (text, ABC existing) is implemented for
  `task: "embedding"` + `modality: "text"` (`nomic-embed-text-v1.5`,
  the first text model -- the io contract served it without
  provider-code changes beyond the multi-feed tensor contract).

`options` (transcribe): `language: str | None` (override
`default_language`). `temperature` is NOT an option -- it is
rejected as an unknown option (fail-closed, spec 094). Greedy is the
only decoding mode; there is no knob to switch it.

On the CLIENT surface, `language` is first-class:
`client.transcribe(audio, *, model=None, language=None)` (and the
async twin) — the engine converts it to
`options={"language": ...}` when set (`_execute_transcribe_sync/
_async`). Model facts (task, io, task_config) are read from the
CLIENT-RESOLVED row: the engine resolves the model through
`resolve_model_info` / `aresolve_model_info` (spec 050; the client
owns the resolved-row cache) and passes the row down. The client path
is deterministic-local end to end: NO retry loop, and NO usage
accumulation —
`TokenUsage` is untouched by transcription (no token billing;
the provider reports audio seconds). Each item is checked against
the `ClientConfig.max_audio_bytes` cap (`_check_audio_cap`, spec
100's 50MB default) at the engine boundary, before provider
resolution. The async embed faces (`aembed`/`aembed_images`) hop
to a worker thread (`asyncio.to_thread`) like their transcribe and
speak twins.

`TranscriptionResult` (dataclass in `types.py`, same pattern as
`ChatResponse`/`StreamChunk`): `text: str`, `language: str | None`,
`duration: float` (seconds of audio), `note: str | None` (None on a
full decode; a chunk the decoder refuses degrades -- the text
carries the chunks decoded so far -- and the note names the failed
chunk + reason).

Client (`client.py`): `transcribe(audio, *, model=None,
language=None)` and `atranscribe(...)` mirror
`embed_images`/`aembed_images`. Resolution:
`model="onnx/whisper-tiny"`. A new capability constant
`TRANSCRIBE_CAPABILITY = "transcription"` in `constants.py`;
`_CAPABILITY_ENV_HINT` gains `LLMKIT_TRANSCRIBE_MODEL`. The
client's `record_usage` treats transcription as local (no token
billing; provider reports audio seconds, like image counts today).

Capability vocabulary (`CAPABILITY_FIELDS`, spec 050): `transcription`
(audio->text) is in the vocabulary; `embed_audio` is NOT (it lands
with audio embeddings, above). `audio` (input modality flag) stays
as-is.

### Synthesis (`task: "synthesis"`)

A synthesis entry carries `task_config: {engine: "piper", weights,
config, sample_rate}` -- the weights + voice config pair under
`<model_dir>/<model-id>/`, read once per model id behind the session
lock (the same lazy-load law as the transcription engines). The
engine is piper, the `speak` extra's dependency,
_imported lazily_ -- missing -> `LLMKitConfigurationError` with the
`pip install llmkit[speak]` hint. `speak(model, text, options)`
accepts exactly: `speed` (a finite pace multiplier > 0 -- 2.0 speaks
twice as slow, 0.5 twice as fast; mapped directly to the engine's
phoneme-length control, the same unit), `volume` (1.0 = native
loudness), `sentence_pause_s` (silence inserted between sentences),
`comma_pause_s` (silence inserted at clause boundaries -- comma,
semicolon, colon; the segmentation never splits protected number
tokens such as 3.14, 1,000, 10:30).
Unknown options and non-positive values refuse (`LLMKitRequestError`). The
result is `SynthesisResult` (audio WAV bytes, model, duration
seconds, sample rate) -- deterministic per (weights, text, options);
no streaming, no batch. ABC defaults raise `LLMKitNotSupportedError`
(the embed/transcribe doctrine); a provider-side async twin hops to a
worker thread (`asyncio.to_thread`, the transcription profile).
`speed` maps DIRECTLY to the engine's phoneme-length control (same
duration-multiplier unit -- 2.0 speaks twice as slow, 0.5 twice as
fast).
Resolution: `model="onnx/<model-id>"`, `LLMKIT_SPEAK_MODEL` as the
default-rung env var, `SPEAK_CAPABILITY = "synthesis"` in the
capability vocabulary's constant home.

### Error handling (spec 090 compliance)

- Missing files / bad `task` / unknown transform / dim mismatch:
  configuration-class errors at build/call, value named, no retry
  (deterministic local failures). A modality-API mismatch raises
  `LLMKitNotSupportedError` (the typed capability refusal, not the
  configuration class) -- still fail-loud, still no retry.
- `onnxruntime` runtime errors (e.g. a corrupt graph that loads but
  fails at run): the onnxruntime exception propagates as-is (no HTTP,
  so no raw-body doctrine applies; no retry -- a deterministic local
  failure). The typed provider-failure class is
  `LLMKitProviderError`, but onnxruntime errors are not wrapped in it.
- Audio decode failures (undecodable bytes): `LLMKitRequestError`
  ("could not decode audio bytes: ...") from the decoder (caller's
  data problem, not a transient one).

### Session lifecycle

Per model id, lazy behind the existing lock (v1 stampede-free
behavior). Transcription sessions hold encoder session + decoder
session + tokenizer; the KV-cache manager is constructed per chunk
(`detect_language` and `_decode_chunk` each build one; state never
leaks across callers). `close()` drops everything (v1).

## Out of scope (v2)

- Beam search, temperature>0 sampling, word-level timestamps, no-speech
  probability, compression ratio / logprob heuristics -- all
  post-v1 features; the loop is shaped so they slot in without
  breaking the data contract, but v2 is greedy-only.
- Non-Whisper ASR models, classifiers, segmentation, small LLMs --
  no concrete need yet; the registries leave the door open.
- GPU execution (CPUExecutionProvider only; the registry shape does
  not preclude providers lists later).
- Streaming transcription (chunk-level progress events).

## Test impact

- Golden tests (the correctness backbone): the test module
  `importorskip`s `openai-whisper` (test-only reference dep, same
  doctrine as the `onnx` extra) AND the model files, so it skips
  cleanly where either is absent.
  - mel-spectrogram transform matches
    `openai-whisper.audio.log_mel_spectrogram` within the documented
    tolerance (`np.allclose`, MEL_ATOL ~1.3e-1 -- the numpy-vs-torch
    FFT path; frame counts match EXACTLY), checked at several lengths
    (5s / 31s) on deterministic seed audio, plus a chunk-slicing
    parity check against the reference.
  - whisper-tiny greedy decode (golden) equals
    `openai-whisper` transcription on the checked-in speech fixture
    (`fixtures_speech_fox.wav`, a 2.36s 22.05 kHz clip -- exercises
    the resample path) -- both the token sequence and the assembled
    text. These tests validate the mel transform, the KV-cache
    manager, and the decode loop as one chain against the installed
    reference.
- The golden tests require the real `whisper-tiny` standard export
  (~150 MB total: encoder_model 32.9 MB + decoder_model_merged
  113.7 MB + tokenizer set ~3 MB). They are **opt-in**: the module
  `importorskip`s the reference and skips the transcription golden
  unless the model files exist under `LLMKIT_ONNX_MODEL_DIR` (the mel
  golden still runs -- it needs only the filterbank + the reference).
  CI core stays fast; the golden suite runs on the dev host where the
  files live.
- Unit tests (no real weights, existing tiny-graph doctrine):
  - I/O contract validation: unknown transform/postprocess, wrong
    `task`, modality/method mismatch, `tensor` contract vs session
    mismatch, dim mismatch (existing tests updated to the `io` shape).
  - KV-cache manager: shape/layer bookkeeping on a tiny
    merged-decoder fixture (a small 1-2-layer ONNX graph
    generated like the existing `_make_tiny_model`, outputting
    past_key_values).
  - Chunking/padding: 31s audio -> 2 chunks, boundary behavior.
  - Registry purity: a data entry selecting a transform that doesn't
    exist fails the LOAD, not the call.
- Existing v1 tests (CLIP) migrate to the `io` entry shape; behavior
  asserts unchanged (512-dim unit vector, recipe from data).

## Acceptance criteria

1. `clip-vit-b32-vision` entry migrated to `io` shape; v1 tests pass
   unmodified in behavior (vector values bit-equal on the same
   weights).
2. A second embedding model type (audio OR text) is added with a JSON
   entry + transform registry entry (if new) + tests -- no provider
   code changes beyond the registry (proven by the test).
3. `client.transcribe(b"audio", model="onnx/whisper-tiny")` returns
   text equal to `openai-whisper` on the golden fixture (opt-in test).
4. `pip install llmkit` (no extras): `transcribe` raises with the
   `llmkit[whisper]` hint; nothing imports transformers/torch/librosa
   anywhere (import-scan test).
5. Missing/undecodable input fails loud with the value named; no
   retry on deterministic local errors (spec 090).
6. mypy --strict flat (no new errors), pyflakes clean, full suite
   green (golden suite skipped cleanly where files absent).

## See also

- Spec 050 (model metadata, the one resolve() ladder, schema 4 +
  provider extras, `CAPABILITY_FIELDS`)
- Spec 090 (error handling / billing), spec 094 (fail-closed kwargs)
