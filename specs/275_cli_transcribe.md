# 275 -- `llmkit transcribe`

This spec documents only the CLI shape.

## Purpose

Transcribe audio files to text via the local ONNX whisper route --
deterministic, in-process, no network, no API keys.

## Usage

```
llmkit transcribe AUDIO [AUDIO ...] [--transcribe-model M]
                        [--language ISO] [--json]
```

- `audio` (one or more): file paths, read as bytes before any
  client construction (a missing file is a usage error, exit 2;
  the full exit-code map is 230's opening contract, including
  exit 3, internal error).
- `--transcribe-model`: `onnx/<model-id>` with a `task:
  "transcription"` entry in `onnx_models.json`
  (e.g. `onnx/whisper-tiny`). Also read from
  `LLMKIT_TRANSCRIBE_MODEL`. There is NO default transcription
  model: unset/empty means a fail-closed usage error (falsy
  fill, same convention as `LLMKIT_EMBED_MODEL`).
- `--language`: force an ISO language code; default auto-detect.
- `--json`: `{file, text, language, duration}` per file.
- Model files: `LLMKIT_ONNX_MODEL_DIR`; without it the
  provider raises naming both resolutions.

## Output

```
$ llmkit transcribe speech.wav --transcribe-model onnx/whisper-tiny
speech.wav: The quick brown fox jumps over the lazy dog.
```

## Behavior notes

- The CLI passes a LIST (nargs="+"), so the client returns a
  list of `TranscriptionResult`. The client signature is a union
  (bytes-in yields a single result), so the CLI defensively
  re-wraps a non-list result into one (fields: `text`,
  `language`, `duration`).
- The CLI also refuses a result count that differs from the
  audio-file count (`EXIT_USAGE_ERROR`): silent truncation from
  `zip()` is never served.
- A set `--transcribe-model` suppresses the "using mock provider"
  note: transcription never touches the chat provider.
- No retry flags: deterministic local calls do not fail
  transiently (local ONNX doctrine).
