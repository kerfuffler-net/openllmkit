# 276 -- `llmkit speak`

This spec documents only the
CLI shape.

## Purpose

Synthesize speech to a WAV file via the local onnx synthesis route --
deterministic, in-process, no network, no API keys.

## Usage

```
llmkit speak TEXT [--tts-model M] [--speed F] [--volume F]
                 [--sentence-pause S] [--comma-pause C] [--out FILE] [--json]
```

- `text` (one argument): the text to speak.
- `--tts-model`: `onnx/<model-id>` with a `task: "synthesis"` entry
  in `onnx_models.json` (e.g. `onnx/hfc_female`). Also read from
  `LLMKIT_SPEAK_MODEL` if unset. Fail-closed when neither is set
  (there is no default synthesis model).
- `--speed`: pace multiplier (1.0 = native pace; 2.0 = twice as
  slow, 0.5 = twice as fast). Omitted = the voice's native pace.
- `--volume`: loudness multiplier (1.0 = native).
- `--sentence-pause`: seconds of silence inserted between sentences.
- `--comma-pause`: seconds of silence inserted at clause boundaries (comma, semicolon, colon); protected number tokens (3.14, 1,000, 10:30) never split.
- `--out`: the output WAV path; default `speak-<model-id>.wav` in
  the working directory.
- `--json`: print `{out, duration, sample_rate}` instead of the
  human line.

Usage errors (missing text, missing model, unwritable `--out`) exit
2; engine errors surface through the shared debug handler; the
full exit-code map is 230's opening contract (exit 3 = internal
error). A speak
call whose client returns a LIST (0 or >1 segments) is refused with
exit 2 -- one utterance per call; the guard mirrors transcribe's
defensive re-wrap. No
shared provider flags: synthesis is a LOCAL ONNX route (the same
doctrine as `transcribe`). The result is RIFF/WAVE PCM at the
voice's declared sample rate (22,050 Hz for the bundled recipe
rows).
