# Changelog

## 1.2.0 — 2026-12-25

The generate family ships provider-agnostic: `generate_image` gains
the input/edit face (raw bytes or a file path beside the prompt, read
at the door and magic-sniffed; the row's `image_edit` capability
gates before I/O) and `generate_audio` opens the music door —
sync/async twins riding the standard retry loop and the
record-and-learn epilogue (the provider's per-modality usage face now
accumulates on `client.usage` like every other engine; the learner
skips media requests, the estimator cannot model media input).
Reliability hardening: the resolved-row
cache's private-copy law at every face, the async close/aclose
teardown parity under the shared release policy, the pricing shape
gates one home for both doors, the retry wait's absolute ceiling
under an infinite budget, the capability scan's read-level failure
faces, and one dispatch map for capability-to-default-field
resolution.

**Breaking:** consumer model-data paths are now confined by default.
`ClientConfig.confine_model_data` (default `True`) governs the no-root
face: an absolute `model_data_files` path without `model_data_dir`
refuses typed at construction (a config-supplied absolute path would
read an arbitrary file). Set `model_data_dir` to confine paths to one
directory, or pass `confine_model_data=False` to opt out. Relative
paths without a root stay the caller's CWD-relative configuration.
Specs 070/100/020/092 carry the law.

**Breaking:** the shared `audio` capability key is hard-split into
`audio_transcribe` (audio input -> text) and `audio_speak` (audio
output) -- no back-compat alias; bundled data, the CLI grade, and
`CAPABILITY_FIELDS` ride the new rows in the same release. `TranscriptionResult.duration`
widens to `float | None`: `None` is the honest unknown when the wire
carries no duration face (the gemini transcribe wire does not).
Specs 020/050/117 carry the law.

## 1.1.0 — 2026-12-18

The OpenAI Responses API ships as a first-class provider,
`openai-responses`: the native `/v1/responses` wire with chat,
SSE streaming, tool calling, state round-trips passed through
provider options, and the shared typed error map. Model strings
choose the wire: `openai-responses/<model>` routes to Responses,
`openai/<model>` keeps Chat Completions as the default OpenAI
face; the vLLM wire is unchanged.

Client-surface features: `check_model_capability` gained the
`policy` knob (`on` by default — fail-closed on an unverifiable
model; `inherit` is the explicit fail-open opt-out riding on
trust; `off` skips the listing);
`ModelInfo` exposes typed capability verdicts (`api_caps` with
the exhaustive mark) while `raw` keeps the verbatim provider
payload; `LLMKitStreamTextOverflowError` imports from the
package root.

Reliability hardening: the credential transport guard (cleartext
HTTP refusal) enforces default-on at the client seam; provider
caches serve under the client lock; transport client creation is
exactly-once with a per-thread sync bridge; the
malformed-envelope family (bad usage shapes, broken tool-call
frames) reports typed diagnoses; REPL turns persist tool-use
content intact.

Bundled model data refresh: gpt-6.2-astra, gpt-6.2-sol, and gpt-6.1-terra
gain context_window 1,050,000 and max_output_tokens 128,000; gpt-6.3-astra
joins at $8.00/$40.00 (cached $0.40) with context_window 1,050,000 input /
922,000 cached / 128,000 output; the Gemini pro-image pair
(gemini-3-pro-image, nano-banana-pro-preview) prices in at $2.00/$12.00.

The OpenAI Responses wire enforces a route-keyed minimum output of 16
tokens: an ask below the floor rises to it (with a warning naming floor
and ask), a caller's own native max_output_tokens lifts too, and asks at
or above the floor never clamp. The chat wire declares no floor.

Consumer model data may declare a top-level `reasoning` block. The blocks
capture at load and merge in file order, and are attached to the resolved
row as `ModelInfo.consumer_reasoning_block` (a runtime-only field, never
parsed from files). Consumer profiles shadow shipped profile names with
the shipped block as the fallback, and a consumer row may reference a
shipped profile without embedding it.

## 1.0.0 — 2026-12-11

Initial stable release; published to PyPI from `^/tags/openllmkit-1.0.0`.
Provider-agnostic chat/stream/embed/transcribe/speak over one client face;
bench, pricing, and the model-info catalog; the transport law and the typed
error hierarchy.
