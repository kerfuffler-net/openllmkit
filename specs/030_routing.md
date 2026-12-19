# 030 -- Routing Rules

The `model` argument (or `LLMKIT_MODEL` env var) is parsed as:

1. Split on the FIRST `/` only (`split_model`, in `llmkit.client.base`, uses
   `partition('/')`). The model name may itself contain slashes:
   `ollama/some-org/some-model` parses to
   `("ollama", "some-org/some-model")` (organization-prefixed model
   ids stay intact).
2. Left side = provider key. Must be in the registry. Otherwise raise
   `LLMKitConfigurationError` listing the known providers
   (`Unknown provider type {type!r} ...; known: [...]` from the
   client accessor; `Unknown provider {key!r}; known: [...]` from
   `build_provider`).
3. Right side = opaque model name. Passed verbatim to the provider.
4. If no `/` is present, raise `LLMKitRequestError` with the
   message: `"Model {model!r} has no provider prefix; expected
   'provider/model' (e.g. 'ollama/llava',
   'anthropic/claude-opus-4-20250514')"`. A string with an EMPTY part
   (`provider/` or `/model`) raises `LLMKitRequestError` (per-call
   input validation):
   `"Model {model!r} is malformed; expected 'provider/model' with both
   parts non-empty"`.
5. `LLMKIT_PROVIDER` env var is a *default provider* for the
   provider-scoped methods (`list_models`, `list_models_full`,
   `ping`) and the `model_data_files` list form. It never
   participates in call routing: when the caller omits the model,
   the client uses `default_model` (from `LLMKIT_MODEL` /
   `ClientConfig.default_model`), which must carry its own
   `provider/` prefix.

Examples:

| Input                                    | Resolves to                |
|------------------------------------------|----------------------------|
| `ollama/llava`                           | Ollama, model `llava`      |
| `ollama/nomic-embed-text`                | Ollama, model `nomic-embed-text` |
| `anthropic/claude-opus-4-20250514`       | Anthropic, that model      |
| `claude-opus-4-20250514`                 | `LLMKitRequestError` |
| `LLMKIT_PROVIDER=ollama`, model=`llava`     | `LLMKitRequestError` (no prefix; the env never rescues prefixless models) |
| `LLMKIT_PROVIDER=ollama`, model=`a/b`       | `LLMKitConfigurationError` (unknown provider `a`) |

A model string without a `provider/` prefix always raises
`LLMKitRequestError` (fail-closed): no env var ever rescues
it, and `LLMKIT_PROVIDER` is never prepended to a bare
`LLMKIT_MODEL` value. If a model with a prefix is passed, the
prefix wins. This avoids the foot-gun of "I set
LLMKIT_PROVIDER=ollama but my model is
`claude-opus-4-20250514`."

The public name for the splitter is `parse_model` (a module-level
re-export: `llmkit.client.parse_model = split_model`; the root
package re-exports it, listed in the spec 020 import block). It is
the same function `_resolve` uses internally.

## Omitted-model routing (capability-aware)

When a call omits `model`, the client picks the capability's
default field first and the env hint second (`_resolve`):

| Capability | Instance default | Env hint (via `_CAPABILITY_ENV_HINT`) |
|---|---|---|
| `completion` (`complete`/`complete_stream`) | `default_model` | `LLMKIT_MODEL` |
| `embedding` (`embed`) | `default_embed_model` | `LLMKIT_EMBED_MODEL` |
| `transcription` (`transcribe`) | `default_transcribe_model` | `LLMKIT_TRANSCRIBE_MODEL` |
| `speak` (`speak`) | `default_speak_model` | `LLMKIT_SPEAK_MODEL` |

The instance defaults are themselves filled from those env vars at
construction when unset (the post-validation fallback). When no
default is found for the capability, the call raises
`LLMKitConfigurationError` naming the capability and its env hint:
`"No model specified for 'embedding' and no LLMKIT_EMBED_MODEL env
var set"` (likewise for `'completion'`/`LLMKIT_MODEL` and
`'transcription'`/`LLMKIT_TRANSCRIBE_MODEL`). `embed_images` is
local (ONNX) and resolves only via the `onnx/<model-id>` prefix or
the transcribe-style default; the capability table keys the four
network-capable capabilities. A capability not in the table raises
`LLMKitConfigurationError` ("Unknown capability ...; known: [...]")
-- never a silent completion call.
