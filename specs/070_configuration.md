# 070 -- Configuration

`LLMClient` and the per-provider classes take configuration through
a layered precedence: explicit constructor argument > environment
variable > built-in default. The library never reads from a config
file; configuration is a code-and-environment concern.

## `LLMClient` constructor

```python
LLMClient(
    config: ClientConfig | None = None,    # spec 100: config dataclass
    *,
    # kwargs are _UNSET sentinels: passed (even None) overrides the
    # config field; omitted keeps it. DEFAULTS live on ClientConfig.
    default_provider: str | None = _UNSET,   # LLMKIT_PROVIDER env var
    default_model: str | None = _UNSET,      # LLMKIT_MODEL env var
    default_embed_model: str | None = _UNSET, # LLMKIT_EMBED_MODEL env var
    default_transcribe_model: str | None = _UNSET,
    default_speak_model: str | None = _UNSET, # LLMKIT_SPEAK_MODEL env var
    provider_configs: dict | None = _UNSET,  # per-provider overrides
    cost_tracking: bool | None = _UNSET,     # spec 090
    pricing: dict | None = _UNSET,          # custom pricing table: the EXPLICIT TOP RUNG of
                                             # resolve() (spec 050); never read by compute_cost
    default_retries: int | None = _UNSET,    # spec 091
    retry_budget: float | None = _UNSET,     # spec 091
    retry_backoff: float | None = _UNSET,    # spec 091
    model_data_files: list | dict | None = _UNSET,  # consumer model-data JSON (spec 050)
    max_audio_bytes: int | None = _UNSET,     # per-item audio cap for transcribe
                                             # (ClientConfig default: 50 MB,
                                             # DEFAULT_MAX_AUDIO_BYTES; must be a
                                             # positive int -- validate() rejects
                                             # zero/negative/non-int)
    max_message_bytes: int | None = _UNSET,  # per-message byte cap; None = derive
                                             # from the model's context window
                                             # (4 bytes/token, BYTES_PER_TOKEN); must
                                             # be a positive int or None
    model_data_dir: str | None = _UNSET,      # when set, every model_data_files path
                                             # must resolve (symlinks and ".."
                                             # followed) inside this directory
    confine_model_data: bool | None = _UNSET,  # consumer-data containment
                                             # default: an absolute path
                                             # refuses without model_data_dir;
                                             # False opts out (reads as given)
)
```
ClientConfig's dataclass defaults match the values above
(retries 3 / budget 30.0 / backoff 0.5 / cost_tracking True).

**The `_UNSET` sentinel rule:** every keyword argument defaults to
a private `_UNSET` sentinel. A PASSED value -- even `None` --
overrides the corresponding `ClientConfig` field (passing
`pricing=None` CLEARS the field); an OMITTED kwarg keeps the
config's value. The DEFAULTS live on `ClientConfig`, not on the
constructor signature. The caller's config object is never
mutated: the merge shallow-copies via `dataclasses.replace`.

`model_data_files` (the resolution ladder -- spec 050):
consumer-provided model-data JSON files in schema 4 (the same
schema the bundled files use; a schema-2 file fails LOUD with a
schema-version error), strict-validated at construction
(malformed files fail LOUD, never a silently-half-loaded
table). A list of paths rides under the default provider's
key; a `{provider: [paths]}` mapping names providers
explicitly. Multiple files per provider: file order is
precedence. The consumer's rows are rungs in the client's one
ladder, field by field -- a consumer EXACT row wins over a
bundled family row but never over a bundled exact row (the full
order is spec 050's resolve()). `resolve_model_info()` on the
client composes the ladder with this data; resolution is
cached per (provider, id) on the instance.

Containment is on by default: an absolute consumer path without
`model_data_dir` refuses typed at construction (a config-supplied
absolute path would read an arbitrary file); `confine_model_data=False`
is the explicit opt-out of that refusal. The knob governs the no-root
face only -- a declared `model_data_dir` confines every path regardless
of it. Relative paths stay the consumer's CWD-relative configuration:
not confined, and a `..` component reads outside the CWD.

`ClientConfig.validate()` enforces the config's own rule set at
construction (the client calls it before use): negative
`default_retries` / `retry_budget` / `retry_backoff` raise
`LLMKitConfigurationError` ("must be >= 0"), and the size caps
are validated as positive ints (`max_audio_bytes` a positive
int, `max_message_bytes` a positive int or `None` -- `None`
derives the per-message cap from the model's context window;
zero/negative/non-int values, including `bool`, raise
`LLMKitConfigurationError`).

`provider_configs` is a per-provider keyword-argument dict. Keys
are provider keys (`ollama`, `anthropic`); values are dicts
passed to the provider's constructor; the build door requires
each value's `type` field to name the provider the entry builds
(the silent key-as-type fallback was removed). Example:

```python
LLMClient(provider_configs={
    "ollama": {"type": "ollama", "base_url": "http://gpu-host.lan:11434"},
    "anthropic": {"type": "anthropic", "api_key": "sk-ant-..."},
})
```

## Env vars (the `LLMKIT_*` family)

| Var | Used by | Purpose |
|-----|---------|---------|
| `LLMKIT_PROVIDER` | `LLMClient.__init__`, `llmkit chat` | Default provider key (used for the provider-scoped methods `list_models`/`list_models_full`/`ping` and the `model_data_files` list form; never participates in call routing). Never rescues prefixless model strings -- those raise `LLMKitRequestError`. |
| `LLMKIT_MODEL` | `LLMClient.__init__`, `llmkit chat`/`complete` | Default chat model. Full `provider/model` string. |
| `LLMKIT_EMBED_MODEL` | `LLMClient.__init__`, `llmkit embed` | Default embedding model. Full `provider/model` string. |
| `LLMKIT_TRANSCRIBE_MODEL` | `LLMClient.__init__`, `llmkit transcribe` | Default transcription model (`onnx/...`). |
| `LLMKIT_SPEAK_MODEL` | `llmkit speak`, the client `speak`/`aspeak` pair | Default synthesis model. Full `onnx/<model-id>` naming a `task: "synthesis"` row. |
| `LLMKIT_EAGER_PROVIDERS` | `llmkit.providers` | Set to `1` to import every provider at first registry access instead of lazily. |
| `LLMKIT_ONNX_MODEL_DIR` | `OnnxProvider` | Default model directory when the `model_dir` kwarg is absent (spec 106). A DIRECTORY of `.onnx` files, never a single file path. Explicit kwarg wins. |

The library env vars are independent. Setting only `LLMKIT_MODEL` and not
`LLMKIT_PROVIDER` is fine: the model string already carries a
prefix, so the prefix wins and the env-only provider does not
participate in routing.
Setting only `LLMKIT_PROVIDER` and not `LLMKIT_MODEL` leaves
the client with no default model: construction succeeds, but any
call that omits the model fails closed with
`LLMKitConfigurationError` (no default model configured).

## Env vars (provider-native)

The provider classes also read provider-native env vars when their
constructor is called without an explicit override:

| Var | Used by | Purpose |
|-----|---------|---------|
| `ANTHROPIC_API_KEY` | `AnthropicProvider` | API key. |
| `ANTHROPIC_BASE_URL` | `AnthropicProvider` | Endpoint override (proxies, dev). Default `https://api.anthropic.com`. |
| `OPENAI_API_KEY` | `OpenAIProvider` | API key. |
| `OPENAI_BASE_URL` | `OpenAIProvider` | Endpoint override (proxies, dev, OpenRouter, etc.). Default `https://api.openai.com`. |
| `OLLAMA_BASE_URL` | `OllamaProvider` | Endpoint. Default `http://localhost:11434`. |
| `OLLAMA_API_KEY` | `OllamaProvider` | Bearer auth for Ollama Cloud. Optional for local Ollama. |
| `GEMINI_API_KEY` | `GeminiProvider` | API key. Required. |
| `GEMINI_BASE_URL` | `GeminiProvider` | Endpoint. Default `https://generativelanguage.googleapis.com`. |
| `VLLM_API_KEY` | `VllmProvider` | Bearer token. Optional. Defaults to `"EMPTY"` (vLLM's common unauthenticated mode; a server booted `--api-key` answers 401 itself). |
| `VLLM_BASE_URL` | `VllmProvider` | Endpoint (e.g. `http://host:8001`). Required -- NO default: vLLM has no canonical endpoint. |

A full inventory, including which CLI flags override which
provider constructor arguments, lives in [`environment.md`](../environment.md)
at the project root. (Note: the CLI does NOT set env vars;
it passes values via `provider_configs`.)

Cleartext credential guard: a provider constructor holding a real
API key refuses to build against a non-loopback `http://` endpoint
(`LLMKitConfigurationError`) unless `allow_insecure_http=True` names
the risk. Only `http` (loopback-only) and `https` can carry a
credentialed call: any other scheme (file://, ftp://, or a schemeless
host) is refused likewise, not admitted around the guard.

## Precedence

For a given value, the resolution order is:

1. Explicit value (constructor argument or CLI flag).
2. Environment variable.
3. Built-in default.

`LLMClient` reads the env at construction time, not at every call.
If the caller changes the env after constructing the client,
the client keeps the values it captured. (This is intentional:
constructor captures are stable; the caller is responsible for
constructing a fresh client if it needs new env values.)

### `ClientConfig.from_env()` (recommended path)

The recommended way to construct a `ClientConfig` with env-driven
defaults is the `ClientConfig.from_env()` classmethod:

```python
from llmkit import ClientConfig, LLMClient

# Recommended: explicit env-driven defaults via from_env().
client = LLMClient(ClientConfig.from_env())
```

`from_env()` reads the five `LLMKIT_*` model/env vars
(`LLMKIT_PROVIDER`, `LLMKIT_MODEL`, `LLMKIT_EMBED_MODEL`,
`LLMKIT_TRANSCRIBE_MODEL`, `LLMKIT_SPEAK_MODEL` -- the env table
above) and returns a `ClientConfig` with the env values applied as
defaults. Missing env vars are silently `None` (same as not
passing the kwarg).
The `ClientConfig` dataclass `__init__` itself never reads
env vars; it is pure-explicit. `from_env()` is the only place
where env-driven defaults are constructed explicitly.

`LLMClient(cfg)` (where `cfg = ClientConfig.from_env()`) is the
recommended pattern for scripts and tests that want env-driven
defaults. The legacy no-args path `LLMClient()` (no args, with
env vars set) still works via a post-validation fallback in
`ClientMixin.__init__` -- see the [100 -- ClientConfig](100_client_config.md) spec for the
full contract. The recommended path is more explicit and
easier to test; the fallback exists for backward compatibility.

## The `format_schema` contract

`format_schema` is the structured-output request: a JSON Schema
dict that the model is asked to conform its response to. The
serialized schema body carries a 1 MB hard cap (`_MAX_SCHEMA_BYTES`
in `types_schema.py`, enforced at the `canonicalize_format_schema` seam):
over the cap raises `LLMKitRequestTooLargeError` before any HTTP
traffic. Behavior depends on the provider:

- **Ollama (spec 105):** `format_schema` maps onto Ollama's
  `format` field's two real wire semantics:
  - ``ResponseSchema(strict=True)`` -> the unwrapped schema dict
    (grammar-enforced structured output; the schema IS the strict
    mechanism -- there is no separate strict flag in the API).
  - ``ResponseSchema(strict=False)`` or a plain dict (a dict is always
    non-strict) -> the loose `"json"` free-form mode.
    The schema body is NOT sent to Ollama in the non-strict case.
  - **Cloud gate:** a Cloud model (the live convention is the
    ``:cloud`` tag, ``model:cloud``; the older ``-cloud`` id suffix
    is a legacy fallback) + `format_schema` + NO per-call
    `structured_output=True` override raises
    ``LLMKitNotSupportedError`` up front, before any HTTP traffic. The gate
    honors the override (spec 105's per-call axis) and is hoisted
    before payload building on all four streaming/non-streaming
    variants. Ollama Cloud
    does not support structured outputs on most routes and its
    failure mode is SILENT
    IGNORE (200 OK with non-JSON text, verified via ollama/ollama#16563,
    #15260, #10937) -- which would violate the fail-loud contract. The
    gate starts working automatically once Ollama ships the backend.
- **Anthropic (spec 105):** structured outputs are
  supported on the models the resolved `ModelInfo` row marks
  with ``structured_output`` (data-driven via the ladder;
  older models unsupported). Wire field:
  ``output_config.format = {"type": "json_schema", "schema": {...}}``
  (no beta header; the old ``output_format`` field +
  ``structured-outputs-2025-11-13`` header is the deprecated transition
  form, not used). Two strategies:
  - ``ResponseSchema(strict=True)`` -> the native ``output_config.format``
    field on a structured-output-capable model (the model gate reads
    ``capabilities["structured_output"]`` from the CLIENT-RESOLVED
    row; a model marked unsupported, e.g. ``claude-opus-4-1``, raises
    ``LLMKitConfigurationError``). The schema is first validated
    client-side against the documented JSON Schema support list (fail
    loud, spec 105: unsupported features such as numeric constraints,
    string length constraints, ``additionalProperties`` other than false,
    ``minItems`` other than 0/1, ``oneOf``, or ``allOf``+``$ref`` raise
    ``LLMKitConfigurationError`` naming the offending key), then
    ``additionalProperties: false`` is auto-injected (the shared spec 093
    walker). No system-prompt nudge is added on the strict path; the
    response arrives as a text content block and the existing parser
    handles it unchanged.
  - ``ResponseSchema(strict=False)`` (or a plain dict) -> the best-effort
    system-prompt nudge (unchanged from before): a JSON-shape instruction
    folded into the system prompt. No structured-output guarantee; the
    caller should validate the output.
- **OpenAI:** `format_schema` sets `response_format` to
  one of three shapes, in order of strictness:
  1. ``ResponseSchema(strict=True)``:
     ``{"type": "json_schema", "json_schema": {...}}`` with
     ``strict: true`` and ``additionalProperties: false``
     injected client-side by llmkit (the shared spec 093
     walker -- OpenAI's strict-mode requirement).
  2. ``ResponseSchema(strict=False)`` (or a plain dict -- a dict
     IS the raw schema body, always non-strict; no magic-key
     extraction, top-level ``strict``/``name`` keys are never
     stripped): translates to
     ``{"type": "json_object"}`` -- the simple JSON mode
     response_format. The schema body is NOT sent to OpenAI
     in non-strict mode.
  3. ``format_schema={"type": "json_object"}``: the dict is a
     raw non-strict schema body (as in mode 2); for OpenAI the
     outcome is ``{"type": "json_object"}`` and the schema body
     is not sent.
  ``format_schema`` that is a malformed dict raises
  ``LLMKitRequestError`` synchronously (a non-serializable
  body, or an unsupported schema feature/option key, named in
  the message).

A `format_schema` that is the wrong type (not a dict, not
ResponseSchema, not None), or that exceeds 1 MB when serialized,
raises `LLMKitRequestError` (wrong type) or `LLMKitRequestTooLargeError`
(size cap) before any HTTP traffic, on
every provider.
The 1 MB cap (`_MAX_SCHEMA_BYTES` in types_schema.py) is on the
SERIALIZED schema body: `canonicalize_format_schema` serializes
the schema once and checks the length for BOTH the
`ResponseSchema` and the plain-dict form, in the same place. A
schema that is not JSON-serializable raises `LLMKitRequestError`
with the underlying `TypeError` named in the message (the raw
stdlib `TypeError` never leaks) — likewise before any HTTP
traffic, for both forms.

Client-side call `options` carry no `timeout` key: a `timeout`
key in `options` raises `LLMKitRequestError`
(`validate_option_types`, the shared choke point every adapter's
payload builder calls) pointing at the provider's `timeout` /
`stream_timeout` constructor arguments, which are the only way to
set timeouts. A per-call timeout would be silently ignored by the
transport, so it is refused up front.

## Routing keys

The keys in `provider_configs` are the same strings used in
`model` prefixes. See [030 -- Routing Rules](030_routing.md).
