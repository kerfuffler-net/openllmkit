# Environment Variables

All environment variables recognized by the `llmkit` library and
its CLI, in one place. The library reads these at `LLMClient` /
provider construction time. The CLI flags do NOT set env vars --
flag values reach providers via `provider_configs` (see the
mapping section below); a flag and an env var are two separate
paths toward the same configuration.

The library-side precedence is **explicit constructor argument >
environment variable > built-in default**. See
[`specs/070_configuration.md`](specs/070_configuration.md) for
the resolution rules.

The vars are split into two groups:

- **`LLMKIT_*` family:** the library's own configuration.
- **Provider-native vars:** standard env vars the provider
  classes read (Anthropic, OpenAI, Gemini, Ollama, vLLM).

## `LLMKIT_*` (library configuration)

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `LLMKIT_PROVIDER` | Default provider key (the `models` CLI command; library calls that omit a model). Does NOT rescue prefixless model strings: a model without a `provider/` prefix raises `LLMKitRequestError` (fail-closed). | (none -- explicit model required) |
| `LLMKIT_MODEL` | Default chat model. Full `provider/model` string. | `mock/helmsman` (CLI default; fail-closed) |
| `LLMKIT_EMBED_MODEL` | Default embedding model. Full `provider/model` string. | `mock/compass` (CLI default; fail-closed) |
| `LLMKIT_SPEAK_MODEL` | Default synthesis model. Full `onnx/<model-id>` naming a `task: "synthesis"` row in `onnx_models.json`. | (none -- the `--tts-model` flag or an explicit argument; fail-closed when neither is set) |
| `LLMKIT_TRANSCRIBE_MODEL` | Default transcription model. Full `onnx/<model-id>` string. | (none -- the `--transcribe-model` flag or an explicit argument is required; there is no implicit transcription model) |
| `LLMKIT_ONNX_MODEL_DIR` | Weights directory for the onnx provider (weights stay external). A DIRECTORY of model files, never a single file path; the `model_dir` kwarg wins when both are set. | (none -- the kwarg or this var; fail-loud when neither) |
| `LLMKIT_EAGER_PROVIDERS` | Set to `1` to populate the provider registry at import time instead of on first use (surfaces a broken install early). Lazy population is the default; the provider set is complete either way. | (none -- lazy registry) |

The defaults are independent. Setting only `LLMKIT_MODEL` and not
`LLMKIT_PROVIDER` is fine: the model string already carries a
prefix, so the prefix wins and the env-only provider is ignored.
Setting only `LLMKIT_PROVIDER` and not `LLMKIT_MODEL` leaves
the client with no default model: construction succeeds (the env
fallback fills `default_provider`), but any call that omits the
model fails closed with `LLMKitConfigurationError` (no default
model configured).

## Provider-native vars

These are conventions followed by the corresponding provider
classes. The library does not require them -- you can pass the
values explicitly via the provider's constructor -- but the
defaults make the typical setup zero-config.

### Anthropic

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `ANTHROPIC_API_KEY` | API key (required for any Anthropic call). | (none -- call fails with `LLMKitAuthError`) |
| `ANTHROPIC_BASE_URL` | Endpoint override for proxies, dev environments, or Anthropic-compatible APIs. | `https://api.anthropic.com` |

### OpenAI

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `OPENAI_API_KEY` | API key (required for any OpenAI call). | (none -- call fails with `LLMKitAuthError`) |
| `OPENAI_BASE_URL` | Endpoint override for proxies, dev environments, OpenRouter, etc. | `https://api.openai.com` |

The `OpenAI-Organization` header is read by the OpenAI provider
when set, but is not currently exposed as a dedicated env var.
Pass it via `LLMClient(provider_configs={"openai": {"organization": "..."}})`.

The `openai-responses` wire shares the config face: the same
`OPENAI_API_KEY` / `OPENAI_BASE_URL` resolve (no separate vars).

### Ollama

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `OLLAMA_BASE_URL` | Ollama daemon endpoint. | `http://localhost:11434` |
| `OLLAMA_API_KEY` | Bearer auth token for Ollama Cloud (optional; local Ollama works without auth). | (none -- no auth header sent) |
| `OLLAMA_SHOW_CONCURRENCY` | Worker width for concurrent `/api/show` fetches during listing (model-resolution speed knob); the `show_concurrency` kwarg wins when set. | (none -- default 3) |

### Gemini

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `GEMINI_API_KEY` | API key (required for any Gemini call). | (none -- call fails with `LLMKitAuthError`) |
| `GEMINI_BASE_URL` | Endpoint override. | `https://generativelanguage.googleapis.com` |

### vLLM

| Var | Purpose | Default if unset |
|-----|---------|------------------|
| `VLLM_API_KEY` | API key for a vLLM server. Optional by design: unset sends the `EMPTY` placeholder keyless local servers accept. | (none -- `EMPTY` placeholder sent) |
| `VLLM_BASE_URL` | vLLM server endpoint for the OpenAI-compatible wire provider. | (none -- no default; fails loud when neither the `--vllm-base-url` flag, the `base_url` kwarg, nor this var is set) |

## CLI flag to provider config mapping

The CLI does NOT set environment variables. Flag values are
passed directly to the provider through the
`LLMClient(provider_configs={...})` constructor argument in
`_build_client`:

| CLI flag | Passed as |
|----------|-----------|
| `--ollama-base-url URL` (chat, complete, embed, models) | `provider_configs["ollama"]["base_url"]` |
| `--openai-base-url URL` (chat, complete, embed, models) | `provider_configs["openai"]["base_url"]` |
| `--gemini-base-url URL` (chat, complete, embed, models) | `provider_configs["gemini"]["base_url"]` |
| `--vllm-base-url URL` (chat, complete, embed, models) | `provider_configs["vllm"]["base_url"]` |

(Every mapping entry also carries its explicit `"type":
"<provider>"` field -- the library requires it; a key alone
does not determine the provider.)

## Precedence example

```bash
# 1. Set the env var to a fast local model
export LLMKIT_MODEL=ollama/llama3.2

# 2. Run a one-shot completion -- uses $LLMKIT_MODEL
llmkit complete "What is 2+2?"
# Resolves: model = "ollama/llama3.2", provider = "ollama"

# 3. Override at the call site via flag
llmkit complete --model anthropic/claude-haiku-4-5-20251001 "..."
# Resolves: model = "anthropic/claude-haiku-4-5-20251001" (flag wins)
#           provider = "anthropic" (derived from the model prefix)
```

The flag wins over the env var. The env var wins over the
default. There is no "config file" tier in the precedence -- the
library is intentionally env-and-code only.
