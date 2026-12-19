# 010 -- Purpose, Goals, Non-Goals

## Purpose

A thin, provider-agnostic Python abstraction over LLM HTTP APIs. The
library exists so that any code can talk to any supported provider
through one canonical interface, with model selection by
`provider/model` string and no per-provider logic in call sites.

## Goals

1. **One canonical request shape.** Every call site builds `Message`
   objects; provider modules translate to the native API.
2. **Provider/model routing at the call site.** `ollama/llava`,
   `anthropic/claude-opus-4-20250514`, `openai/gpt-4o` -- prefix picks
   the provider, suffix is opaque to the router.
3. **Zero provider-SDK dependencies.** `llmkit` hits HTTP directly.
   The `anthropic`, `openai`, and `ollama` PyPI packages are not
   imported by `llmkit`. Consumers do not get them transitively.
4. **Capability-aware surface.** Methods that some providers cannot
   support (e.g. `embed` on Anthropic) raise a typed
   `LLMKitNotSupportedError` with a pointer to an alternative -- not a
   generic `NotImplementedError`.
5. **Lift, do not rewrite.** `LLMProvider` ABC, `OllamaProvider`, and
   `MockLLMProvider` follow the canonical shape. Consumers migrate
   in-place; no rewrite.

## Non-Goals

- **No agent loops, tool routing, or RAG.** Callers do that.
- **No async surface in the initial release.** Deferred until a
  consumer actually needs it.
  *(Now provided: `AsyncLLMClient`, see spec 092.)*
- **No retry/backoff.** Caller's responsibility; `llmkit` exposes
  typed errors so the caller can decide. *(Now provided: opt-in
  retry, spec 091; the default is 3 retries
  (`ClientConfig.default_retries`).)*
- **Structured-output enforcement** beyond the `format_schema`
  passthrough: strict-mode schema validation,
  `additionalProperties: false` injection, and per-provider model
  gates (OpenAI `json_schema` mode, Anthropic native
  `output_config.format`, Ollama strict remap + cloud gate) -- see
  [105 -- Structured Outputs](105_structured_outputs.md).
- **No automatic provider fallback.** If `anthropic/...` fails, the
  caller decides whether to retry, switch, or surface the error.
