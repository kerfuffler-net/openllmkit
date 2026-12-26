# llmkit documentation

Thin, provider-agnostic Python abstraction over LLM HTTP APIs. Talk
to Ollama, Anthropic, OpenAI (both the Chat-Completions wire and
the Responses API via the `openai-responses` provider), Gemini,
vLLM (OpenAI-compatible servers), the one local ONNX specialist
(synthesis, transcription, embeddings), and the mock test double
through one canonical
interface. Model selection by `provider/model` string. No provider
SDKs in the dependency tree — llmkit hits the HTTP APIs directly via
httpx.

- **[API reference](reference.md)** — the public surface,
  hand-written and organized by concept. The source docstrings
  remain the full truth; this page is the map.
- **[Library tutorial](tutorial.md)** — install through streaming,
  tools, structured output, error handling, media generation, the
  local audio calls, and consumer model-data drop files.
- **[CLI tutorial](cli.md)** — what the `llmkit` command is for,
  every subcommand, and the use cases it covers.
