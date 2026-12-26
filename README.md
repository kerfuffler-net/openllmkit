# OpenLLMKit

Thin, provider-agnostic Python abstraction over LLM HTTP APIs. Talk to
Ollama, Anthropic, OpenAI, Gemini, and vLLM (OpenAI-compatible
servers) through one canonical interface.
No provider SDKs in the dependency tree — llmkit hits the HTTP APIs
directly via [httpx](https://www.python-httpx.org/).

## Features

- **One interface, many providers** — Anthropic, OpenAI, Gemini, Ollama,
  vLLM (OpenAI-compatible), local ONNX synthesis/transcription/
  embeddings, and a built-in Mock for testing.
- **Sync and async** — `LLMClient` and `AsyncLLMClient` with matching APIs.
- **Streaming** — incremental text deltas via `complete_stream()` /
  `acomplete_stream()`.
- **Tool calling** — pass `tools=[...]` and get structured `ToolCall`
  results back.
- **Structured output** — constrain responses to a JSON schema via
  `format_schema=`.
- **Tool-call JSON repair** — a deterministic repair ladder parses
  streaming tool arguments, so truncated or malformed incremental
  JSON still resolves.
- **Retry with backoff** — configurable retry count, budget, and
  exponential backoff with jitter. Non-retryable errors (auth, quota)
  skip the retry loop.
- **Cost tracking** — automatic per-model cost accounting from bundled
  pricing data. Override with your own pricing table.
- **Model metadata** — bundled JSON files with context windows,
  capabilities, and pricing for all supported models.
- **Offline token estimation** — `estimate_tokens()` returns calibrated
  per-model counts with no network call: per-model scales fitted
  against live provider count endpoints and re-fitted as models ship
  (the calibration flywheel).
- **Media generation** — `generate_image` (plain and edit faces)
  and `generate_audio` (the music door, distinct from local voice
  synthesis via `speak()`) gate on each model row's capability face
  before any spend; results ride `ChatResponse.media`.
- **Reference CLI** — `llmkit chat`, `complete`, `embed`, `embed-images`,
  `estimate`, `transcribe`, `speak`, `bench`, `models`, `providers`,
  `version` commands. Interactive REPL with history.
- **Fail-closed configuration** — the library refuses to silently
  default to a provider. You must pass one explicitly or set env vars.
- **Mock provider** — deterministic, no-network provider for test
  suites. Records every call for assertion.

### OpenAI note — Chat Completions and Responses

llmkit speaks OpenAI on two wires. The `openai` provider drives Chat
Completions and the embeddings APIs. The `openai-responses` provider
drives the Responses API with the same `OPENAI_API_KEY`: completion,
streaming, tool calling, structured output, and state faces
(`previous_response_id`, `store`, `include`) all work there. The
GPT-6 generation routes tool calling through the Responses API, so
those models take `openai-responses/<model>` — the chat wire still
refuses those tool calls. Rows the wire has retired ride marked
deprecated in the bundled data; the resolver steers model selection
around them.

## Install

```bash
pip install openllmkit
```

OpenLLMKit is the distribution name; the import and the console
script are both still `llmkit` -- the scikit-learn pattern
(`pip install scikit-learn`, `import sklearn`).

Optional extras:

```bash
pip install "openllmkit[cli]"           # prompt_toolkit (REPL history) + argcomplete
pip install "openllmkit[streaming]"     # partialjson for streaming tool calls
pip install "openllmkit[onnx]"          # onnxruntime, pillow, tokenizers + numpy for the local image embeddings
pip install "openllmkit[whisper]"       # onnxruntime, soundfile, scipy + numpy for local transcription
pip install "openllmkit[speak]"         # piper-tts + numpy for local speech synthesis
pip install "openllmkit[exact-tokens]"  # tiktoken-backed exact counting (OpenAI-family models)
pip install "openllmkit[test]"          # pytest, pytest-asyncio, pytest-mock, respx, tiktoken, onnx, onnxruntime, partialjson, tokenizers, pillow, argcomplete
```

## Quick start

```python
from llmkit import LLMClient, Message, Role

# Requires LLMKIT_PROVIDER and LLMKIT_MODEL env vars, or pass config:
# client = LLMClient(ClientConfig(
#     default_provider="ollama",
#     default_model="ollama/gemma4",
# ))

client = LLMClient()

# Chat completion
resp = client.complete(
    [Message(Role.SYSTEM, "You are a careful analyst."),
     Message(Role.USER, "What is the capital of France?")],
    model="anthropic/claude-opus-4-5-20251101",
    options={"max_tokens": 256, "temperature": 0.0},
)
print(resp.text)
print(resp.usage)  # {"input_tokens": ..., "output_tokens": ...}

# Streaming
for chunk in client.complete_stream(
    [Message(Role.USER, "Tell me a story.")],
    model="ollama/gemma4",
):
    print(chunk.text, end="", flush=True)

# Embeddings
vectors = client.embed(
    ["first chunk", "second chunk"],
    model="ollama/nomic-embed-text",
)

# Tool calling
from llmkit import Tool, ToolChoice

resp = client.complete(
    [Message(Role.USER, "What's the weather in Tokyo?")],
    model="anthropic/claude-sonnet-4-6",
    tools=[Tool(
        name="get_weather",
        description="Get current weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )],
)
# resp.tool_calls contains the structured tool call
```

## Async

```python
import asyncio
from llmkit import AsyncLLMClient, Message, Role

async def main():
    client = AsyncLLMClient()
    resp = await client.acomplete(
        [Message(Role.USER, "Hello!")],
        model="anthropic/claude-haiku-4-5-20251001",
    )
    print(resp.text)

    async for chunk in client.acomplete_stream(
        [Message(Role.USER, "Stream me a poem.")],
        model="openai/gpt-5.6-sol",
    ):
        print(chunk.text, end="", flush=True)

asyncio.run(main())
```

## Media generation

Image and audio generation ride the completion wire on
generation-capable model rows (the bundled Gemini image models and
Lyria audio models today). Each door gates on the model row's
capability face before any wire call or spend:

```python
resp = client.generate_image(
    "A watercolor of the harbor",
    model="gemini/gemini-3-pro-image",   # row declares image_output
)
block = resp.media[0]  # MediaBlock: .media_type (e.g. "image/png"), .data (bytes)

# The edit face: `input` takes image bytes or a file path; the row
# must also declare image_edit
resp = client.generate_image("Make the sky stormy", input="harbor.png",
                             model="gemini/gemini-3-pro-image")

# The music door: the row must declare audio_output -- distinct from
# the local ONNX voice door speak()
resp = client.generate_audio("An upbeat synthwave loop, 30 seconds",
                             model="gemini/lyria-3.5")
```

`.media` is `list[MediaBlock]` -- provider-named MIME plus raw bytes
(`.media_type` / `.data`), honest empty list when the turn carried no
media; text and media mix in one reply. Async twins:
`agenerate_image` / `agenerate_audio`.

## Model routing

Every model string is `provider/model-name`. The router splits on the
first `/`, looks up the left side in the provider registry, and passes
the right side to the provider verbatim. No silent fallback — a model
string without a prefix raises `ValueError`.

| Input | Resolves to |
|-------|-------------|
| `ollama/gemma4` | Ollama, model `gemma4` |
| `anthropic/claude-opus-4-5-20251101` | Anthropic, that model |
| `openai/gpt-5.6-sol` | OpenAI, model `gpt-5.6-sol` |
| `gemini/gemini-3.8-flash` | Gemini, that model |
| `claude-opus-4-5-20251101` | `ValueError` (no prefix) |

## Configuration

**Environment variables:**

```bash
LLMKIT_PROVIDER=ollama          # default provider
LLMKIT_MODEL=ollama/gemma4      # default model
LLMKIT_EMBED_MODEL=ollama/nomic-embed-text  # default embed model
LLMKIT_TRANSCRIBE_MODEL=onnx/whisper-tiny   # default transcribe model
LLMKIT_SPEAK_MODEL=onnx/ryan                 # default synthesis model

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_API_KEY=...              # optional: Bearer auth for Ollama Cloud
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
GEMINI_BASE_URL=https://generativelanguage.googleapis.com  # endpoint override
VLLM_BASE_URL=http://vllm-host:8001           # required for the vllm provider
VLLM_API_KEY=...                              # defaults to "EMPTY" (vLLM convention)
```

**Programmatic:**

```python
from llmkit import LLMClient, ClientConfig

client = LLMClient(ClientConfig(
    default_provider="anthropic",
    default_model="anthropic/claude-sonnet-4-6",
    default_retries=5,
    retry_budget=60.0,
    cost_tracking=True,
))
```

**Consumer model data (optional):** a deployment can supply its own
model-table drop files via `ClientConfig(model_data_files=[...])`. Each
file is a JSON object with a top-level `schema_version`, a `models`
table, and optionally a top-level `reasoning` block defining reasoning
profiles. Rows resolve exactly against consumer files, may name their
own `reasoning_profile`, and may reference shipped profiles by id
(validated lazily against the bundled set); a consumer profile shadows
its shipped name. Bundled answers ride unchanged when no consumer files
are in play.

Supplied paths are confined by default (`confine_model_data=True`):
an absolute path needs `model_data_dir` set -- every path must resolve
inside it -- or the config refuses typed at construction; pass
`confine_model_data=False` to opt out.

**Per-call overrides:** `retries`, `retry_budget`, `retry_backoff` kwargs
on `complete()`, `complete_stream()`, and `embed()` override the client
defaults for that call only.

## Errors

```python
from llmkit import (
    LLMKitError,        # base — catch this for "anything went wrong"
    LLMKitAuthError,          # 401/403 — bad credentials, don't retry
    LLMKitRateLimitError,     # 429 — back off and retry
    LLMKitQuotaError,         # 429 insufficient_quota — needs operator action
    LLMKitNotSupportedError,  # provider doesn't implement this capability
    LLMKitProviderError,      # generic upstream failure
    LLMKitStreamError,        # mid-stream failure with partial_text
    LLMKitConfigurationError,  # misconfigured client
)

try:
    resp = client.complete(messages, model="anthropic/...")
except LLMKitAuthError:
    # re-prompt for credentials
    ...
except LLMKitRateLimitError:
    # back off
    ...
except LLMKitNotSupportedError as e:
    # e.g. tried embeddings on Anthropic
    log.warning("%s can't %s: %s", e.provider, e.capability, e.hint)
except LLMKitQuotaError:
    # account out of tokens — don't retry
    ...
except LLMKitStreamError as e:
    # mid-stream failure — e.partial_text has what was produced
    log.error("stream failed: %s (partial: %s)", e, e.partial_text)
except LLMKitError as e:
    # catch-all
    ...
```

**Stream error passthrough:** `LLMKitAuthError`, `LLMKitRateLimitError`,
`LLMKitNotSupportedError`, and `LLMKitQuotaError` pass through the stream wrapper
unwrapped so callers can catch them by type. All other errors are wrapped
in `LLMKitStreamError` with `partial_text` populated. The stream
text-overflow face therefore surfaces as `LLMKitStreamError`; its distinct
subclass `LLMKitStreamTextOverflowError` is importable from `llmkit.errors`
for the narrower catch.

## CLI

```bash
# Install with CLI extras
pip install "openllmkit[cli]"

# One-shot completion
llmkit complete --model anthropic/claude-sonnet-4-6 "What is 2+2?"

# Interactive REPL
llmkit chat --model ollama/gemma4

# Embed text
llmkit embed "Hello world" --model ollama/nomic-embed-text

# Embed images via the local ONNX provider
llmkit embed-images photo.png poster.jpg

# List models for a provider
llmkit models anthropic

# Show configured providers
llmkit providers

# Version
llmkit version
```

## Testing

```python
from llmkit import ChatResponse, LLMClient, Message, Role
from llmkit.providers.mock import MockLLMProvider

mock = MockLLMProvider(responses={
    "complete": ChatResponse(text="ok", raw={}, model="test",
                             provider="mock", usage={}, finish_reason="stop",
                             tool_calls=[]),
})
client = LLMClient()
client.swap_provider("ollama", mock)

resp = client.complete([Message(Role.USER, "hi")], model="ollama/test")
assert resp.text == "ok"
assert len(mock.calls) == 1
assert mock.calls[0].method == "complete"
```

Run the test suite:

```bash
pip install -e ".[test]"
pytest
```

## Architecture

```
src/llmkit/                  # top-level modules; load-bearing faces:
├── __init__.py              # public API surface ("__all__")
├── client/                  # LLMClient / AsyncLLMClient (facade + base.py)
├── client_config.py         # ClientConfig dataclass, env-var resolution
├── client_engine.py          # per-op engines: validate, resolve, retry/
│                            #   backoff, the provider call, usage recording
├── transport.py             # runner lifecycle, sync/async plumbing
├── orchestration.py         # non-streaming operation orchestration
│                            #   (payload build + POST pipeline)
├── provider.py              # LLMProvider ABC (Tool/ToolChoice/StreamChunk live in types.py)
├── errors.py                # exception hierarchy
├── messages.py              # Message, Role, content blocks
├── types.py                 # canonical dataclasses (ChatResponse,
│                            #   SynthesisResult, TranscriptionResult, ...)
├── request.py               # CompletionRequest assembly + validation
├── reasoning.py             # reasoning-level resolution
├── model_catalog.py         # list_models / list_models_full engine
├── model_info.py            # ModelInfo, ModelInfoLookup (bundled JSON loader)
├── model_resolve.py         # resolve() ladder, ConsumerModelData
├── pricing.py               # pricing data gate + DEFAULT_PRICING
├── stream_template.py       # shared streaming machinery
├── stream_lifecycle.py      # StreamLifecycle state machine
├── stream_pump.py           # SSE pump
├── json_parse.py            # model-output JSON parse + repair ladder
├── json_repair.py           # deterministic JSON repair
├── density.py               # token-estimate calibration
├── learning.py              # learner state
├── security.py              # size caps, secret hygiene
├── constants.py             # env-var names, capability constants
├── diagnostics.py           # logger configuration
├── cli.py                   # CLI entry point (main + dispatch)
├── cli_parser.py            # argparse builder
├── cli_options.py           # per-subcommand option dataclasses
├── cli_bench.py             # bench subcommand
├── cli_client.py            # shared CLI client builder
├── cli_state.py             # REPL state
├── cli_commands/            # subcommand handlers
├── providers/
│   ├── __init__.py          # registry, build_provider()
│   ├── anthropic/           # provider package (provider/convert/sse)
│   ├── openai/              # provider package (provider/convert/sse)
│   ├── ollama/              # provider package (provider/convert/payload)
│   ├── gemini/              # provider package
│   ├── vllm/                # vLLM server (OpenAI-compatible)
│   ├── onnx/                # local specialists: synthesis_api (speak),
│   │                        #   transcription_api (whisper), embedding_api,
│   │                        #   + mel/kv-cache/tokenizer internals, provider
│   ├── mock/                # MockLLMProvider package (provider/
│   │                        #   transport/data)
│   └── stub.py              # not-installed placeholder
└── data/                    # 9 bundled files: six provider model tables
                             #   + onnx_models.json + token_families.json
                             #   + mel_filters.npz
```

## Requirements

- Python 3.14+
- httpx >= 0.27

## License

Apache License 2.0 — see LICENSE, with NOTICE carrying the third-party acknowledgements.

## Documentation

More lives in `docs/` in the repository: tutorial, CLI reference, and API
reference. Every public method carries docstrings — your editor's help
shows the full contract.
