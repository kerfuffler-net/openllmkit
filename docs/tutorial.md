# Library tutorial

Everything here is runnable against the mock provider (no API keys
needed) unless a provider is named explicitly. The CLI tutorial is
[here](cli.md).

## Install

```
pip install openllmkit            # core (httpx)
pip install "openllmkit[cli]"     # + prompt_toolkit REPL, argcomplete
pip install "openllmkit[streaming]"  # + partialjson (streaming WITH tools)
```

The remaining extras (`onnx`, `whisper`, `speak`, `exact-tokens`,
`test`) are documented in the project README's Install section.

## Quick start

```python
from llmkit import LLMClient, Message, Role

client = LLMClient(
    default_provider="anthropic",
    default_model="anthropic/claude-sonnet-4-5-20250929",
)
resp = client.complete([Message(Role.USER, "Hello!")])
print(resp.text)
```

Construction is fail-closed: no default provider/model means a
`LLMKitConfigurationError`, never a silent fallback. Configure by
constructor args or by `LLMKIT_PROVIDER` / `LLMKIT_MODEL` /
`LLMKIT_EMBED_MODEL` env vars (`ClientConfig.from_env()` reads them
explicitly).

## Model routing

Every call takes a `provider/model` string. The client routes to the
right provider and caches the instance:

```python
resp = client.complete(messages, model="ollama/llava")
emb  = client.embed(["hello"], model="openai/text-embedding-3-small")
```

Named instances let you run two providers of the same
type — e.g. two Ollama servers:

```python
from llmkit import ClientConfig, LLMClient

client = LLMClient(ClientConfig(
    default_provider="ollama-primary",
    default_model="ollama-primary/llava",
    provider_configs={
        "ollama-primary":   {"type": "ollama", "base_url": "http://a:11434"},
        "ollama-secondary": {"type": "ollama", "base_url": "http://b:11434"},
    },
))
```

## Streaming

```python
for chunk in client.complete_stream(
    [Message(Role.USER, "Tell me a story")],
    model="anthropic/claude-sonnet-4-5-20250929",
):
    print(chunk.text, end="", flush=True)
```

Streaming contracts worth knowing:

- **Usage** is recorded on `client.usage` only after a clean stream
  exit; a mid-stream failure never bills partial usage.
- **Errors**: most mid-stream failures raise `LLMKitStreamError` with
  `.partial_text` — the text produced before the failure, so you can
  recover the partial output. `LLMKitAuthError`, `LLMKitRateLimitError`,
  `LLMKitNotSupportedError`, and `LLMKitQuotaError` pass through unwrapped so you
  can catch them specifically. `LLMKitStreamTextOverflowError` fires the
  caller's `max_stream_text` cap (also a `LLMKitStreamError` carrying
  `.partial_text`).
- **Stalled streams**: the maximum gap between two
  events defaults to 900s — a safety net sized above legitimate
  long tool-use pauses — and fires `LLMKitStreamTimeoutError` (a
  `LLMKitStreamError` subclass, `.partial_text` attached). Tune per
  provider: `AnthropicProvider(stream_timeout=60.0)` for
  interactive use.
- **Retries** apply to the first chunk only (the HTTP request);
  mid-stream errors are not retried.

## Async

The async client mirrors the sync surface (`acomplete`,
`acomplete_stream`, `aembed`):

```python
import asyncio
from llmkit import AsyncLLMClient, Message, Role

async def main():
    async with AsyncLLMClient(
        default_provider="openai",
        default_model="openai/gpt-5.6-sol",
    ) as client:
        resp = await client.acomplete([Message(Role.USER, "Hello")])
        print(resp.text)

asyncio.run(main())
```

## Tool calling

```python
import json
from llmkit import (LLMClient, Message, Role, Tool,
                    ToolResultBlock, ToolUseBlock)

client = LLMClient(default_provider="anthropic",
                   default_model="anthropic/claude-sonnet-4-5-20250929")
tools = [Tool(name="get_weather", description="Current weather",
              parameters={"type": "object",
                         "properties": {"city": {"type": "string"}},
                         "required": ["city"]})]

messages = [Message(Role.USER, "What's the weather in Paris?")]
resp = client.complete(messages, tools=tools)

while resp.tool_calls:
    # 1. Rebuild the assistant turn from the response's tool calls
    #    (the ToolUseBlock.id is what links result to call).
    use_blocks = [ToolUseBlock(id=c.id, name=c.name, input=c.arguments)
                  for c in resp.tool_calls]
    messages.append(Message(Role.ASSISTANT, use_blocks))
    # 2. Execute each call locally, append ToolResultBlocks.
    results = [ToolResultBlock(
        tool_call_id=c.id,
        content=json.dumps(query_weather(c.arguments["city"])),
    ) for c in resp.tool_calls]
    messages.append(Message(Role.TOOL, results))
    # 3. Feed back; the model either calls more tools or answers.
    resp = client.complete(messages, tools=tools)

print(resp.text)
```

Role.TOOL messages carry `list[ToolResultBlock]` with real
`tool_call_id`s — validated at the API boundary with the failing
index named in the error.

## Structured output

Pass a JSON Schema as `format_schema`:

```python
resp = client.complete(
    [Message(Role.USER, "Extract: Alice paid $12.50 for coffee")],
    model="openai/gpt-5.6-sol",
    format_schema={"type": "object",
                  "properties": {"item": {"type": "string"},
                                 "amount": {"type": "number"}},
                  "required": ["item", "amount"]},
)
```

Provider behavior differs by design: OpenAI, Ollama, and Anthropic
enforce requested schemas on the wire — Anthropic uses its native
`output_config.format` once the schema passes the provider's model
gate; `strict=False` falls back to free-form JSON where supported.

## Error handling

One hierarchy to catch:

```python
from llmkit import (LLMKitAuthError, LLMKitError, LLMKitNotSupportedError,
                    LLMKitProviderError, LLMKitQuotaError, LLMKitRateLimitError,
                    LLMKitStreamError, LLMKitStreamTimeoutError)

try:
    resp = client.complete(messages)
except LLMKitAuthError:
    ...        # 401/403: re-prompt for the key, never retry
except LLMKitQuotaError:
    ...        # billing exhausted: retrying won't help
except LLMKitRateLimitError:
    ...        # transient 429: back off (the client already retried)
except LLMKitNotSupportedError as e:
    ...        # capability missing; e.hint names the alternative
except LLMKitProviderError as e:
    ...        # e.provider, e.status, e.message for logging
```

Transient failures (5xx, rate limits) are retried automatically with
exponential backoff + jitter under a total budget (defaults: 3
retries, 30s budget). Per-call override: `client.complete(...,
retries=6, retry_budget=60.0)`. Retry storms (attempts beyond your
configured default) log at INFO so one flaky provider is visible in
operator logs.

## Vision (multi-part messages)

```python
from llmkit import ImageBlock, Message, Role, TextBlock

msgs = [Message(Role.USER, [
    TextBlock("What's in this diagram?"),
    ImageBlock(data=png_bytes, media_type="image/png"),
])]
resp = client.complete(msgs, model="ollama/llava")
```

## Embeddings

```python
vectors = client.embed(["hello", "world"], model="ollama/nomic-embed-text")
```

One vector per input text, in order. Anthropic has no embeddings
API — it raises `LLMKitNotSupportedError` pointing at providers that do.

## Local audio (ONNX)
The `onnx` provider runs offline specialists on bundled model-
entry data (no network, no API keys): synthesis (`speak`),
transcription (`transcribe`), and text/image embeddings (`embed`,
`embed_images`):
```python
res = client.speak("Reading the news.", model="onnx/ryan")
print(res.duration, res.sample_rate)   # res.audio = WAV bytes

res = client.transcribe(open("note.wav", "rb").read(),
                        model="onnx/whisper-tiny")
print(res.text, res.duration)
```

The synthesis and transcription calls are not retried (deterministic
local calls do not fail transiently) and record no token usage;
`embed` accepts the shared retry options, `embed_images` does not.
See [reference](reference.md) for the full synthesis and
transcription knob set (`speed`, `volume`, `sentence_pause_s`,
`comma_pause_s`, `voice`; `language`).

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
block = resp.media[0]   # MediaBlock: .media_type (e.g. "image/png"), .data (bytes)

# The edit face: input takes image bytes or a file path; the row must
# also declare image_edit
resp = client.generate_image("Make the sky stormy", input="harbor.png",
                             model="gemini/gemini-3-pro-image")

# The music door: the row must declare audio_output -- a distinct
# task from voice synthesis (speak)
resp = client.generate_audio("An upbeat synthwave loop, 30 seconds",
                             model="gemini/lyria-3.5")
```

`.media` is `list[MediaBlock]` -- the provider-named MIME plus raw
bytes (the library never re-encodes), honest empty when the turn
carried no media; text and media mix in one reply. Both doors follow
the completion default chain for `model` and carry async twins
(`agenerate_image`, `agenerate_audio`).

## Cost tracking

The client accumulates usage (`client.usage`) and, when cost
tracking is on (the default), cost in USD from the bundled per-model
pricing tables (`data/*_models.json`, refreshed each release):

```python
print(client.usage)      # TokenUsage: per-model token counts + cost
client.reset_usage()
```

## Testing with the mock provider

`MockLLMProvider` gives deterministic canned responses, records every
call, and needs no network:

```python
from llmkit import (LLMClient, Message, Role, ChatResponse)
from llmkit.providers.mock import MockLLMProvider

mock = MockLLMProvider(responses={
    "complete": ChatResponse(text="canned answer",
                             model="helmsman", provider="mock"),
})
client = LLMClient(default_provider="mock", default_model="mock/helmsman")
client.swap_provider("mock", mock)

resp = client.complete([Message(Role.USER, "anything")])
assert resp.text == "canned answer"
assert mock.calls[0].method == "complete"
```

Scripted values may be a `ChatResponse`, a dict, an exception
instance (every call raises it — e.g.
`responses["complete"] = LLMKitRateLimitError(...)` for retry testing),
or canned stream chunks for `complete_stream`. Without scripting,
the mock generates a deterministic canned response from the
prompt text. `mock.fail_next(exc)` raises once, then resumes
normal operation. Every call is recorded on `mock.calls`
(`CallRecord` with method/model/messages/options/...).

## Message validation

Construction is pure normalization — `Message(...)` never raises.
Validation runs when the message list enters the library: every
client method taking `messages` rejects bad input with
`LLMKitRequestError` naming the failing index (unknown roles
get a "did you mean" hint; Role.TOOL shape rules enforced there
too; the library's own configuration errors stay
`LLMKitConfigurationError`). If you build messages from untrusted input, catch
`LLMKitError` around the call, not around construction.

## Consumer model data (optional)

Private models, stricter bundled-data rows, or your own reasoning
profiles can be supplied with a consumer drop file: JSON with a top-level
`schema_version` and a `models` table (optionally a top-level
`reasoning` block), pointed at `ClientConfig(model_data_files=[...])`
— a list of paths or `{provider: [paths]}`; with `model_data_dir`
set, every path must resolve inside it. Validation pins the
loader's current schema version and refuses others typed; validation
is lazy (a shipped profile is only re-checked when a lookup touches
it); the file gap-fills the bundled tables, a consumer profile may
shadow a shipped name, and a missing drop file changes no bundled
answer. Paths are confined by default (`confine_model_data=True`):
an absolute path without `model_data_dir` refuses at construction;
pass `confine_model_data=False` to opt out.
