# 250 -- `llmkit models`

List models available on a provider. With no PROVIDER, lists from
the default provider ($LLMKIT_PROVIDER env or 'mock'). Each line
whose model is not chat-suitable carries a tag naming the closest
capability (`[embed-only]`, `[audio]`, `[image-only]`,
`[no-chat]` -- from `chat_unsuitable_tag`, the canonical
capability spellings).

```
llmkit models [PROVIDER] [--ollama-base-url URL] ...
              [--anthropic-base-url URL] [--openai-base-url URL]
              [--openai-organization ORG] [--gemini-base-url URL]
              [--vllm-base-url URL]
              [--stream-timeout S]

Positional:
  PROVIDER             Optional. One of: ollama, anthropic, openai,
                       gemini, vllm, mock.

Examples:
  llmkit models
  llmkit models anthropic
  llmkit models ollama
```


## Flag note

No `--model` on this command: it DISCOVERS model ids, so a
provider/model string is meaningless here. The env-var-backed
provider config (base URLs) stays: the provider may be configured
via environment variables, and the flags are explicit overrides.
