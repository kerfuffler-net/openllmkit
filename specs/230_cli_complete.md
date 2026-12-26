# 230 -- `llmkit complete`

One-shot completion, prints the result, exits. Exit 0 on success,
exit 1 on provider error, exit 3 on an internal error (an
unexpected fault inside the tool), exit 2 on usage error (bad
flags, missing file), configuration errors
(`LLMKitConfigurationError` -- bad model string, no provider) and
call-input errors (`LLMKitRequestError` -- a bad message/option
shape for this call), exit
130 (`EXIT_INTERRUPTED`, the
standard SIGINT code 128+2) on Ctrl-C anywhere in the
call/stream path -- the user
interrupted, not an error. In --stream mode this includes
mid-stream: the partial text printed so far stays.

```
llmkit complete PROMPT [IMAGE ...]
                    [--model MODEL]
                    [--system PROMPT] [--system-file PATH]
                    [--temperature T] [--max-tokens N]
                    [--seed N] [--retries N]
                    [--stream] [--stream-timeout S] [--format-schema PATH]
                    [--ollama-base-url URL] [--anthropic-base-url URL]
                    [--openai-base-url URL] [--openai-organization ORG]
                    [--gemini-base-url URL] [--vllm-base-url URL]
                    [--show-usage] [--show-timing] [--json]

Positional args:
  PROMPT                The user message. Required.
  IMAGE ...             Optional image paths (zero or more).
                        Each must exist and be a readable image.
                        Hard cap: 4 images (the realistic debugging
                        max; for more, write a script).

Flags: (see chat for shared flags)
  --stream                 Stream the response token-by-token
                           instead of waiting for the full response.
                           Deltas are printed to stdout as they
                           arrive. Exit code 130 on interrupt.
  --format-schema PATH     Read a JSON Schema from PATH and pass
                           as format_schema. The schema is always
                           passed in strict mode; OpenAI supports
                           strict structured output, Anthropic
                           refuses it with LLMKitNotSupportedError
                           (there is no non-strict escape on this
                           flag -- pick a provider that supports
                           it or encode the shape in the prompt).
                           Files ride the shared text-read cap
                           (1 MB).
  --seed N                 Sampling seed for reproducibility.
                           Provider support varies (Ollama honors
                           it; OpenAI best-effort). Default: not sent.
  --retries N              Retry count for this call
                           (overrides the client default of 3).
                           Transient failures (5xx, rate limits)
                           retried with exponential backoff;
                           auth/config errors are not.
  --stream-timeout S       Per-event stream read gap
                           timeout in seconds for --stream mode.
                           Default 900 (safety net above legitimate
                           tool-use pauses); a stalled stream raises
                           LLMKitStreamTimeoutError with the partial text.
  --json                   Print the full response as JSON
                           instead of just the text. Useful for
                           scripting. Non-streaming: the full
                           ChatResponse (text, model, provider,
                           usage, raw, finish_reason). With
                           --stream: the stream payload (text,
                           model, provider, finish_reason, usage,
                           stream=true) -- no raw event field;
                           with --show-timing an elapsed_s field
                           rides (the round(3)-second elapsed time).

Examples:
  llmkit complete "What is 2+2?"
  llmkit complete "What is in this diagram?" samples/diagram.png
  llmkit complete "Extract components" \
      --model ollama/llava \
      --system-file prompts/v3_3.md \
      --format-schema schema.json
  llmkit complete "Translate to French: hello" --json
  llmkit complete "Write a haiku" --stream
```