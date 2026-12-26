# 220 -- `llmkit chat`

Interactive multi-turn REPL. Conversation history held in memory
only; `/clear-history` wipes the conversation (keeps the system
message), clears the queued image queue, `/quit` exits.

```
llmkit chat [--model MODEL] [--system PROMPT] [--system-file PATH]
            [--image PATH]... [--temperature T] [--max-tokens N]
            [--format-schema PATH] [--retries N] [--stream]
            [--stream-timeout S] [--ollama-base-url URL]
            [--anthropic-base-url URL] [--openai-base-url URL]
            [--openai-organization ORG] [--gemini-base-url URL]
            [--vllm-base-url URL]
            [--show-usage] [--show-timing]

Flags:
  --model MODEL            provider/model string.
                           Default: $LLMKIT_MODEL env; if unset the
                           command fails closed (EXIT_USAGE_ERROR,
                           a stderr note explains). There is no
                           mock default.
  --system PROMPT          System message set at session start.
  --system-file PATH       Read system message from a file
                           (if both are given, --system-file wins).
  --image PATH             Attach an image to the *next* user
                           message. Repeatable. Path must exist and
                           be a readable image. Cleared after each
                           user turn.
  --temperature T          Sampling temperature, 0.0-2.0.
                           Default: not sent (the model picks its
                           own default; required for Ollama 0.x
                           reproducibility, deprecated on
                           Anthropic 4.7+/5.x).
  --max-tokens N           Max output tokens. When not given,
                           every provider sends the resolved
                           default output cap (model row >
                           calculated from the context window >
                           provider fallthrough).
  --format-schema PATH     JSON Schema applied to every model
                           reply for the session. Ollama honors it;
                           Anthropic folds it into the system prompt
                           (non-strict) or raises (strict).
  --retries N              Per-call retry count for each REPL
                           turn (overrides the client default of 3).
                           Transient failures retried with backoff;
                           auth/config errors are not.
  --stream-timeout S       Per-event stream read gap
                           timeout in seconds for --stream mode.
                           Default 900 (safety net above legitimate
                           tool-use pauses); a stalled stream raises
                           LLMKitStreamTimeoutError.
  --stream                 Stream the response token-by-token
                           instead of waiting for the full response.
                           Deltas are printed to stderr as they
                           arrive.
  --ollama-base-url URL    Ollama base URL. Also reads
                           $OLLAMA_BASE_URL. Falls back to
                           http://localhost:11434.
  --anthropic-base-url URL Anthropic API base URL. Also reads
                           $ANTHROPIC_BASE_URL. Defaults to
                           https://api.anthropic.com.
  --openai-base-url URL    OpenAI API base URL. Also reads
                           $OPENAI_BASE_URL. Defaults to
                           https://api.openai.com (the provider
                           appends /v1/... paths).
  --openai-organization ORG OpenAI organization ID. No env-var
                           equivalent.
  --gemini-base-url URL    Gemini API base URL. Also reads
                           $GEMINI_BASE_URL. Default:
                           https://generativelanguage.googleapis.com.
  --vllm-base-url URL      vLLM server base URL (OpenAI-compatible
                           wire). Also reads $VLLM_BASE_URL. NO
                           default: vLLM has no canonical endpoint
                           (e.g. http://host:8001).
  --show-usage             Print input/output token counts after
                           each response (if the provider reports
                           them).
  --show-timing            Print wall-clock seconds for each
                           response.
```

## REPL slash-commands

Typed at the prompt; the canonical list is the one printed by
`/help` in the REPL itself -- the list below mirrors it.

- **Model/session config:** `/model`, `/system`, `/system-file`,
  `/temperature`, `/max-tokens`. Settings that change *how* the
  next call is made.
- **Data flow:** `/image`, `/images`, `/clear`, `/clear-history`,
  `/history`. Affects what gets sent on the next turn. `/clear`
  wipes the terminal screen; `/clear-history` wipes the
  conversation (keeps system). `/history` is read-only.
- **Read-only status:** `/caps`.
- **Display toggles:** `/usage`, `/timing`. Flip the per-turn
display flags (`show_usage` / `show_timing`) so *future* turns
print (or suppress) the summaries -- what they change is the
display policy, not what just happened.
- **Meta:** `/models`, `/providers`, `/stream`, `/ping`, `/cost`,
  `/cost-reset`, `/copy`, `/help`, `/quit`, `/show`. Help, exit, and
  the /show alias (it dispatches to /usage: same toggle, same flag).

Slash-commands are matched at the start of the line, with optional
arguments. Lines that don't start with `/` are treated as the next
user message. Lines that DO start with `/` but don't match a known
command are **rejected** with a clear error -- they are NOT sent
to the model. Slash commands that the REPL doesn't recognize are
not user input.