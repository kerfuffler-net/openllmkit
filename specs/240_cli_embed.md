# 240 -- `llmkit embed`

One-shot embedding, prints vectors.

```
llmkit embed TEXT [TEXT ...]
              [--model MODEL]
              [--ollama-base-url URL] [--anthropic-base-url URL]
              [--openai-base-url URL] [--openai-organization ORG]
              [--gemini-base-url URL] [--vllm-base-url URL] [--stream-timeout S]
              [--text] [--json]

Positional args:
  TEXT ...             One or more text strings. Each becomes one
                       row in the output. At least one required.

Flags:
  --model MODEL        provider/model string. Must be an embedding-
                       capable model (ollama/*, openai/*, gemini/*,
                       or mock/compass).
                       Default: $LLMKIT_EMBED_MODEL env; if unset
                       the command fails closed (EXIT_USAGE_ERROR).
                       There is no mock default.
  --text               Print a compact table -- one row per text,
                       with the first 8 vector components shown
                       for sanity-check; the vector length
                       (dim=) prints before the head components
                       on each row. Default (no flag) is JSON.
  --json               Explicit synonym for the default JSON
                       output. Listed for clarity; not required.

Examples:
  llmkit embed "first chunk" "second chunk"
  llmkit embed "alpha beta" --json | jq '.[0] | length'
```

---

# `llmkit embed-images`

Local ONNX image embeddings, one-shot, prints vectors. Same
command family and output conventions as `embed`.

```
llmkit embed-images IMAGE [IMAGE ...]
                       [--model MODEL]
                       [--ollama-base-url URL] [--anthropic-base-url URL]
                       [--openai-base-url URL] [--openai-organization ORG]
                       [--gemini-base-url URL] [--vllm-base-url URL] [--stream-timeout S]
                       [--text] [--json]

Positional args:
  IMAGE ...            One or more image FILE PATHS
                       (PNG/JPEG/...). Read as bytes; each
                       becomes one row in the output. A missing
                       path is a usage error BEFORE any client
                       construction. At least one required.

Flags:
  --model MODEL        provider/model string; must be an onnx/
                       image model (e.g. onnx/clip-vit-b32-vision).
                       NO DEFAULT: image embedding is opt-in
                       (there is no canonical default image
                       model the way mock/compass serves text).
                       Reads $LLMKIT_EMBED_MODEL like embed.
  --text               Compact table, one row per image (the
                       file path is the row label). Default: JSON.
  --json               Explicit synonym for JSON output.

Model directory: the onnx provider needs weights on disk. Set
$LLMKIT_ONNX_MODEL_DIR (a DIRECTORY of .onnx files, never a
single file path) or pass model_dir via provider_configs in
embedding code. Missing both: fail-loud error naming the
kwarg and the env var.

Semantics: no retries (deterministic local calls), unit-
normalized 512-dim (model-dependent) vectors, order preserved.
