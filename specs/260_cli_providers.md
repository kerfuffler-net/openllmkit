# 260 -- `llmkit providers`

List all providers known to llmkit, including stub providers
(a stub is the registered-but-unimplemented class: calling it
raises `LLMKitUnavailableError`, which subclasses
`NotImplementedError` — catch the typed name).

```
llmkit providers

Output (sorted by key; stub rows name the reason):
  anthropic     implemented
  gemini        implemented
  mock          implemented
  ollama        implemented
  onnx          implemented
  openai        implemented
  vllm          implemented
```
