# 094 -- Per-Subclass `__init__` Kwargs Validation

Each provider subclass validates its constructor kwargs and raises
`TypeError` for any unknown keys. This prevents typos and obsolete
params from silently failing at first call time.

## Implementation

All shipped providers enforce this (Anthropic, OpenAI, Ollama,
Gemini, Mock, ONNX, Vllm, OpenAI-Responses -- the mock adopted it
deliberately, ONNX keeps its own message face by design, and the
two OpenAI-wire subclasses inherit the shared signature). The law is single-homed: `LLMProvider._reject_unknown_kwargs`
raises the TypeError; each subclass `__init__` binds `**_unused` in
its signature and calls the helper:

```python
def __init__(self, *, known_param: ..., **_unused) -> None:
    self._reject_unknown_kwargs(_unused)
```

### AnthropicProvider

```python
def __init__(
    self,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 300.0,
    stream_timeout: float = 900.0,        # spec 095: 900s gap default
    stream_connect_timeout: float = 5.0,  # connect-phase timeout
    **_unused,
) -> None:
    self._reject_unknown_kwargs(_unused)
    super().__init__(timeout=timeout, stream_timeout=stream_timeout,
                     stream_connect_timeout=stream_connect_timeout)
    ...
```

Known keys: `api_key`, `base_url`, `timeout`, `stream_timeout`,
`stream_connect_timeout` (per spec 095)

### OpenAIProvider

```python
def __init__(
    self,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 300.0,
    stream_timeout: float = 900.0,  # spec 095: 900s gap default
    stream_connect_timeout: float = 5.0,  # connect-phase timeout
    organization: str | None = None,
    **_unused,
) -> None:
    self._reject_unknown_kwargs(_unused)
    super().__init__(timeout=timeout, stream_timeout=stream_timeout,
                     stream_connect_timeout=stream_connect_timeout)
    ...
```

Known keys: `api_key`, `base_url`, `timeout`, `stream_timeout`,
`stream_connect_timeout`, `organization`

### OllamaProvider

```python
def __init__(
    self,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 300.0,
    stream_timeout: float = 900.0,  # spec 095: 900s gap default
    stream_connect_timeout: float = 5.0,  # connect-phase timeout
    show_concurrency: int | None = None,  # /api/show fetch concurrency
                                          # for the resolution ladder
    **_unused,
) -> None:
    self._reject_unknown_kwargs(_unused)
    super().__init__(timeout=timeout, stream_timeout=stream_timeout,
                     stream_connect_timeout=stream_connect_timeout)
    ...
```

Known keys: `base_url`, `api_key`, `timeout`, `stream_timeout`,
`stream_connect_timeout`, `show_concurrency`

`api_key`: optional Bearer auth token for Ollama Cloud.
If provided, sent as `Authorization: Bearer <key>` header on all
requests. Local Ollama works without auth. Also read from the
`OLLAMA_API_KEY` environment variable.

## Known keys per provider

| Provider | Known kwargs |
|---|---|
| `AnthropicProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `allow_insecure_http` |
| `OpenAIProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `allow_insecure_http`, `organization` |
| `OllamaProvider` | `base_url`, `api_key`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `allow_insecure_http`, `show_concurrency` |
| `GeminiProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `allow_insecure_http`, `allow_custom_base_url` |
| `VllmProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `allow_insecure_http` |
| `OpenAIResponsesProvider` | inherits `OpenAIProvider`'s signature (no `__init__` of its own) |
| `MockLLMProvider` | only its named params (`responses`, `embed_dim`); unknown kwargs -> `TypeError` ("MockLLMProvider got unexpected keyword argument(s): ...") -- the mock is config-less BY DESIGN, so ANY config kwarg (base_url, api_key, timeout, ...) is a mistake and fails loud at construction |
| `OnnxProvider` | `model_dir`, `timeout` (unknown kwargs -> `TypeError`: "OnnxProvider got unknown kwargs: ...; accepted: model_dir, timeout") |

## Contract

- **Unknown kwargs raise `TypeError` at construction time.** The
  error message lists the unknown keys sorted alphabetically.
- **Valid kwargs are fully specified by the `__init__` signature.**
  Adding a new config parameter requires adding it to the signature
  and updating the known-keys list.
- **`**_unused` captures all kwargs not matching the named
  parameters.** The underscore prefix is the convention for "deliberately
  consumed but unused."
- **The parent `LLMProvider.__init__` does NOT accept `**kwargs`.**
  It is explicitly typed. If a future base-class param is added, it
  must be propagated through each subclass `__init__` signature.

## Exception handling

`TypeError` is the exception type because this is a **programming
error** — the caller passed incorrect arguments. It is distinct
from `ValueError` (valid argument type but invalid value) and
`LLMKitProviderError` (provider/transport issues).

The error message format is:
```
{ClassName} got unexpected keyword argument(s): {key1}, {key2}
```

Example:
```
OpenAIProvider got unexpected keyword argument(s): api_key, org
```

One shipped provider deviates from this exact format:
`OnnxProvider` raises
```
OnnxProvider got unknown kwargs: ['k']; accepted: model_dir, timeout
```
-- the same fail-closed contract (unknown kwargs raise `TypeError`
listing the keys sorted) with its own message shape, which also
names the accepted set. The deviation is intentional, not a bug
to normalize.

## Testing

Each provider's construction tests pin its rejection behavior (an
invalid kwarg fails loud at construction). If a future provider
adds a new config param, existing tests that pass the old param
set continue to work (the new one is optional with a default).
The known-keys table above is the reference for the whole
registry; the raise is single-homed in
`LLMProvider._reject_unknown_kwargs` and its message face
(class name + sorted keys) is byte-stable across all providers
except the spec'd ONNX deviation below.
