# 094 -- Per-Subclass `__init__` Kwargs Validation

Each provider subclass validates its constructor kwargs and raises
`TypeError` for any unknown keys. This prevents typos and obsolete
params from silently failing at first call time.

## Implementation

All shipped providers implement this (Anthropic, OpenAI, Ollama,
Gemini, Mock, ONNX -- the mock and ONNX providers adopted the
pattern deliberately to match the real providers' fail-closed
contract). The pattern is:

```python
def __init__(self, *, known_param: ..., **_unused) -> None:
    if _unused:
        raise TypeError(
            f"{__class__.__name__} got unexpected keyword argument(s): "
            f"{', '.join(sorted(_unused))}"
        )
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
    if _unused:
        raise TypeError(
            f"AnthropicProvider got unexpected keyword argument(s): "
            f"{', '.join(sorted(_unused))}"
        )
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
    if _unused:
        raise TypeError(
            f"OpenAIProvider got unexpected keyword argument(s): "
            f"{', '.join(sorted(_unused))}"
        )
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
    if _unused:
        raise TypeError(
            f"OllamaProvider got unexpected keyword argument(s): "
            f"{', '.join(sorted(_unused))}"
        )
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
| `AnthropicProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout` |
| `OpenAIProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `organization` |
| `OllamaProvider` | `base_url`, `api_key`, `timeout`, `stream_timeout`, `stream_connect_timeout`, `show_concurrency` |
| `GeminiProvider` | `api_key`, `base_url`, `timeout`, `stream_timeout`, `stream_connect_timeout` |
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
OpenAIProvider got unexpected keyword argument(s): org, api_key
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
registry: the pattern is a deliberate contract across all six
providers, each with its own message format.
