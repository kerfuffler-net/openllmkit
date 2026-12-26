"""llmkit -- thin, provider-agnostic LLM HTTP abstraction.

Public surface lives in this module. Provider modules are under
``llmkit.providers`` and are not part of the public API.
"""

from llmkit.client import AsyncLLMClient, LLMClient, parse_model
from llmkit.client_config import ClientConfig
from llmkit.constants import (
    AUDIO_GENERATION_CAPABILITY,
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    IMAGE_GENERATION_CAPABILITY,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
    LLMKIT_EMBED_MODEL,
    LLMKIT_SPEAK_MODEL,
    LLMKIT_TRANSCRIBE_MODEL,
    LLMKIT_MODEL,
    LLMKIT_PROVIDER,
)
from llmkit.errors import (
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitJsonError,
    LLMKitLifecycleError,
    LLMKitMalformedResponseError,
    LLMKitRequestError,
    LLMKitRequestTooLargeError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
    LLMKitStreamError,
    LLMKitStreamTimeoutError,
    LLMKitStreamTextOverflowError,
    LLMKitUnavailableError,
)
from llmkit.messages import (
    AudioBlock,
    ContentBlock,
    ImageBlock,
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.model_info import ModelInfo
from llmkit.density import TokenEstimate, estimate_request, estimate_tokens
from llmkit.json_parse import parse_json
from llmkit.types import (
    ChatResponse,
    MediaBlock,
    PingResult,
    ResponseSchema,
    StreamChunk,
    SynthesisResult,
    TokenUsage,
    Tool,
    ToolCall,
    ToolChoice,
    TranscriptionResult,
)

__all__ = [
    # Client
    "LLMClient",
    "AsyncLLMClient",
    "ClientConfig",
    "parse_model",
    "parse_json",
    # Provider ABC + response types
    "ChatResponse",
    "StreamChunk",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ResponseSchema",
    "PingResult",
    "TokenUsage",
    "TranscriptionResult",
    "SynthesisResult",
    "MediaBlock",
    # Messages
    "Message",
    "Role",
    "TextBlock",
    "ImageBlock",
    "AudioBlock",
    "ToolUseBlock",
    "ToolResultBlock",
    "ContentBlock",
    # Model metadata (canonical shape)
    "ModelInfo",
    # Token counting
    "TokenEstimate",
    "estimate_tokens",
    "estimate_request",
    # Capability vocabulary re-exports (llmkit.constants is the one
    # home; "synthesis" is the speak task's own string, not a caps key)
    "AUDIO_GENERATION_CAPABILITY",
    "COMPLETE_CAPABILITY",
    "EMBED_CAPABILITY",
    "IMAGE_GENERATION_CAPABILITY",
    "SPEAK_CAPABILITY",
    "TRANSCRIBE_CAPABILITY",
    # Env-var name constants (re-exported for CLI-layer import)
    "LLMKIT_PROVIDER",
    "LLMKIT_MODEL",
    "LLMKIT_EMBED_MODEL",
    "LLMKIT_SPEAK_MODEL",
    "LLMKIT_TRANSCRIBE_MODEL",
    # Errors
    "LLMKitError",
    "LLMKitConfigurationError",
    "LLMKitJsonError",
    "LLMKitLifecycleError",
    "LLMKitRequestError",
    "LLMKitRequestTooLargeError",
    "LLMKitProviderError",
    "LLMKitAuthError",
    "LLMKitRateLimitError",
    "LLMKitQuotaError",
    "LLMKitStreamError",
    "LLMKitStreamTimeoutError",
    "LLMKitStreamTextOverflowError",
    "LLMKitNotSupportedError",
    "LLMKitMalformedResponseError",
    "LLMKitUnavailableError",
]

# Single source of truth for the version. The primary source
# is the installed package metadata; the fallback reads pyproject.toml
# directly (so an unpacked source tree works without a hardcoded
# version string that drifts from the real one). The last-resort
# fallback returns 'unknown' with a RuntimeWarning rather than
# crashing on import -- a consumer can decide what to do with the
# literal string.
def _resolve_version() -> str:
    """Return the llmkit version string.

    Resolution order:
      1. ``importlib.metadata.version('openllmkit')`` -- the
         distribution name (every pip install of the wheel)
      2. ``importlib.metadata.version('llmkit')`` -- the legacy
         installed name (environments installed before the rename)
      3. Read ``pyproject.toml`` from the package's parent (or
         grandparent) tree (source checkout / no install)
      4. Return ``'unknown'`` with a ``RuntimeWarning`` -- a broken
         install is visible (consumers see the literal string and the
         warning), but the library does not crash on import
    """
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    # The distribution is named openllmkit; the import package is
    # llmkit (the scikit-learn pattern). The wheel install resolves
    # by the distribution name; a legacy environment may still carry
    # the old name; a source checkout has neither metadata face, so
    # the pyproject.toml fallback reads the tree.
    try:
        return _pkg_version("openllmkit")
    except PackageNotFoundError:
        pass
    try:
        return _pkg_version("llmkit")
    except PackageNotFoundError:
        pass
    # Fallback: read pyproject.toml from the package's parent tree.
    # Works when running from a source checkout (no pip install -e).
    #
    # Python 3.14 is the minimum (requires-python >= 3.14); tomllib
    # itself has shipped since 3.11, so its availability is not the
    # reason for the floor -- the floor rides the package's own
    # requires-python. A regex-based parse would be fragile in
    # two ways: (a) a [project] table using
    # dynamic version plus a later [tool.*] table carrying version =
    # would yield the tool table's version; (b) a version = line inside
    # a multi-line string in [project] would match first. tomllib does
    # a proper parse, so both failure modes are gone.
    import tomllib
    from pathlib import Path
    _here = Path(__file__).resolve().parent
    for _candidate in (_here.parent, _here.parent.parent):
        _pyproject = _candidate / "pyproject.toml"
        if _pyproject.is_file():
            try:
                _text = _pyproject.read_text(encoding="utf-8")
            except OSError:
                continue
            try:
                _data = tomllib.loads(_text)
            except Exception:
                # Malformed TOML or parse error -- skip this candidate.
                continue
            _proj = _data.get("project") or {}
            if (isinstance(_proj, dict) and _proj.get("version")
                    and str(_proj.get("name") or "") == "openllmkit"):
                # The name check keeps a vendored host project's
                # [project].version from reporting as llmkit's.
                return str(_proj["version"])
            # [project] present but no static version (dynamic version)
            # -- no version to report from this file; keep looking.
    # Last resort: a minimal fallback that is clearly not the real
    # version, so a broken install is visible (and a consumer that
    # needs the real version should catch the metadata error).
    # Emit a warning so a broken install is not completely silent.
    import warnings
    warnings.warn(
        "llmkit version could not be resolved from importlib.metadata "
        "or pyproject.toml; returning 'unknown'. The package may be "
        "improperly installed.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "unknown"

def __getattr__(name: str) -> str:
    """PEP 562 lazy module attrs: the version resolves on first
    access, so ``import llmkit`` pays no metadata/filesystem I/O.
    The resolved value caches as the module attribute."""
    if name == "__version__":
        value = _resolve_version()
        globals()["__version__"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
