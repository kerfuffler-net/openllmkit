"""Canonical model metadata shape.

The library exposes a single, provider-agnostic shape for model
information. Providers implement ``LLMProvider.list_models_full()``
by translating their native API response into this shape. Consumers
(the ``llmkit`` CLI and downstream
consumers) read the canonical shape and never branch on provider.

Why a canonical shape
---------------------

Without it, consumers would need to know the differences between
providers' native responses -- Anthropic's ``/v1/models`` has a
``capabilities`` block with nested dicts, Ollama's ``/api/show`` has
``model_info`` (key/value pairs from the GGUF metadata) plus
``details`` plus ``parameters``, and the future OpenAI response will
have its own shape. That would defeat the purpose of the
abstraction: ``llmkit`` is supposed to make provider differences
invisible.

The canonical shape has:

  * A flat ``capabilities`` dict with a small, fixed vocabulary of
    boolean fields. Providers translate their native field names into
    this vocabulary (e.g. Anthropic's ``thinking.supported`` ->
    ``capabilities.thinking``; Ollama's ``capability`` array
    entries -> ``completion``/``embedding``/``vision``).
  * Numeric fields (``context_window``, ``max_output_tokens``) that
    are provider-shaped.
  * A ``raw`` field that contains the provider-native response
    verbatim. This is the escape hatch for provider-specific features
    we haven't promoted to canonical. Consumers should not depend on
    ``raw`` for portability; it exists so provider-native features are
    available when needed without losing information at translation
    time.
"""

from __future__ import annotations

from typing import Any

from llmkit.errors import LLMKitMalformedResponseError
from llmkit.model_info import ModelInfo
from llmkit.model_info_parse import CAPABILITY_FIELDS, _family_of

# translate_* helpers and render_capabilities are defined here;
# ModelInfo / ModelInfoLookup / CAPABILITY_FIELDS live in
# ``llmkit.model_info`` (canonical home).
__all__ = [
    "translate_anthropic_entry",
    "translate_ollama_entry",
    "translate_openai_entry",
    "render_capabilities",
]

# ModelInfo / CAPABILITY_FIELDS live in ``llmkit.model_info`` (the
# canonical location for model metadata). Imported here for internal
# use by the translate_* helpers and render_capabilities; NOT a
# re-export surface -- import from ``llmkit.model_info``.
# The per-provider ModelInfoLookup singleton lives in
# ``llmkit.model_info.get_lookup()``; the translate_* helpers call it
# directly (no local alias).

# Ollama's native ``capabilities`` array values mapped to canonical
# capability names (Ollama's "insert" is a text-insertion capability,
# carried as completion; its "audio" is the audio-INPUT face -- the
# speak door has no ollama wire).
OLLAMA_CAPABILITY_MAP: dict[str, str] = {
    "completion": "completion",
    "vision": "vision",
    "embedding": "embedding",
    "tools": "tool_use",
    "thinking": "thinking",
    "insert": "completion",
    "audio": "audio_transcribe",
}

# Anthropic's native capability keys (/v1/models) mapped to canonical
# capability names; the payload's ``{"supported": bool}`` value decides.
ANTHROPIC_CAPABILITY_MAP: dict[str, str] = {
    "image_input": "vision",
    "thinking": "thinking",
    "code_execution": "code_execution",
    "structured_outputs": "structured_output",
    "pdf_input": "pdf",
}


def render_capabilities(info: ModelInfo) -> str:
    """Render a ModelInfo as a human-readable block.

    Output is suitable for printing to stderr in a REPL or CLI.
    The format is consistent across providers because the input
    is canonical -- consumers don't need to know which provider
    produced the data.

    Example output::

        === anthropic/claude-haiku-4-5-20251001 ===
          display name:     Claude Haiku 4.5
          family:           claude
          context window:   200,000
          max output:       64,000
          capabilities:
            completion:          supported
            embedding:           not supported
            vision:              not supported
            tool_use:            not supported
            thinking:            supported
            code_execution:      not supported
            structured_output:   not supported
            audio_transcribe:    not supported
            audio_speak:         not supported
            pdf:                 not supported
    """
    lines: list[str] = []
    lines.append(f"=== {info.provider}/{info.id} ===")
    if info.display_name:
        lines.append(f"  display name:     {info.display_name}")
    if info.family:
        lines.append(f"  family:           {info.family}")
    if info.context_window is not None:
        lines.append(f"  context window:   {info.context_window:,}")
    if info.max_output_tokens is not None:
        lines.append(f"  max output:       {info.max_output_tokens:,}")
    # Capability block: every known field, in fixed order, with
    # a clear "supported" / "not supported" annotation.
    if info.capabilities:
        lines.append("  capabilities:")
        # Compute the longest key for alignment.
        width = max(len(k) for k in info.capabilities.keys())
        for key in CAPABILITY_FIELDS:
            supported = info.capabilities.get(key, False)
            marker = "supported" if supported else "not supported"
            lines.append(f"    {key:<{width}}  {marker}")
    else:
        lines.append("  (no capabilities advertised)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Translation helpers
# ---------------------------------------------------------------------------

def translate_anthropic_entry(entry: dict[str, Any], provider_key: str = "anthropic") -> ModelInfo:
    """Translate an entry from Anthropic's /v1/models into a ModelInfo.

    The Anthropic-native entry has shape::

        {
            "type": "model",
            "id": "claude-haiku-4-5-20251001",
            "display_name": "Claude Haiku 4.5",
            "max_input_tokens": 200000,
            "max_tokens": 64000,
            "capabilities": {
                "image_input": {"supported": True},
                "thinking": {"supported": True, "types": {...}},
                "code_execution": {"supported": True},
                "structured_outputs": {"supported": True},
                "pdf_input": {"supported": True},
                "context_management": {"supported": True},
                "batch": {"supported": True},
                "citations": {"supported": True},
                ...
            }
        }

    The row is PARTIAL (only what the API declared; ``compose()`` merges
    the bundle). Anthropic's API
    declares a rich capability block (vision / thinking /
    code_execution / structured_output / pdf) -- those flags are the
    live truth and win. The flags the API does NOT surface (tool_use,
    completion) are resolved through the bundled capability ladder
    (the bundled exact rung > family > defaults, spec 050).
    """
    if not isinstance(entry, dict):
        # A malformed listing entry (a bare string/null row) reads
        # every field with .get(): refuse typed instead of crashing
        # on the AttributeError.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"{provider_key} models entry is {type(entry).__name__}, "
            "not an object (malformed payload)",
        )
    raw_caps = entry.get("capabilities") or {}
    if not isinstance(raw_caps, dict):
        # A malformed capabilities row (non-object): read as absent
        # rather than crashing on .get().
        raw_caps = {}
    raw_id = entry.get("id") or ""
    if not isinstance(raw_id, str) or not raw_id:
        # An id-less or non-string id is provider garbage, not a
        # model: a truthy int or dict crashes the id's own reads
        # bare (refuse typed, never a TypeError).
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"{provider_key} models entry carries a non-string or "
            "absent id (malformed payload)",
        )

    # Flags the Anthropic API declares -- the live truth. Only flags
    # present in the payload are authoritative; absent ones (and any
    # malformed non-dict row) fall through to the ladder below.
    api_caps: dict[str, bool] = {}
    for native_key, canonical_key in ANTHROPIC_CAPABILITY_MAP.items():
        raw_flag = raw_caps.get(native_key)
        if isinstance(raw_flag, dict):
            api_caps[canonical_key] = bool(
                raw_flag.get("supported", False)
            )

    # A PARTIAL live row: only what the API declared. The bundle never
    # fills it here; compose() merges the rungs (spec 050).
    ctx = entry.get("max_input_tokens")
    out_cap = entry.get("max_tokens")
    for _f, _v in (("max_input_tokens", ctx), ("max_tokens", out_cap)):
        # int or absent only: a string/float/bool from a malformed
        # listing must not enter the ladder as a declared number (the
        # ollama translator runs the same guard on its context face).
        if _v is not None and (
            isinstance(_v, bool) or not isinstance(_v, int)
        ):
            raise LLMKitMalformedResponseError(
                provider_key, None,
                f"{provider_key} listing {raw_id!r}: {_f} is "
                f"{type(_v).__name__}, not an int (malformed listing)",
            )
    return ModelInfo(
        id=raw_id,
        provider=provider_key,
        family=_family_of(raw_id),
        display_name=entry.get("display_name", ""),
        context_window=ctx,
        max_output_tokens=out_cap,
        raw=dict(entry),
        api_caps=api_caps,
        api_caps_exhaustive=False,
    )


def translate_ollama_entry(
    show_response: dict[str, Any],
    *,
    provider_key: str = "ollama",
    exhaustive: bool | None = None,
) -> ModelInfo:
    """Translate an Ollama /api/show response into a ModelInfo.

    ``exhaustive=None`` (the default) resolves to ``True``: Ollama's
    capability array is exhaustive by contract, so a direct call reads
    as merge mode B. The provider's own ``api_capabilities_exhaustive``
    flag controls the merge on the wire; a direct caller overrides it
    by passing ``exhaustive`` explicitly (``False`` falls to the
    ladder).

    The Ollama-native shape::

        {
            "modelfile": "...",
            "parameters": "...",
            "template": "...",
            "details": {
                "format": "gguf",
                "family": "llama",
                "families": ["llama"],
                "parameter_size": "8B",
                "quantization_level": "Q4_0",
                "parent_model": ""
            },
            "model_info": {
                "general.architecture": "llama",
                "general.file_type": 2,
                "llama.context_length": 4096,
                "llama.embedding_length": 4096,
                "llama.block_count": 32,
                ...
            },
            "capabilities": ["completion"]  # or ["completion", "vision"], etc.
        }

    The ``capabilities`` array is Ollama's own flag list -- the live
    truth. The ``model_info`` block has the architecture-specific
    context length under ``<arch>.context_length``; we dig that out.

    The row is PARTIAL (``compose()`` merges the bundle). Ollama declares
    ``api_capabilities_exhaustive=True`` (merge mode B, a field on
Ollama's ``ProviderCapabilities`` object): when the
    payload carries a ``capabilities`` array, that list is the whole
    story and a flag the API did NOT list is genuinely absent (so
    embedding-only models correctly stay ``completion: False``).
    When the payload has no ``capabilities`` field at all, there is
    nothing to be exhaustive about, so it falls to the pure ladder.

    ``exhaustive`` mirrors the provider class's
    ``api_capabilities_exhaustive`` flag; the provider passes it in.
    When ``None`` (direct call without a provider), it defaults to
    ``True`` -- Ollama's capability array is exhaustive by contract.
    """
    if not isinstance(show_response, dict):
        # A malformed show body (a bare string/null) reads every
        # field with .get(): refuse typed instead of crashing on
        # the AttributeError.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"{provider_key} show response is "
            f"{type(show_response).__name__}, not an object "
            "(malformed payload)",
        )
    if exhaustive is None:
        exhaustive = True
    # Ollama's capabilities array: 'completion', 'vision', 'embedding',
    # 'tools', 'insert', 'audio'. Map to canonical names. These are the
    # API-declared flags (the live truth). ``api_declared`` is True only
    # when the payload actually carried a real capabilities LIST; a bare
    # payload has nothing declared and falls to the ladder.
    # A present-but-null (or non-list) capabilities value is
    # "not declared" — marking it declared would make merge mode B
    # treat the model as having an exhaustive EMPTY capability set
    # (e.g. a vision model reported as completion-only) instead of
    # falling to the ladder.
    raw_caps = show_response.get("capabilities")
    # An empty list declares nothing: treating it as an exhaustive empty set would
    # report every flag False, so it falls to the ladder like a missing field.
    api_declared = isinstance(raw_caps, list) and bool(raw_caps)
    native_caps: list[Any] = raw_caps if isinstance(raw_caps, list) and raw_caps else []
    api_caps: dict[str, bool] = {}
    for native_name, canonical_name in OLLAMA_CAPABILITY_MAP.items():
        if native_name in native_caps:
            api_caps[canonical_name] = True

    raw_ollama_id = (
        show_response.get("model") or show_response.get("name") or ""
    )
    if not isinstance(raw_ollama_id, str):
        # A non-string id (a dict/list riding 'model') is not an id at
        # all: refuse typed beside the emptiness gate (the family's id
        # law -- an id is a str, never a payload object).
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"ollama show response 'model'/'name' is "
            f"{type(raw_ollama_id).__name__}, not a string "
            "(malformed payload)",
        )
    if not raw_ollama_id:
        # The model/name fallback chain is exhausted: a show response
        # carrying neither key builds no row (the family's id law:
        # refuse typed instead of building ModelInfo(id="")).
        raise LLMKitMalformedResponseError(
            provider_key, None,
            "ollama show response carries neither 'model' nor 'name' "
            "(malformed payload)",
        )

    # Pull context length from the architecture-specific key in
    # model_info. e.g. for a llama model: model_info["llama.context_length"].
    model_info = show_response.get("model_info") or {}
    if not isinstance(model_info, dict):
        # A truthy non-dict model_info row reads absent (the same
        # read-as-absent face the anthropic twin extends to its
        # capabilities container): the arch/context reads below run
        # on the {} default.
        model_info = {}
    arch = model_info.get("general.architecture", "")
    context_window = None
    if arch:
        cl = model_info.get(f"{arch}.context_length")
        # bool rides int as 0/1: excluded per the boundary want.
        if isinstance(cl, int) and not isinstance(cl, bool):
            context_window = cl

    details = show_response.get("details") or {}
    if not isinstance(details, dict):
        # A truthy non-dict details row reads absent: family falls
        # through to the arch/"" defaults below.
        details = {}
    # Neither details.family nor the architecture key may be present
    # in a sparse /api/show body. ModelInfo.family is typed str; fall
    # back to "" (the same default the arch variable above carries)
    # instead of leaking None.
    family = details.get("family") or arch or ""

    # Ollama doesn't expose a max_output_tokens separately; it's
    # bundled into the context window. Leave None so the renderer
    # can skip the line.
    max_output_tokens = None

    # The returned id/display_name must use the SAME fallback as the
    # lookup key above (raw_ollama_id). dict.get does not fall back on
    # an empty-string or None value, so the code must not return
    # id='' or id=None while the capability/context lookups ran
    # against a real name.
    return ModelInfo(
        id=raw_ollama_id,
        provider=provider_key,
        family=family,
        display_name=raw_ollama_id,
        # parent_model is the base model a fine-tune was derived from,
        # not a human-friendly display name. Use the model id itself.
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        raw=dict(show_response),
        api_caps=api_caps,
        api_caps_exhaustive=bool(exhaustive and api_declared),
    )


def translate_openai_entry(entry: dict[str, Any], provider_key: str = "openai") -> ModelInfo:
    """Translate an entry from OpenAI's /v1/models into a ModelInfo.

    OpenAI's /v1/models response has the shape::

        {
            "id": "gpt-4o-2024-08-06",
            "object": "model",
            "created": 1727650928,
            "owned_by": "openai"
        }

    OpenAI doesn't surface a rich ``capabilities`` block the way
    Anthropic does (the /v1/models payload is sparse: id, owned_by,
    created). So OpenAI has no API-declared capability flags -- the
    pure ladder result is authoritative. Context window and pricing
    also come from the same file.
    """
    if not isinstance(entry, dict):
        # A malformed listing entry (a bare string/null row) reads
        # every field with .get(): refuse typed instead of crashing
        # on the AttributeError.
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"{provider_key} models entry is {type(entry).__name__}, "
            "not an object (malformed payload)",
        )
    raw_id = entry.get("id") or ""
    if not isinstance(raw_id, str) or not raw_id:
        # An id-less or non-string id is provider garbage, not a
        # model: a truthy int or dict crashes the id's own reads
        # bare (refuse typed, never a TypeError).
        raise LLMKitMalformedResponseError(
            provider_key, None,
            f"{provider_key} /v1/models entry carries a non-string or "
            "absent id (malformed payload)",
        )

    # OpenAI's family is the first segment of the id, before the
    # first dash. e.g. "gpt-4o-2024-08-06" -> "gpt".
    # Embedding models use "text-embedding-3-small" -> "text".
    family = _family_of(raw_id)

    # A PARTIAL live row: the /v1/models payload declares only the id.
    return ModelInfo(
        id=raw_id,
        provider=provider_key,
        family=family,
        raw=dict(entry),
        api_caps={},
        api_caps_exhaustive=False,
    )
