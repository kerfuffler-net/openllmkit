"""Gemini model-list entry translation (a /models entry into a ModelInfo).
"""

from __future__ import annotations

from typing import Any

from llmkit.model_info import ModelInfo

from llmkit.errors import LLMKitProviderError


def translate_gemini_entry(
    entry: dict[str, Any],
    provider_key: str = "gemini",
) -> "ModelInfo | None":
    """Translate a Gemini ``/v1/models`` entry into a ``ModelInfo``.

    The Gemini-native entry has shape::

        {
            "name": "models/gemini-2.5-pro",
            "displayName": "Gemini 2.5 Pro",
            "supportedGenerationMethods": [
                "generateContent", "streamGenerateContent",
                "countTokens", "createCachedContent",
                "batchEmbedContents", "embedContent"
            ],
            "inputTokenLimit": 1048576,
            "outputTokenLimit": 65536,
            ...
        }

    Steps:

    1. **Strip ``models/`` prefix** from ``name`` to get the
       ``model_id``. Gemini's REST API nests PUBLIC model ids
       under ``models/`` (tuned models live under the
       ``tunedModels/`` namespace, which the ``models/{id}``
       endpoint cannot resolve -- translated to None and dropped
       at the listing site); the canonical shape uses the bare id.
    2. **Declare the API-confirmed capability flags**: the
       ``supportedGenerationMethods`` rows decide ``completion``
       (generateContent) and ``embedding`` (embedContent) --
       the API's declaration, nothing more. The two flags ride
       the ``api_caps`` field as a PARTIAL live row; compose() merges
       them with the bundled rungs (spec 050). This translator
       never fills ``ModelInfo.capabilities`` itself, and never
       infers a flag the method list does not encode.
    3. **Bundled data owns every claim the API does not declare**
       (spec 103: claims are data, never translator code): the
       bundled ``gemini_models.json`` exact rows, ``families``
       prefix rows and ``defaults`` block fill the remaining
       capability faces at compose time.
    4. **Context window**: prefer the API's
       ``inputTokenLimit``; fall back to the bundled
       ``*_models.json`` via ``ModelInfoLookup``.
    5. **Max output tokens**: from ``outputTokenLimit`` (no
       fallback needed; the field is reliably present).

    """
    if not isinstance(entry, dict):
        # A malformed listing entry (a bare string/null row) reads
        # every field with .get(): refuse typed instead of crashing
        # on the AttributeError.
        raise LLMKitProviderError(
            provider_key, None,
            f"{provider_key} models entry is {type(entry).__name__}, "
            "not an object (malformed payload)")
    raw_name = entry.get("name", "")
    if not isinstance(raw_name, str):
        raise LLMKitProviderError(
            provider_key, None,
            f"gemini models entry 'name' is {type(raw_name).__name__}, "
            "expected a string (malformed payload)")
    # Only bare model ids route to the models/ endpoint (list_models_full
    # builds its URLs from these): a tunedModels/{id} entry carries the
    # tuned namespace, which the completion models/{id} URL cannot
    # resolve -- translated to None and dropped at the listing site
    # (its capability facts stay reachable through the bundled rows).
    if raw_name.startswith("tunedModels/"):
        return None
    # Strip "models/" prefix.
    model_id = raw_name[len("models/"):] if raw_name.startswith("models/") else raw_name
    if not model_id:
        # A missing or empty 'name' (or a bare "models/" prefix) leaves
        # model_id empty: ModelInfo(id="") would pollute the by-id maps
        # and the listing's models/{id} URLs -- the family's id law
        # refuses typed (the ollama twin carries the same face).
        raise LLMKitProviderError(
            provider_key, None,
            "gemini models entry 'name' is empty after the 'models/' "
            "strip (malformed payload)",
        )

    # Single shared mechanism. Gemini's API declares
    # capability flags via ``supportedGenerationMethods`` -- those are
    # the live truth and win. Flags the API does NOT declare
    # (tool_use / thinking / vision / structured_output) resolve
    # through the base-class ladder
    # (exact models entry > first matching families row >
    # defaults).
    supported = entry.get("supportedGenerationMethods") or []
    api_caps: dict[str, bool] = {}
    if isinstance(supported, list) and supported:
        # Only a declared LIST reads: a dict would membership-test
        # its keys, a scalar its characters -- either could
        # silently flip a flag. Exactly what the API reports
        # composes here (an embedding-only entry composes False;
        # the bundled rows own the True faces).
        api_caps["completion"] = "generateContent" in supported
        api_caps["embedding"] = "embedContent" in supported
        # vision / structured_output / tool_use / thinking are NOT
        # API-declared (the method list does not encode them): they
        # resolve through the bundled rungs at compose() per spec 050.

    # A PARTIAL live row: only what the API declared; compose() merges the rungs.
    ctx = entry.get("inputTokenLimit")
    out_cap = entry.get("outputTokenLimit")
    for _f, _v in (("inputTokenLimit", ctx), ("outputTokenLimit", out_cap)):
        # int or absent only: a string/float/bool from a malformed
        # listing must not enter the ladder as a declared number (the
        # anthropic translator runs the same guard on its count face).
        if _v is not None and (
            isinstance(_v, bool) or not isinstance(_v, int)
        ):
            raise LLMKitProviderError(
                provider_key, None,
                f"{provider_key} listing {model_id!r}: {_f} is "
                f"{type(_v).__name__}, not an int (malformed listing)",
            )
    display = entry.get("displayName", "")
    if not isinstance(display, str):
        # The count guards above face malformed numbers; a malformed
        # display face must not ride either (a dict/list would ride
        # the row silently).
        raise LLMKitProviderError(
            provider_key, None,
            f"{provider_key} listing {model_id!r}: displayName is "
            f"{type(display).__name__}, not a string (malformed listing)",
        )
    return ModelInfo(
        id=model_id,
        provider=provider_key,
        family="gemini",
        display_name=display,
        context_window=ctx,
        max_output_tokens=out_cap,
        raw=dict(entry),
        api_caps=api_caps,
        api_caps_exhaustive=False,
    )
