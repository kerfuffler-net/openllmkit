"""Module layout tests for the Gemini provider package.

``llmkit.providers.gemini`` is a package: ``provider.py`` holds
``GeminiProvider`` (transport + public API), ``convert.py`` the request-side
helpers, ``parse.py`` the response / usage / SSE helpers, ``models.py`` the
model-list entry translation and ``media.py`` the audio codec / media
payload faces. These tests pin that layout: each helper has ONE
canonical home, provider.py defines no copy of them, and the old
``gemini_internal`` module is gone (no shim).
"""

from __future__ import annotations

import importlib
import importlib.util

import llmkit.providers.gemini.convert as _convert
import llmkit.providers.gemini.media as _media
import llmkit.providers.gemini.models as _models
import llmkit.providers.gemini.parse as _parse
import llmkit.providers.gemini.provider as _provider

PKG = "llmkit.providers.gemini"

CONVERT = (
    "_build_chat_payload", "_build_embed_payload", "_build_generation_config",
    "_block_to_part", "_messages_to_gemini", "_tool_choice_to_gemini",
    "_tools_to_gemini", "_part_provider_data",
)
PARSE = (
    "_handle_gemini_sse_event", "_parse_embed_response", "_parse_response",
    "_prompt_block_reason", "_part_to_tool_call", "_usage_from_metadata",
    "SSEEventResult",
)
MODELS = ("translate_gemini_entry",)
MEDIA = (
    "_pcm_to_wav", "_audio_container_mime", "_mime_rate",
    "_audio_sample_rate", "_synthesis_result", "_extract_media_part",
    "_transcription_result", "_build_image_payload",
    "_build_media_payload", "_build_media_payload_for_audio_input",
)


def test_the_provider_class_is_exported_by_the_package_and_defined_in_provider():
    from llmkit.providers.gemini import GeminiProvider

    assert GeminiProvider.__module__ == f"{PKG}.provider"
    for method in (
        "complete", "acomplete", "complete_stream", "acomplete_stream",
        "embed", "aembed", "list_models_full",
    ):
        fn = getattr(GeminiProvider, method)
        assert getattr(fn, "__module__", None) == f"{PKG}.provider", method


def test_each_helper_is_defined_in_its_own_module():
    for mod, names in ((
            _convert, CONVERT), (_parse, PARSE), (_models, MODELS),
            (_media, MEDIA)):
        for name in names:
            obj = getattr(mod, name)
            assert obj.__module__ == mod.__name__, f"{name} not defined in {mod.__name__}"


def test_the_removed_module_level_prefix_tables_stay_gone():
    # Capability inference reads data/gemini_models.json via the base-class
    # ladder; translate_gemini_entry reads the shared per-provider singleton.
    for mod in (_convert, _parse, _models, _media):
        for gone in ("_get_ctx_lookup", "_GEMINI_TOOL_USE_PREFIXES",
                     "_GEMINI_THINKING_PREFIXES", "_load_gemini_prefixes"):
            assert not hasattr(mod, gone), (mod.__name__, gone)


def test_provider_py_does_not_redefine_moved_helpers():
    """provider.py references helpers only through a real import (identity
    with the canonical object), never through its own definition."""
    for mod, names in ((
            _convert, CONVERT), (_parse, PARSE), (_models, MODELS),
            (_media, MEDIA)):
        for name in names:
            on_provider = getattr(_provider, name, None)
            assert on_provider is None or on_provider is getattr(mod, name), (
                f"provider.py redefines {name}"
            )


def test_helper_modules_do_not_import_the_provider_module():
    """The helpers are a one-way chain (convert <- parse), never upward."""
    import ast
    import inspect

    for mod in (_convert, _parse, _models, _media):
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, ast.ImportFrom):
                assert node.module != f"{PKG}.provider", mod.__name__
    # The cycle direction: media sits at the bottom of the chain
    # (media -> parse/convert); the face helpers may never import it
    # back (media <- parse would be an import-time cycle).
    for mod in (_parse, _convert, _models):
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, ast.ImportFrom):
                assert node.module != f"{PKG}.media", mod.__name__
    for node in ast.walk(ast.parse(inspect.getsource(_convert))):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in (f"{PKG}.parse", f"{PKG}.models")


def test_the_old_modules_are_gone():
    assert importlib.util.find_spec("llmkit.providers.gemini_internal") is None
    # llmkit.providers.gemini is now a package, not a flat module
    assert hasattr(importlib.import_module(PKG), "__path__")
