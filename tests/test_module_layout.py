"""Module layout tests for the F1 god-module split.

After the split, ``client.py`` keeps the router (``ClientMixin``,
``LLMClient``, ``AsyncLLMClient``, ``_split_model`` / ``parse_model``);
the configuration surface lives in ``client_config.py`` and the retry
machinery lives in ``retry.py``. These tests pin the public surface:
every symbol importable before the split must import from the same
places, and the package-level objects must be the very same objects
as the canonical module-level ones.
"""

from __future__ import annotations

import llmkit
import llmkit.client as _client_mod
import llmkit.client_config as _config_mod
import llmkit.retry as _retry_mod


# --- package-level public surface -------------------------------------


def test_package_public_surface():
    """The client symbols import from the package root.

    The trim list: ClientMixin and RetryContext are NO LONGER
    root exports (implementation details; import from llmkit.client /
    llmkit.retry if needed). LLMKitConfigurationError IS a root export
    (the fail-closed error every caller must catch)."""
    for name in ("AsyncLLMClient", "ClientConfig", "LLMClient",
                 "LLMKitConfigurationError", "parse_model"):
        assert hasattr(llmkit, name), name


def test_package_all_contains_client_symbols():
    for name in (
        "LLMClient",
        "AsyncLLMClient",
        "ClientConfig",
        "LLMKitConfigurationError",
        "parse_model",
    ):
        assert name in llmkit.__all__, f"{name} missing from llmkit.__all__"


def test_package_all_excludes_trimmed_internals():
    """The trim list stays out of the root."""
    for name in (
        "ClientMixin",
        "RetryContext",
        "CAPABILITY_FIELDS",
        "translate_anthropic_entry",
        "translate_ollama_entry",
        "translate_openai_entry",
    ):
        assert name not in llmkit.__all__, f"{name} should not be a root export"


def test_trimmed_internals_still_importable_from_canonical_modules():
    """The trim removes ROOT exports, not the names themselves:
    the canonical modules keep them (the root is a facade, not the
    only door)."""
    from llmkit.client.base import ClientMixin
    from llmkit.model_info import CAPABILITY_FIELDS
    from llmkit.models import translate_openai_entry
    from llmkit.retry import RetryContext

    assert callable(ClientMixin)
    assert callable(translate_openai_entry)
    assert isinstance(CAPABILITY_FIELDS, (list, tuple))
    assert callable(RetryContext)


def test_package_objects_are_canonical():
    """Package-level names are the same objects as their canonical modules."""
    import llmkit.client_config as client_config
    import llmkit.errors as errors

    assert llmkit.LLMClient is _client_mod.LLMClient
    assert llmkit.AsyncLLMClient is _client_mod.AsyncLLMClient
    assert llmkit.parse_model is _client_mod.parse_model
    assert llmkit.ClientConfig is client_config.ClientConfig
    assert llmkit.LLMKitConfigurationError is errors.LLMKitConfigurationError


# --- canonical module homes --------------------------------------------


def test_client_config_module():
    """ClientConfig and its helpers live in llmkit.client_config."""
    from llmkit.client_config import (
        ClientConfig,
        _env_defaults,
    )

    assert ClientConfig is llmkit.ClientConfig
    assert callable(_env_defaults)


def test_retry_module():
    """Retry machinery lives in llmkit.retry."""
    from llmkit.retry import (
        RetryContext,
        _compute_retry_wait,
        _is_retryable,
        _NON_RETRYABLE,
        _jitter_rng,
        _retry_first_chunk_async,
        _retry_first_chunk_sync,
        _retry_loop_async,
        _retry_loop_sync,
    )

    assert isinstance(_jitter_rng, __import__("random").Random)
    assert _NON_RETRYABLE[0] is __import__("llmkit.errors", fromlist=["LLMKitAuthError"]).LLMKitAuthError

    # RetryContext is canonical here, no longer a
    # root re-export.
    for fn in (
        RetryContext,
        _is_retryable,
        _compute_retry_wait,
        _retry_loop_sync,
        _retry_loop_async,
        _retry_first_chunk_sync,
        _retry_first_chunk_async,
    ):
        assert callable(fn)


def test_retry_functions_keep_their_module():
    """The retry loops are defined in llmkit.retry (not client.py)."""
    assert _retry_mod._retry_loop_sync.__module__ == "llmkit.retry"
    assert _retry_mod._is_retryable.__module__ == "llmkit.retry"
    assert _config_mod.ClientConfig.__module__ == "llmkit.client_config"


# --- client.py keeps exactly the router ---------------------------------


def test_client_module_all():
    """client.__all__ lists only the router surface (no ClientConfig/RetryContext)."""
    assert _client_mod.__all__ == [
        "LLMClient",
        "AsyncLLMClient",
        "parse_model",
    ]


def test_client_module_symbols_not_redefined():
    """Moved symbols are not redefined in client.py (no shims).

    ``ClientConfig`` appears on ``client.py`` only because the class
    bodies use it (constructor annotations / ``ClientConfig()`` default)
    -- a real import, not a shim: it must still resolve to the
    canonical object. ``RetryContext`` is not imported by ``llmkit.client``
    at all.
    """
    import llmkit.client.base as _client_base
    assert _client_base.ClientConfig.__module__ == "llmkit.client_config"
    assert not hasattr(_client_mod, "ClientConfig")
    assert _client_mod.parse_model.__module__ == "llmkit.client.base"
    assert not hasattr(_client_mod, "RetryContext")


def test_split_model_stays_in_client():
    """split_model lives in llmkit.client.base; client.parse_model is that same function."""
    from llmkit.client.base import split_model as _split_model

    assert _split_model is _client_mod.parse_model
    assert _split_model.__module__ == "llmkit.client.base"
    assert _split_model("ollama/llama3.2") == ("ollama", "llama3.2")


def test_anthropic_models_api_gap_is_annotation_only():
    """The AnthropicModelsApi MRO gap must stay annotation-only: the gap
    (AnthropicModelsApi -> AnthropicModelsApiHost) may not carry runtime
    bodies -- a body there would shadow the LLMProvider base's real
    helpers, and a super() hop through the gap is only correct while
    the gap stays body-free."""
    from llmkit.providers.anthropic.models_api import (
        AnthropicModelsApi,
        AnthropicModelsApiHost,
    )

    for klass, expected in (
        (AnthropicModelsApiHost, set()),
        (AnthropicModelsApi,
         {"list_models_full", "fetch_model_info", "_fetch_model_info_uncached"}),
    ):
        members = {
            name for name in vars(klass)
            if not (name.startswith("__") and name.endswith("__"))
        }
        assert members == expected, (klass.__name__, sorted(members))


def test_onnx_modality_gaps_are_annotation_only():
    """The onnx modality mixins' host gap must stay annotation-only (the
    same law the anthropic models_api gap holds): a runtime body in a
    host class would shadow the provider's real state and helpers. The
    three host declarations share one home
    (providers/onnx/provider_host.py); ProviderHost itself must stay
    body-free."""
    from llmkit.providers.onnx.embedding_api import OnnxEmbeddingApi
    from llmkit.providers.onnx.synthesis_api import OnnxSynthesisApi
    from llmkit.providers.onnx.transcription_api import OnnxTranscriptionApi
    from llmkit.providers.onnx.provider_host import ProviderHost

    for klass, expected in (
        (ProviderHost, set()),
        (OnnxEmbeddingApi,
         {"embed", "embed_images", "aembed", "aembed_images",
          "_io_contract_for", "_require_modality", "_session_for",
          "_validate_tensor_contract", "_resolve_tokenizer_file"}),
        (OnnxTranscriptionApi,
         {"transcribe", "atranscribe", "_transcriber_for"}),
        (OnnxSynthesisApi, {"speak", "aspeak", "_speaker_for"}),
    ):
        members = {
            name for name in vars(klass)
            if not (name.startswith("__") and name.endswith("__"))
        }
        assert members == expected, (klass.__name__, sorted(members))


def test_ollama_models_api_gap_is_annotation_only():
    """The ollama models-API mixin's host gap must stay annotation-only
    (the same law the onnx + anthropic modality gaps hold): a runtime
    body in the host class would shadow the provider's real state and
    helpers."""
    from llmkit.providers.ollama.models_api import (
        OllamaModelsApi,
        OllamaModelsApiHost,
    )

    for klass, expected in (
        (OllamaModelsApiHost, set()),
        (OllamaModelsApi,
         {"list_models_full", "fetch_model_info",
          "_fetch_show_uncached", "_remember_show", "_cached_show"}),
    ):
        members = {
            name for name in vars(klass)
            if not (name.startswith("__") and name.endswith("__"))
        }
        assert members == expected, (klass.__name__, sorted(members))
