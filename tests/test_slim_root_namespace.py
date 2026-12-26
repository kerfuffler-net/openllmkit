"""The slim root namespace.

Root keeps the names a newcomer needs (54). The 21 specialist names left root and are imported from their
own modules; there are NO re-exports from root (pre-1.0, no shims).
"""
from __future__ import annotations

import importlib

import pytest

import llmkit

ROOT = {
    # clients and config
    "LLMClient", "AsyncLLMClient", "ClientConfig", "parse_model", "parse_json",
    # response / request types
    "ChatResponse", "StreamChunk", "Tool", "ToolCall", "ToolChoice", "ResponseSchema", "PingResult",
    "TokenUsage", "TranscriptionResult", "SynthesisResult", "MediaBlock",
    # messages
    "Message", "Role", "TextBlock", "ImageBlock", "AudioBlock", "ToolUseBlock", "ToolResultBlock", "ContentBlock",
    # model metadata, token estimation
    "ModelInfo", "TokenEstimate", "estimate_tokens", "estimate_request",
    # capability / env constants
    "COMPLETE_CAPABILITY", "EMBED_CAPABILITY", "LLMKIT_PROVIDER", "LLMKIT_MODEL", "LLMKIT_EMBED_MODEL",
    "LLMKIT_TRANSCRIBE_MODEL", "LLMKIT_SPEAK_MODEL",
    "SPEAK_CAPABILITY", "TRANSCRIBE_CAPABILITY", "IMAGE_GENERATION_CAPABILITY",
    "AUDIO_GENERATION_CAPABILITY",
    # errors
    "LLMKitError", "LLMKitConfigurationError", "LLMKitJsonError", "LLMKitLifecycleError",
    "LLMKitRequestError", "LLMKitRequestTooLargeError", "LLMKitProviderError", "LLMKitAuthError", "LLMKitRateLimitError", "LLMKitQuotaError",
    "LLMKitStreamError", "LLMKitStreamTimeoutError", "LLMKitStreamTextOverflowError", "LLMKitNotSupportedError",
    "LLMKitMalformedResponseError", "LLMKitUnavailableError",
}

MOVED = {
    "llmkit.density": ["bundled_scale", "learned_scale", "record_actual", "reset_learning", "seed_scale", "set_learning"],
    "llmkit.json_repair": ["strip_fence", "decode_first_object", "salvage_object", "repair_json", "diagnose_json"],
    "llmkit.model_info": ["get_lookup", "ModelInfoLookup"],
    "llmkit.model_resolve": ["resolve", "ConsumerModelData"],
    "llmkit.model_info_parse": ["ModelPricing"],
    "llmkit.provider": ["LLMProvider"],
    "llmkit.models": ["render_capabilities"],
    "llmkit.providers": ["list_providers"],
    "llmkit.diagnostics": ["configure_logging", "logger"],
}
MOVED_FLAT = [(m, n) for m, names in MOVED.items() for n in names]


def test_root_is_exactly_the_slim_set():
    assert set(llmkit.__all__) == ROOT
    assert len(llmkit.__all__) == len(set(llmkit.__all__)) == 55


def test_every_root_name_resolves():
    for name in llmkit.__all__:
        assert hasattr(llmkit, name), name


def test_twenty_one_names_moved():
    assert len(MOVED_FLAT) == 21


@pytest.mark.parametrize("module,name", MOVED_FLAT)
def test_moved_name_is_not_importable_from_root(module, name):
    assert name not in llmkit.__all__
    with pytest.raises(ImportError):
        exec(f"from llmkit import {name}", {})


@pytest.mark.parametrize("module,name", MOVED_FLAT)
def test_moved_name_imports_from_its_own_module(module, name):
    assert hasattr(importlib.import_module(module), name)


def test_estimate_request_is_the_density_function():
    from llmkit.density import estimate_request
    assert llmkit.estimate_request is estimate_request
