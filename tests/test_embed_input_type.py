"""embed(input_type=...): asymmetric query/document prefixes (nomic, e5, bge).

Additive: input_type=None is today's behavior byte for byte. A provider that does not declare
supports_embed_input_type refuses a non-None value loudly (never silently dropped).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from llmkit import LLMClient
from llmkit.errors import LLMKitNotSupportedError, LLMKitRequestError
from llmkit.capabilities import ProviderCapabilities
from llmkit.providers.mock import MockLLMProvider


class _Typed(MockLLMProvider):
    # The flag is a field on the declaration object.
    capabilities = ProviderCapabilities(
        trusts_unknown_models=True, supports_embed_input_type=True
    )

    def __init__(self):
        super().__init__()
        self.seen = []

    def embed(self, model, texts, *, input_type=None):
        self.seen.append(input_type)
        return [[1.0, 0.0] for _ in texts]

    async def aembed(self, model, texts, *, input_type=None):
        self.seen.append(input_type)
        return [[1.0, 0.0] for _ in texts]


def _client(p):
    c = LLMClient(default_provider="mock")
    c.swap_provider("mock", p)
    return c


def test_default_is_unchanged_and_passes_nothing():
    p = _Typed()
    _client(p).embed(["a"], model="mock/m")
    assert p.seen == [None]


def test_input_type_reaches_the_provider():
    p = _Typed()
    _client(p).embed(["a"], model="mock/m", input_type="query")
    assert p.seen == ["query"]


def test_async_twin_routes_too():
    p = _Typed()
    asyncio.run(_aclient(p).aembed(["a"], model="mock/m", input_type="document"))
    assert p.seen == ["document"]


def _aclient(p):
    from llmkit import AsyncLLMClient
    c = AsyncLLMClient(default_provider="mock")
    c.swap_provider("mock", p)
    return c


def test_unsupported_provider_refuses_loudly():
    with pytest.raises(LLMKitNotSupportedError):
        _client(MockLLMProvider()).embed(["a"], model="mock/m", input_type="query")


def test_unknown_input_type_is_refused():
    with pytest.raises(LLMKitRequestError):
        _client(_Typed()).embed(["a"], model="mock/m", input_type="bogus")


def test_prefix_helper_resolves_and_refuses():
    from llmkit.providers.onnx.embed_io import resolve_input_prefix
    params = {"special_token": "", "query_prefix": "q: ", "document_prefix": "d: "}
    assert resolve_input_prefix(params, None) == ""
    assert resolve_input_prefix(params, "query") == "q: "
    assert resolve_input_prefix(params, "document") == "d: "
    with pytest.raises(LLMKitNotSupportedError):
        resolve_input_prefix({"special_token": ""}, "query")


def test_nomic_declares_its_prefixes():
    d = json.loads((Path(__file__).parent.parent / "src/llmkit/data/onnx_models.json").read_text())
    p = d["models"]["nomic-embed-text-v1.5"]["io"]["input"]["params"]
    assert p["query_prefix"] == "search_query: "
    assert p["document_prefix"] == "search_document: "
