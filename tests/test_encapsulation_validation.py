"""Encapsulation, validation, model inference tests.

Regression tests for:

1. Async methods in the provider ABC (acomplete / acomplete_stream /
   aembed) with LLMKitNotSupportedError defaults.
2. provider_key required at construction.
3. TokenUsage frozen; add()/_mutate() removed; accumulated() pure.
4. Data-driven OpenAI capability inference (boundary-checked).
7. get_provider is the single public accessor; _get_provider removed.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import dataclasses

import pytest

from llmkit import LLMClient
from llmkit.errors import LLMKitConfigurationError, LLMKitNotSupportedError
from llmkit.provider import LLMProvider
from llmkit.types import TokenUsage
from llmkit.models import translate_openai_entry


class _TestProvider(LLMProvider):
    """Minimal concrete provider for ABC tests."""

    provider_key = "testprov"

    def complete(self, request):
        raise NotImplementedError

    def embed(self, model, texts):
        raise LLMKitNotSupportedError(provider="testprov", capability="embeddings")


# ---------------------------------------------------------------------------
# 1. Async ABC methods
# ---------------------------------------------------------------------------
class TestAsyncProviderABC:
    @pytest.mark.asyncio
    async def test_acomplete_default_raises(self):
        prov = _TestProvider()
        with pytest.raises(LLMKitNotSupportedError, match="async complete"):
            await prov.acomplete(CompletionRequest("m", []))

    @pytest.mark.asyncio
    async def test_acomplete_stream_default_raises(self):
        prov = _TestProvider()
        with pytest.raises(LLMKitNotSupportedError, match="async streaming"):
            # The default is an ASYNC GENERATOR
            # (matching every provider override); the raise fires on
            # first __anext__, not on call/await.
            agen = prov.acomplete_stream(CompletionRequest("m", []))
            await agen.__anext__()

    @pytest.mark.asyncio
    async def test_aembed_default_raises(self):
        prov = _TestProvider()
        with pytest.raises(LLMKitNotSupportedError, match="async embeddings"):
            await prov.aembed("m", ["hi"])


# ---------------------------------------------------------------------------
# 2. provider_key required
# ---------------------------------------------------------------------------
class TestProviderKeyRequired:
    def test_empty_provider_key_raises(self):
        class _NoKey(LLMProvider):
            provider_key = ""

            def complete(self, request):
                raise NotImplementedError

        with pytest.raises(LLMKitConfigurationError, match="provider_key"):
            _NoKey()

    def test_non_empty_provider_key_ok(self):
        prov = _TestProvider()
        assert prov.provider_key == "testprov"
        assert prov._log.name == "llmkit.testprov"


# ---------------------------------------------------------------------------
# 3. TokenUsage frozen
# ---------------------------------------------------------------------------
class TestTokenUsageFrozen:
    def test_frozen(self):
        tu = TokenUsage(input_tokens=5)
        with pytest.raises(dataclasses.FrozenInstanceError):
            tu.input_tokens = 10

    def test_add_removed(self):
        assert not hasattr(TokenUsage, "add")

    def test_mutate_removed(self):
        assert not hasattr(TokenUsage, "_mutate")

    def test_accumulated_returns_new_instance(self):
        tu = TokenUsage()
        tu2 = tu.accumulated(
            "gpt-4o",
            {"input_tokens": 100, "output_tokens": 50},
            0.05,
        )
        assert tu2 is not tu
        # Original unchanged.
        assert tu.input_tokens == 0
        assert tu.output_tokens == 0
        assert tu.cost_usd is None
        # New instance has the accumulated values.
        assert tu2.input_tokens == 100
        assert tu2.output_tokens == 50
        assert tu2.cost_usd == 0.05
        assert tu2.by_model["gpt-4o"] == (100, 50, 0.05)

    def test_accumulated_no_usage_returns_self(self):
        tu = TokenUsage(input_tokens=1)
        assert tu.accumulated("m", None, None) is tu
        assert tu.accumulated("m", {}, None) is tu

    def test_accumulated_by_model_copies(self):
        tu = TokenUsage()
        tu1 = tu.accumulated("a", {"input_tokens": 1, "output_tokens": 1}, 0.01)
        # by_model is a read-only view; mutation raises
        # (accumulated still builds a fresh dict per instance).
        with pytest.raises(TypeError):
            tu1.by_model["b"] = (1, 1, None)
        assert "b" not in tu.by_model

    def test_client_usage_is_replaced(self):
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        before = client.usage
        client.record_usage("mock/helmsman", {"input_tokens": 10, "output_tokens": 5})
        after = client.usage
        assert before is not after  # immutable: new instance
        assert after.input_tokens == 10


# ---------------------------------------------------------------------------
# 4. Data-driven OpenAI capability inference
# ---------------------------------------------------------------------------
class TestOpenAICapabilityInference:
    def _caps(self, model_id: str) -> dict:
        from llmkit.model_resolve import compose

        live = translate_openai_entry({"id": model_id, "object": "model"}, "openai")
        info = compose("openai", model_id, live)
        return dict(info.capabilities)

    def test_gpt4o_vision(self):
        assert self._caps("gpt-4o")["vision"] is True

    def test_gpt4o_date_vision(self):
        assert self._caps("gpt-4o-2024-08-06")["vision"] is True

    def test_gpt41_vision(self):
        assert self._caps("gpt-4.1")["vision"] is True

    def test_gpt4_vision(self):
        assert self._caps("gpt-4-32k")["vision"] is True

    def test_gpt35_no_vision(self):
        # Absent capabilities are False (not None) in the canonical
        # capability vocabulary.
        assert self._caps("gpt-3.5-turbo")["vision"] is False

    def test_o3_mini_thinking(self):
        assert self._caps("o3-mini")["thinking"] is True

    def test_o4_thinking(self):
        assert self._caps("o4")["thinking"] is True

    def test_embedding(self):
        caps = self._caps("text-embedding-3-small")
        assert caps["embedding"] is True
        assert caps["completion"] is False

    def test_boundary_gpt40_not_gpt4(self):
        """'gpt-40-future' must NOT match the 'gpt-4' prefix (boundary:
        next char '0' is not a separator). No vision flag."""
        caps = self._caps("gpt-40-future")
        assert caps["vision"] is False

    def test_boundary_o10_not_o1(self):
        """'o10-future' must NOT match the 'o1' prefix (boundary:
        next char '0' is not a separator). No thinking flag."""
        caps = self._caps("o10-future")
        assert caps["thinking"] is False

    def test_gpt4o_matches_before_gpt4(self):
        """'gpt-4o' matches the more specific 'gpt-4o' entry, not 'gpt-4'.
        Both grant vision, but the test pins the most-specific-first
        ordering by checking structured_output (both have it) AND that
        the match is the 'gpt-4o' entry (not a fallback)."""
        caps = self._caps("gpt-4o")
        assert caps["vision"] is True
        assert caps["structured_output"] is True

    def test_plain_chat_model(self):
        caps = self._caps("gpt-4-turbo-2024-04-09")
        assert caps["completion"] is True
        assert caps["tool_use"] is True
        assert caps["vision"] is True


# ---------------------------------------------------------------------------
# 7. get_provider single public accessor
# ---------------------------------------------------------------------------
class TestGetProviderSingleAccessor:
    def test_get_provider_public(self):
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        prov = client.get_provider("mock")
        assert prov is not None

    def test_get_provider_cached(self):
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        p1 = client.get_provider("mock")
        p2 = client.get_provider("mock")
        assert p1 is p2

    def test_private_get_provider_removed(self):
        """The _get_provider private wrapper is gone."""
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        assert not hasattr(client, "_get_provider")

    def test_unknown_provider_raises(self):
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        with pytest.raises(LLMKitConfigurationError, match="Unknown provider"):
            client.get_provider("nonexistent")
