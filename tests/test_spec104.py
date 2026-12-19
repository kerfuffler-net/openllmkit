"""Tests for spec 104: general-purpose provider features (seed, stop, extended usage)."""

import pytest
from unittest.mock import MagicMock

from llmkit import Message, Role, LLMClient
from llmkit.types import TokenUsage
from llmkit.providers.mock import MockLLMProvider


# -- Helpers -----------------------------------------------------------------

def _mock_response(status: int, body: dict) -> "MagicMock":
    """Build a mock httpx.Response."""
    import httpx
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status
    resp.json.return_value = body
    resp.text = str(body)
    return resp


# -- Extended usage tests ----------------------------------------------------

class TestExtendedUsage:
    """Spec 104: extended usage fields in ChatResponse.usage."""

    def test_anthropic_usage_has_cached_tokens(self):
        """Anthropic response usage includes cache fields."""
        from llmkit.providers.anthropic.convert import _anthropic_response_to_chat

        data = {
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 2,
            },
        }
        resp = _anthropic_response_to_chat("anthropic", "claude-sonnet-4-5", data)
        # Spec 111's usage fold: input_tokens is the
        # package TOTAL (fresh + cache_read + cache_creation), matching
        # OpenAI/Ollama semantics -- Anthropic reports the fresh delta
        # only on cached calls, which blinded meters + window checks.
        assert resp.usage["input_tokens"] == 15  # 10 fresh + 3 read + 2 create
        assert resp.usage["output_tokens"] == 5
        assert resp.usage["cached_input_tokens"] == 3
        assert resp.usage["cache_creation_input_tokens"] == 2
        assert resp.usage["reasoning_tokens"] is None

    def test_openai_usage_has_reasoning_tokens(self):
        """OpenAI o-series response usage includes reasoning_tokens."""
        from llmkit.providers.openai.convert import _openai_response_to_chat

        data = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        }
        resp = _openai_response_to_chat("openai", "o3-mini", data)
        assert resp.usage["input_tokens"] == 100
        assert resp.usage["output_tokens"] == 50
        assert resp.usage["reasoning_tokens"] == 20
        assert resp.usage["cached_input_tokens"] is None
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_gemini_usage_folds_thoughts_into_reasoning_tokens(self):
        """D1: Gemini output_tokens = candidates + thoughts; reasoning_tokens = thoughts."""
        from llmkit.providers.gemini.parse import _parse_response as _parse_gemini_response

        data = {
            "candidates": [{
                "content": {"parts": [{"text": "hello"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": 15,
                "candidatesTokenCount": 8,
                "thoughtsTokenCount": 12,
            },
        }
        resp = _parse_gemini_response("gemini", "gemini-2.5-flash", data)
        assert resp.usage["input_tokens"] == 15
        assert resp.usage["output_tokens"] == 20
        assert resp.usage["reasoning_tokens"] == 12
        assert resp.usage["cached_input_tokens"] is None
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_ollama_usage_no_extended_fields(self):
        """Ollama usage has None for all extended keys."""
        from llmkit.providers.ollama.convert import _ollama_response_to_chat

        data = {
            "message": {"content": "hi"},
            "done": True,
            "prompt_eval_count": 5,
            "eval_count": 2,
        }
        resp = _ollama_response_to_chat("ollama", "llama3", data)
        assert resp.usage["input_tokens"] == 5
        assert resp.usage["output_tokens"] == 2
        assert resp.usage["reasoning_tokens"] is None
        assert resp.usage["cached_input_tokens"] is None
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_mock_usage_no_extended_fields(self, mock_config):
        """Mock provider returns None for all extended fields."""
        provider = MockLLMProvider()
        provider.responses["complete"] = {
            "_mock_chat_response": True,
            "text": "hello",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        resp = client.complete([Message(Role.USER, "hi")])
        assert resp.usage["input_tokens"] == 10
        assert resp.usage["output_tokens"] == 5
        assert resp.usage["reasoning_tokens"] is None
        assert resp.usage["cached_input_tokens"] is None
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_token_usage_accumulates_extended(self):
        """TokenUsage accumulates extended fields across calls."""
        usage = TokenUsage()
        usage = usage.accumulated("o3-mini", {
            "input_tokens": 100,
            "output_tokens": 50,
            "reasoning_tokens": 20,
            "cached_input_tokens": None,
            "cache_creation_input_tokens": None,
        }, cost=None)
        usage = usage.accumulated("claude-sonnet-4-5", {
            "input_tokens": 200,
            "output_tokens": 100,
            "reasoning_tokens": None,
            "cached_input_tokens": 50,
            "cache_creation_input_tokens": 10,
        }, cost=None)
        assert usage.reasoning_tokens == 20
        assert usage.cached_input_tokens == 50
        assert usage.cache_creation_input_tokens == 10
        assert usage.input_tokens == 300
        assert usage.output_tokens == 150


# -- stop parameter tests ----------------------------------------------------

class TestStopParameter:
    """Spec 104: stop sequences as first-class parameter."""

    def test_stop_in_payload_openai(self):
        """OpenAI payload gets top-level `stop` field."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, stop=["END", "STOP"],
        )
        assert payload["stop"] == ["END", "STOP"]

    def test_stop_in_payload_anthropic(self):
        """Anthropic payload gets `stop_sequences` field."""
        from llmkit.providers.anthropic.convert import _build_chat_payload

        payload = _build_chat_payload(
            "claude-sonnet-4-5", [Message(Role.USER, "hi")],
            stop=["END"],
        )
        assert payload["stop_sequences"] == ["END"]

    def test_stop_in_payload_ollama(self):
        """Ollama payload gets `stop` inside `options`."""
        from llmkit.providers.ollama.payload import _build_chat_payload

        payload = _build_chat_payload(
            "llama3", [Message(Role.USER, "hi")],
            stream=False, stop=["END"],
        )
        assert "options" in payload
        assert payload["options"]["stop"] == ["END"]

    def test_stop_in_payload_gemini(self):
        """Gemini payload gets `stopSequences` in generationConfig."""
        from llmkit.providers.gemini.convert import _build_chat_payload

        payload = _build_chat_payload(
            "gemini-2.5-flash", [Message(Role.USER, "hi")],
            stop=["END"],
        )
        # Gemini nests config under "generationConfig"
        gc = payload.get("generationConfig", payload)
        assert gc["stopSequences"] == ["END"]

    def test_stop_overrides_options(self):
        """First-class stop wins over options['stop']."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False,
            options={"stop": ["OLD"]},
            stop=["NEW"],
        )
        assert payload["stop"] == ["NEW"]

        # The override holds when the twin arrives under options
        # too: both doors land on the same wire key.
        payload2 = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False,
            options={"stop": ["OLD"]},
        )
        assert payload2["stop"] == ["OLD"]

    def test_stop_none_omitted(self):
        """stop=None doesn't add the field to any provider's payload."""
        from llmkit.providers.openai.convert import _build_payload
        from llmkit.providers.anthropic.convert import _build_chat_payload
        from llmkit.providers.ollama.payload import _build_chat_payload as _ollama_build

        p1 = _build_payload("gpt-4o", [Message(Role.USER, "hi")], stream=False)
        assert "stop" not in p1

        p2 = _build_chat_payload("claude-sonnet-4-5", [Message(Role.USER, "hi")])
        assert "stop_sequences" not in p2

        p3 = _ollama_build("llama3", [Message(Role.USER, "hi")], stream=False)
        opts = p3.get("options", {})
        assert "stop" not in opts

    def test_mock_call_record_stop(self, mock_config):
        """Mock stores stop on CallRecord."""
        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        client.complete([Message(Role.USER, "hi")], stop=["END"])
        assert provider.calls[-1].stop == ["END"]

    def test_stop_via_client(self, mock_config):
        """Client.complete() passes stop through to provider."""
        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        client.complete([Message(Role.USER, "hi")], stop=["STOP"])
        assert provider.calls[-1].stop == ["STOP"]


# -- seed parameter tests ----------------------------------------------------

class TestSeedParameter:
    """Spec 104: deterministic sampling as first-class parameter."""

    def test_seed_in_payload_openai(self):
        """OpenAI payload gets top-level `seed` field."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, seed=42,
        )
        assert payload["seed"] == 42

    def test_seed_in_payload_ollama(self):
        """Ollama payload gets `seed` inside `options`."""
        from llmkit.providers.ollama.payload import _build_chat_payload

        payload = _build_chat_payload(
            "llama3", [Message(Role.USER, "hi")],
            stream=False, seed=42,
        )
        assert "options" in payload
        assert payload["options"]["seed"] == 42

    def test_seed_in_payload_gemini(self):
        """Gemini payload gets `seed` in generationConfig."""
        from llmkit.providers.gemini.convert import _build_chat_payload

        payload = _build_chat_payload(
            "gemini-2.5-flash", [Message(Role.USER, "hi")],
            seed=42,
        )
        gc = payload.get("generationConfig", payload)
        assert gc["seed"] == 42

    def test_seed_not_supported_anthropic(self):
        """Anthropic raises LLMKitNotSupportedError for seed."""
        from llmkit.providers.anthropic.convert import _build_chat_payload
        from llmkit.errors import LLMKitNotSupportedError

        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            _build_chat_payload(
                "claude-sonnet-4-5", [Message(Role.USER, "hi")],
                seed=42,
            )
        assert "anthropic" in str(exc_info.value).lower()
        assert "seed" in str(exc_info.value).lower() or "deterministic" in str(exc_info.value).lower()

    def test_seed_overrides_options(self):
        """First-class seed wins over options['seed']."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False,
            options={"seed": 99},
            seed=42,
        )
        assert payload["seed"] == 42

    def test_seed_none_omitted(self):
        """seed=None doesn't add the field to any provider's payload."""
        from llmkit.providers.openai.convert import _build_payload
        from llmkit.providers.ollama.payload import _build_chat_payload as _ollama_build
        from llmkit.providers.anthropic.convert import _build_chat_payload

        p1 = _build_payload("gpt-4o", [Message(Role.USER, "hi")], stream=False)
        assert "seed" not in p1

        p2 = _ollama_build("llama3", [Message(Role.USER, "hi")], stream=False)
        opts = p2.get("options", {})
        assert "seed" not in opts

        # Anthropic should NOT raise when seed is None
        p3 = _build_chat_payload("claude-sonnet-4-5", [Message(Role.USER, "hi")])
        assert "seed" not in p3

    def test_mock_call_record_seed(self, mock_config):
        """Mock stores seed on CallRecord."""
        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        client.complete([Message(Role.USER, "hi")], seed=42)
        assert provider.calls[-1].seed == 42

    def test_seed_via_client(self, mock_config):
        """Client.complete() passes seed through to provider."""
        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        client.complete([Message(Role.USER, "hi")], seed=42)
        assert provider.calls[-1].seed == 42

    def test_seed_and_stop_together(self):
        """seed and stop work together."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, seed=42, stop=["END"],
        )
        assert payload["seed"] == 42
        assert payload["stop"] == ["END"]


def test_mock_canned_chat_response_round_trips_typed_faces(mock_config):
    """A canned ChatResponse keeps its reasoning/stop_details faces
    across the mock's serialize/parse round-trip, and a plain canned
    dict keeps the honest-None defaults; the mock stands in for real
    providers either way."""
    from llmkit.types import ChatResponse, ReasoningInfo

    canned = ChatResponse(
        text="final",
        reasoning="the quiet part",
        reasoning_info=ReasoningInfo(
            requested="max", native={"type": "enabled"}, exact=True,
            rung="bundled-exact", tokens=7),
        stop_details={"type": "refusal", "category": "safety",
                      "explanation": "no"},
    )
    provider = MockLLMProvider()
    provider.responses["complete"] = canned
    client = LLMClient(config=mock_config)
    client.swap_provider("mock", provider)
    resp = client.complete([Message(Role.USER, "hi")])
    assert resp.text == "final"
    assert resp.reasoning == "the quiet part"
    assert resp.reasoning_info is not None
    assert resp.reasoning_info == canned.reasoning_info
    assert resp.stop_details == {"type": "refusal", "category": "safety",
                                 "explanation": "no"}

    provider.responses["complete"] = {"_mock_chat_response": True,
                                      "text": "plain"}
    resp2 = client.complete([Message(Role.USER, "hi")])
    assert resp2.text == "plain"
    assert resp2.reasoning is None
    assert resp2.reasoning_info is None
    assert resp2.stop_details is None


def test_mock_marker_less_dict_round_trips_typed_faces(mock_config):
    """A marker-less canned dict passes through the dict branch: the
    typed faces ride it too (the dict branch stands in for real
    providers the same way the canonical ChatResponse branch does)."""
    from llmkit.types import ReasoningInfo

    provider = MockLLMProvider()
    provider.responses["complete"] = {
        "text": "from dict",
        "reasoning": "dict reasoning",
        "reasoning_info": {
            "requested": "on", "native": {}, "exact": False,
            "rung": "guess", "tokens": None,
        },
        "stop_details": {"type": "refusal", "explanation": "x"},
    }
    client = LLMClient(config=mock_config)
    client.swap_provider("mock", provider)
    resp = client.complete([Message(Role.USER, "hi")])
    assert resp.text == "from dict"
    assert resp.reasoning == "dict reasoning"
    assert resp.reasoning_info == ReasoningInfo(
        requested="on", native={}, exact=False,
        rung="guess", tokens=None)
    assert resp.stop_details == {"type": "refusal", "explanation": "x"}
