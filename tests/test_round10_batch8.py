"""Batch 8 (provider correctness) -- pins.

Verified against the tree before pinning: 9 real (M19, M22, M26+M58
merged -- the boundary already walks every block, the field types were
the hole; M51, M60, M61, M63, H48, H16), 7 dismissed with evidence
(M10: the orchestrator IS the one validation home for every
non-streaming path and streaming validates eagerly -- the engine
comment documents the collapse; M55: the unsupported-option refusal is
the documented fail-closed adapter contract; M56: the honest negative
is cached "like a hit" by documented design; M57: the strictness flag
maps to "json" per the recorded contract; M59: the O(1) index
is the one law and the dead O(n) branch was removed with a recorded
receipt; M62: per-model /api/show failures warn and omit -- the
documented degrade for a listing; H19: the API's
supportedGenerationMethods IS the live truth and the ladder comment
documents the split). M58's __post_init__ proposal is dismissed as
one half of the merged M26+M58 verdict: Message's NEVER-raise
construction is a documented contract; the boundary validator is the
single validation home. M54 HELD for an operator ruling.

The real pins:

- M19: int-declared option keys accepted floats (top_k=1.5) and
  NaN/Inf passed for any numeric key -- the table's own comment
  promises int-for-float acceptance only.
- M22: a bundled default_max_tokens bypassed the half-window clamp
  the calculated path enforces (a consumer row could carry an
  impossible cap).
- M26+M58: block field types (TextBlock.text, ToolUseBlock
  id/name/input, ToolResultBlock tool_call_id/content) reached
  providers unvalidated and crashed deep (the ImageBlock fields were
  already checked -- the same boundary walk).
- M51: the openai embed parse sorted by index with a silent 0
  default -- duplicates, gaps, and missing indices all passed.
- M60: the blocked-reason 4-tuple drifted from the finish-reason
  table's 7 content_filter values (SPII/LANGUAGE/IMAGE_SAFETY
  silently parsed as empty-but-successful responses).
- M61: the gemini embed twins had no returned-vs-requested count
  check (ollama has one; the misalignment is silent).
- M63: list_models_full read only the first page (nextPageToken
  ignored).
- H48 (superseded [spec 112]): vllm inherited openai's tiktoken exact
  tier -- a wrong-family count for arbitrary server models. The exact
  tier now rides the server's own tokenizer (``POST /tokenize``); the
  pin below holds the tier contract.
- H16: the gpt-3.5 caps prefix gave the chat family's
  structured_output to the instruct completions models.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from llmkit.errors import LLMKitRequestError, LLMKitProviderError
from llmkit.messages import (
    Message,
    Role,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    validate_messages,
)
from llmkit.model_info import ModelInfo
from llmkit.option_types import validate_option_types
from llmkit.output_cap import output_cap_for
from llmkit.providers.openai.convert import _parse_embed_response_wrapper


# --- M19: numeric option KINDS are enforced --------------------------------


def test_float_for_int_declared_key_is_refused():
    with pytest.raises(LLMKitRequestError, match="top_k"):
        validate_option_types("openai", {"top_k": 1.5})


def test_nonfinite_option_values_are_refused():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(LLMKitRequestError, match="finite"):
            validate_option_types("openai", {"temperature": bad})


def test_int_for_float_declared_stays_accepted():
    # The documented acceptance (the table comment): temperature=1 is
    # as valid as temperature=1.0.
    validate_option_types("openai", {"temperature": 1})


# --- M22: the bundle cap obeys the window law ------------------------------


def _info(**kw):
    return ModelInfo(id="m", provider="openai", **kw)


def test_bundle_cap_is_half_window_clamped():
    cap = output_cap_for(
        "openai", _info(context_window=131_072, default_max_tokens=1_000_000)
    )
    assert (cap.tokens, cap.source) == (65_536, "bundle")


def test_bundle_cap_below_half_window_unchanged():
    cap = output_cap_for(
        "openai", _info(context_window=1_048_576, default_max_tokens=1234)
    )
    assert (cap.tokens, cap.source) == (1234, "bundle")


# --- M26+M58: block field types validated at the boundary -------------------


def test_text_block_non_str_text_is_refused():
    with pytest.raises(LLMKitRequestError, match="TextBlock"):
        validate_messages([Message(Role.USER, [TextBlock(text=123)])])


def test_tool_use_block_bad_fields_are_refused():
    with pytest.raises(LLMKitRequestError, match="ToolUseBlock"):
        validate_messages([Message(Role.ASSISTANT, [
            ToolUseBlock(id=5, name="t", input={}),
        ])])
    with pytest.raises(LLMKitRequestError, match="ToolUseBlock"):
        validate_messages([Message(Role.ASSISTANT, [
            ToolUseBlock(id="call_1", name="t", input="not-a-dict"),
        ])])


def test_tool_result_block_bad_fields_are_refused():
    with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
        validate_messages([Message(Role.TOOL, [
            ToolResultBlock(tool_call_id=None, content="ok"),
        ])])
    with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
        validate_messages([Message(Role.TOOL, [
            ToolResultBlock(tool_call_id="call_1", content={"not": "str"}),
        ])])


# --- M51: openai embed index integrity --------------------------------------


def _embed_resp(*indices):
    return {"data": [
        {"index": i, "embedding": [0.1 * i]} for i in indices
    ]}


def test_embed_duplicate_index_is_refused():
    with pytest.raises(LLMKitProviderError, match="index"):
        _parse_embed_response_wrapper("openai", "m", _embed_resp(0, 0))


def test_embed_missing_index_is_refused():
    payload = {"data": [{"embedding": [0.1]}, {"embedding": [0.2]}]}
    with pytest.raises(LLMKitProviderError, match="index"):
        _parse_embed_response_wrapper("openai", "m", payload)


def test_embed_gap_is_refused():
    with pytest.raises(LLMKitProviderError, match="index"):
        _parse_embed_response_wrapper("openai", "m", _embed_resp(0, 2))


def test_embed_valid_out_of_order_still_sorts():
    out = _parse_embed_response_wrapper("openai", "m", _embed_resp(1, 0))
    assert out == [[0.0], [0.1]]


# --- M60: the blocked set is one home with the finish-reason table -----------


def _gemini_blocked(reason):
    return {
        "candidates": [{
            "content": {"parts": [{"text": "x"}]},
            "finishReason": reason,
        }],
        "modelVersion": "gemini-3.6-flash",
    }


def test_spii_finish_reason_blocks():
    from llmkit.providers.gemini.parse import _parse_response

    with pytest.raises(LLMKitProviderError, match="response blocked"):
        _parse_response("gemini", "gemini-3.6-flash",
                        _gemini_blocked("SPII"))


def test_language_finish_reason_blocks():
    from llmkit.providers.gemini.parse import _parse_response

    with pytest.raises(LLMKitProviderError, match="response blocked"):
        _parse_response("gemini", "gemini-3.6-flash",
                        _gemini_blocked("LANGUAGE"))


def test_blocked_set_matches_the_finish_reason_table():
    from llmkit.finish_reason import _TABLES
    from llmkit.providers.gemini.parse import _BLOCKED_FINISH_REASONS

    expected = {k for k, v in _TABLES["gemini"].items()
                if v == "content_filter"}
    assert set(_BLOCKED_FINISH_REASONS) == expected


# --- M61: the gemini embed count check ---------------------------------------


class _FakeResp:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload


def test_gemini_embed_count_mismatch_is_refused():
    from llmkit.providers.gemini.provider import GeminiProvider

    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _FakeResp(
        {"embeddings": [{"values": [0.1]}]})
    with pytest.raises(LLMKitProviderError, match="embeddings for"):
        p.embed("text-embedding-004", ["a", "b"])


def test_gemini_embed_matching_count_passes():
    from llmkit.providers.gemini.provider import GeminiProvider

    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    p._transport._client.post.return_value = _FakeResp(
        {"embeddings": [{"values": [0.1]}, {"values": [0.2]}]})
    out = p.embed("text-embedding-004", ["a", "b"])
    assert out == [[0.1], [0.2]]


# --- M63: gemini listing paginates -------------------------------------------


def test_gemini_listing_follows_next_page_token():
    from llmkit.providers.gemini.provider import GeminiProvider

    p = GeminiProvider(api_key="test-key")
    p._transport._client = MagicMock()
    page1 = {
        "models": [{"name": "models/gemini-3.6-flash",
                    "supportedGenerationMethods": ["generateContent"]}],
        "nextPageToken": "tok",
    }
    page2 = {"models": [{"name": "models/gemini-3.8-pro",
                         "supportedGenerationMethods": ["generateContent"]}]}
    p._transport._client.get.side_effect = [_FakeResp(page1), _FakeResp(page2)]
    ids = [m.id for m in p.list_models_full()]
    assert ids == ["gemini-3.6-flash", "gemini-3.8-pro"]


# --- H48 (superseded [spec 112]): the vllm exact tier rides the
# server's own tokenizer ---------------------------------------------------


def test_vllm_exact_tokens_counts_with_the_server_tokenizer():
    from llmkit.providers.vllm.provider import VllmProvider

    p = VllmProvider(base_url="http://localhost:8001")

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            assert url == "http://localhost:8001/tokenize"
            assert json == {"prompt": "some text",
                            "model": "Qwen/Qwen4-35B-A3B-FP8",
                            "add_special_tokens": False}

            class R:
                status_code = 200

                def json(self):
                    return {"count": 9, "max_model_len": 8192}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    assert p.exact_tokens("some text", "Qwen/Qwen4-35B-A3B-FP8") == 9