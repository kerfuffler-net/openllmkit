"""Pins for the rc63 cure wave: every premise live-probed.

The cap stays capped, the sibling guard stays typed, the
closer-eats-its-opener law stays law, the scheme gate admits only
the schemes a credentialed LLM API uses.
"""
import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitStreamError,
    MAX_ERROR_MESSAGE_CHARS,
)
from llmkit.messages import Message, Role


# -- partial_text is content, not an error message: uncapped ----------------


def test_stream_error_partial_text_is_not_message_capped():
    hostile = "x" * (MAX_ERROR_MESSAGE_CHARS * 3)
    e = LLMKitStreamError("anthropic", None, "stream error", partial_text=hostile)
    assert len(e.partial_text) == MAX_ERROR_MESSAGE_CHARS * 3


# -- the content_block_stop index rides the malformed-slot family -----------


def test_content_block_stop_refuses_bool_and_non_int_index():
    from llmkit.providers.anthropic.sse import _handle_content_block_stop

    with pytest.raises(LLMKitMalformedResponseError, match="malformed slot"):
        _handle_content_block_stop(
            {"index": True}, {}, [], None, "anthropic")
    with pytest.raises(LLMKitMalformedResponseError, match="malformed slot"):
        _handle_content_block_stop(
            {"index": "3"}, {}, [], None, "anthropic")
    # The tolerated faces stay tolerant: a never-opened index and
    # an absent one keep the stream alive.
    r = _handle_content_block_stop({"index": 7}, {}, [], None, "anthropic")
    assert r is not None


# -- a closer only eats its own opener --------------------------------------


def test_fix_close_brackets_matches_closer_to_opener():
    from llmkit.json_repair import _fix_close_brackets

    # Mismatched closers refuse the pop: one stray bracket never
    # desyncs the stack the repair appends from.
    assert _fix_close_brackets("{[}") == "{[}]}"


def test_repair_json_refuses_deep_mismatch_instead_of_guessing():
    from llmkit.json_repair import repair_json

    assert repair_json("{[}") is None


# -- the cleartext guard admits only the schemes an LLM API uses ------------


def test_cleartext_refuses_non_http_schemes():
    from llmkit.security import _refuse_cleartext

    for base_url in ("ftp://api.example.com", "file:///etc/data",
                     "host.example:8001"):
        with pytest.raises(LLMKitConfigurationError, match="scheme"):
            _refuse_cleartext(base_url, "sk-real", allow_insecure_http=False)


def test_cleartext_https_passes_the_scheme_gate():
    from llmkit.security import _refuse_cleartext

    # https is not cleartext: the guard returns before any host
    # work, for loopback and public hosts alike.
    _refuse_cleartext("https://api.example.com", "sk-real",
                      allow_insecure_http=False)
    _refuse_cleartext("https://127.0.0.1:8080", "sk-real",
                      allow_insecure_http=False)


# -- the gemini payload pops BOTH safety-settings spellings -----------------


def test_gemini_payload_pops_both_safety_spellings():
    from llmkit.providers.gemini.convert import _build_chat_payload

    messages = [Message(Role.USER, "hi")]
    both = {"safetySettings": [{"test": 1}], "safety_settings": [{"test": 2}]}
    # Both spellings pop: the snake-case leftover never reaches the
    # unknown-key refusal; camelCase takes precedence.
    payload = _build_chat_payload("gemini/m", messages, options=both)
    assert payload.get("safetySettings") == [{"test": 1}]


# -- a tiny window floors the cap to 1, never to a zero cap -----------------


def test_calc_output_cap_small_window_floors_to_one():
    from llmkit.output_cap import calc_output_cap

    assert calc_output_cap(1) == 1
    assert calc_output_cap(2) >= 1
    assert calc_output_cap(0) is None
    assert calc_output_cap(-5) is None


# -- the ToolChoice factories carry the disable flag ------------------------


def test_tool_choice_factories_take_disable_parallel_tool_use():
    from llmkit.types import ToolChoice

    choice = ToolChoice.auto(disable_parallel_tool_use=True)
    assert choice.mode == "auto"
    assert choice.disable_parallel_tool_use is True
    assert ToolChoice.auto().disable_parallel_tool_use is False
    tool = ToolChoice.tool("x", disable_parallel_tool_use=True)
    assert tool.name == "x"
    assert tool.disable_parallel_tool_use is True


# -- the parse leaf stamps the bundled-row vocabulary face ------------------


def test_bundled_row_source_stamps_vocabulary():
    from llmkit.model_info_parse import SOURCE_BUNDLED_ROW
    from llmkit.model_read import _parse_model_entry

    entry = {"context_window": 128, "source": "prose citation"}
    info = _parse_model_entry("x", "m", entry)
    assert info.source == SOURCE_BUNDLED_ROW
    # The citation prose stays in raw: the field holds the
    # vocabulary alone.
    assert info.raw["source"] == "prose citation"


# -- the bench pricing memo resolves each model id once ---------------------


def test_pricing_of_memoizes_per_model_id():
    from llmkit.cli_bench import _pricing_of

    class _Info:
        pricing = {"unit": 1.0}

    calls: list[tuple[str, str | None]] = []

    class _Client:
        def resolve_model_info(self, bare, provider=None):
            calls.append((bare, provider))
            return _Info()

    client = _Client()
    prices: dict[str, object] = {}
    _pricing_of(client, "openai/m1", prices)
    _pricing_of(client, "openai/m1", prices)
    # The memo keys on the full id: the second ride is free.
    assert len(calls) == 1
    assert prices["openai/m1"] == {"unit": 1.0}
