"""Provider error and response-face pins: provider status codes map to
typed errors, JSON repair parses dicts and refuses deep nesting while
salvage and transport-wrapped recursion errors ride typed faces,
tool-choice preference rides first-class over options, an absent
think-key profile does not crash, exit exceptions propagate, stripping
returns a new response, the mock complete allowlist refuses
base-exception values, and the model_info reload swaps the whole era."""
from __future__ import annotations

import json

import httpx
import pytest

from llmkit.errors import (
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitQuotaError,
)
from llmkit.messages import Message, Role


def _resp(body: bytes, status: int = 403) -> httpx.Response:
    """A canned provider error response for the dispatch pins."""
    return httpx.Response(
        status_code=status,
        request=httpx.Request("POST", "http://x/"),
        content=body,
    )


# -- the billing classifier runs on 403 the same as on 429 -------------------


class Test403BillingClassification:
    def test_billing_code_403_maps_to_quota(self):
        from llmkit.providers.anthropic.provider import AnthropicProvider

        p = AnthropicProvider(api_key="sk-ant")
        # The real bundled taxonomy carries billing_limit_error /
        # over_limit_error (phrases stay empty -- the code face alone).
        err = p._map_http_error(
            status=403, code="billing_limit_error",
            message="Your account needs attention",
        )
        assert isinstance(err, LLMKitQuotaError)

    def test_plain_403_is_auth(self):
        from llmkit.providers.anthropic.provider import AnthropicProvider

        p = AnthropicProvider(api_key="sk-ant")
        err = p._map_http_error(
            status=403, code=None, message="forbidden",
        )
        assert isinstance(err, LLMKitAuthError)


# -- deeply nested JSON rides the typed error doors --------------------------


class TestRecursionDoors:
    def test_json_repair_parses_dict_refuses_deep_nesting(self):
        import llmkit.json_repair as json_repair

        def _boom(s, *a, **kw):
            raise RecursionError("too deep")

        try:
            saved = json_repair.decode_first_object
            json_repair.decode_first_object = _boom
            assert json_repair._parses_dict("{}") is None
        finally:
            json_repair.decode_first_object = saved
        # The json-repair rungs stay pure: the patch is restored in
        # the finally above; no asyncio face is probed here.

    def test_transport_parse_json_wraps_recursionerror(self, monkeypatch):
        import httpx as httpx_mod
        from llmkit.transport import ProviderTransport

        class _Prov:
            provider_key = "openai"

        def _boom(self):
            raise RecursionError("nested past the budget")

        monkeypatch.setattr(httpx_mod.Response, "json", _boom, raising=False)
        transport = ProviderTransport.__new__(ProviderTransport)
        transport._provider = _Prov()
        resp = httpx.Response(status_code=200, request=httpx.Request(
            "POST", "http://x/"), content=b"{}")
        with pytest.raises(
            LLMKitMalformedResponseError, match="recursion depth",
        ):
            transport.parse_json(resp)

    def test_parse_json_salvage_recursion_rides_typed_error(self):
        from llmkit.json_parse import parse_json

        try:
            saved = json.loads
            json.loads = (
                lambda *a, **kw: (_ for _ in ()).throw(RecursionError("d")))
            with pytest.raises(Exception) as exc_info:
                parse_json("garbage")
            assert "RecursionError" not in type(exc_info.value).__name__
        finally:
            json.loads = saved


# -- the ollama tool_choice pass-through (first-class wins) ------------------


class TestOllamaToolChoicePassThrough:
    def test_options_tool_choice_rides_when_no_first_class(self):
        from llmkit.providers.ollama.payload import _build_chat_payload

        payload = _build_chat_payload(
            "llama3.2", [Message(Role.USER, "hi")], stream=False,
            options={"tool_choice": "required"},
        )
        assert payload["tool_choice"] == "required"
        assert "tool_choice" not in payload.get("options", {})

    def test_first_class_tool_choice_wins_over_options(self):
        from llmkit.providers.ollama.payload import _build_chat_payload

        payload = _build_chat_payload(
            "llama3.2", [Message(Role.USER, "hi")], stream=False,
            options={"tool_choice": "none"}, tool_choice="auto",
        )
        assert payload["tool_choice"] == "auto"
        assert "tool_choice" not in payload.get("options", {})

    def test_profile_without_think_key_does_not_crash(self, monkeypatch):
        from types import SimpleNamespace

        from llmkit.providers.ollama.payload import _build_chat_payload
        # A reasoning profile whose native dict carries no "think"
        # key is a legal "does not drive the field" shape (the
        # bounded read): the read face runs for real -- the resolver
        # is stubbed at its import home (the builder's lazy
        # from-import re-binds at each call) with the think-less
        # profile.
        monkeypatch.setattr(
            "llmkit.reasoning.resolve_reasoning",
            lambda *a, **kw: SimpleNamespace(native={}),
        )
        payload = _build_chat_payload(
            "llama3.2", [Message(Role.USER, "hi")], stream=False,
            reasoning="disable",
        )
        assert "think" not in payload


# -- the CLI error mapper keeps control-flow exits live ----------------------


class TestCliHandleErrorControlFlow:
    def test_systemexit_propagates(self):
        from llmkit.cli_helpers.cli_call import cli_handle_error

        with pytest.raises(SystemExit):
            cli_handle_error(SystemExit(7))

    def test_generatorexit_propagates(self):
        from llmkit.cli_helpers.cli_call import cli_handle_error

        with pytest.raises(GeneratorExit):
            cli_handle_error(GeneratorExit())

    def test_internals_map_to_internal_error(self):
        from llmkit.cli_helpers.cli_call import EXIT_INTERNAL_ERROR, cli_handle_error

        assert cli_handle_error(KeyError("x")) == EXIT_INTERNAL_ERROR


# -- the include_reasoning strip is copy-once --------------------------------


class TestIncludeReasoningStrip:
    def test_strip_returns_a_new_response(self):
        from llmkit.provider import _apply_include_reasoning
        from llmkit.types import ChatResponse

        base = ChatResponse(text="t", reasoning="d")
        kept = _apply_include_reasoning(base, None)
        assert kept is base
        stripped = _apply_include_reasoning(base, False)
        assert stripped is not base
        assert stripped.reasoning is None
        assert base.reasoning == "d"


# -- the sse flush refuses a missing partialjson module ----------------------


def test_flush_tool_call_refuses_none_module():
    from llmkit.providers.anthropic.sse import _flush_tool_call

    block = {"partial_json_buffer": "{\"a\":"}
    with pytest.raises(LLMKitMalformedResponseError, match="partialjson"):
        _flush_tool_call(block, None, "anthropic")


# -- the mock's type allowlist (the BaseException arm is gone) ---------------


def test_mock_complete_allowlist_refuses_base_exception_value():
    import threading

    from llmkit.providers.mock.provider import MockLLMProvider

    p = MockLLMProvider.__new__(MockLLMProvider)
    p._state_lock = threading.Lock()
    p.responses = {"complete": RuntimeError("a scripting mistake")}
    with pytest.raises(LLMKitConfigurationError):
        p._require_supported_complete_value()
    p.responses = {"complete": {"a": 1}}
    p._require_supported_complete_value()


# -- the era-swap contract (one reader-visible era at a time) ----------------


def test_model_info_reload_swaps_the_whole_era():
    from llmkit.model_info import get_lookup, _reset_lookups

    try:
        lookup = get_lookup("anthropic")
        era = lookup._ensure_loaded()
        assert era.cache
        assert lookup._cache is era.cache
        lookup.reload()
        next_era = lookup._ensure_loaded()
        # A reload publishes a fresh immutable record; a reader bound
        # to the old record reads the old era untouched.
        assert next_era is not era
        assert lookup._cache is next_era.cache
        assert era.cache == next_era.cache or set(era.cache) == set(
            next_era.cache)
    finally:
        _reset_lookups()
