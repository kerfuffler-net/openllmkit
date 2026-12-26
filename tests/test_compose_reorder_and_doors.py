"""Cure pins: every contract's cure landed, exercised against the live
code. Cheap, self-contained; no optional-dependency faces."""

import asyncio

import httpx
import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRequestError,
)


# -- TokenUsage.accumulated: the extended usage fields --------------------

def test_usage_extended_fields_int_law():
    from llmkit.types import TokenUsage
    tu = TokenUsage()
    for bad in ({"reasoning_tokens": "100"},
                {"cached_input_tokens": True},
                {"cache_creation_input_tokens": 1.5}):
        with pytest.raises(LLMKitRequestError):
            tu.accumulated("m", bad, None)
    out = tu.accumulated("m", {"reasoning_tokens": 3,
                               "cached_input_tokens": 4,
                               "cache_creation_input_tokens": 5}, 0.5)
    assert out.reasoning_tokens == 3
    assert out.cached_input_tokens == 4
    assert out.cache_creation_input_tokens == 5
    assert out.by_model["m"] == (0, 0, 0.5)


# -- onnx transcribe: the non-iterable audio door -------------------------

def test_transcribe_noniterable_audio_typed(monkeypatch):
    from llmkit.providers.onnx.provider import OnnxProvider
    monkeypatch.setattr(
        OnnxProvider, "_transcriber_for", lambda self, model: None)
    probe = object.__new__(OnnxProvider)
    with pytest.raises(LLMKitRequestError, match="must be bytes or a batch"):
        probe.transcribe("whatever-model", 7)


# -- ollama /api/show: the transport wrap stays single --------------------

def test_ollama_show_transport_error_wraps_once(monkeypatch):
    from llmkit.providers.ollama.provider import OllamaProvider
    probe = object.__new__(OllamaProvider)
    probe.provider_key = "ollama"
    probe.base_url = "http://127.0.0.1:11434"

    class BoomTransport:
        def post(self, *a, **k):
            raise httpx.ReadTimeout("mid-call fault")

    probe._transport = BoomTransport()
    monkeypatch.setattr(OllamaProvider, "_headers", lambda self: {})
    with pytest.raises(LLMKitProviderError, match="api/show failed"):
        probe._fetch_show_uncached("model-x")


# -- compose: the tagged-id family tier precedes the base tag ------------

_FAM_KW = dict(id="base3.8:27b-mtp", provider="openai",
               source="bundled-family", context_window=96000)
_BASE_KW = dict(id="base3.8", provider="openai",
                source="bundled-exact", context_window=128000)


def _stub_lookup(monkeypatch, class_name="StubLookup"):
    """Install a StubLookup in model_resolve so compose()'s
    get_lookup() call hands back the stub."""
    from llmkit import model_resolve as mr
    from llmkit.model_info_parse import ModelInfo

    class StubLookup:
        def exact_row(self, mid):
            return None

        def family_lookup(self, mid):
            return ModelInfo(**dict(_FAM_KW))

        def defaults(self):
            return {}

        def family_capabilities(self, mid):
            return None

        @property
        def raw(self):
            return {}

    monkeypatch.setattr(mr, "get_lookup", lambda provider, **kwargs: StubLookup())
    return mr


def test_compose_tagged_family_row_precedes_base_tag(monkeypatch):
    from llmkit import model_resolve as mr
    from llmkit.model_info_parse import ModelInfo
    base = ModelInfo(id="base3.8", provider="openai",
                     source="bundled-exact", context_window=128000)
    fam = ModelInfo(id="base3.8:27b-mtp", provider="openai",
                    source="bundled-family", context_window=96000)

    class StubLookup:
        def exact_row(self, mid):
            return base if mid == "base3.8" else None

        def family_lookup(self, mid):
            return fam

        def defaults(self):
            return {}

        def family_capabilities(self, mid):
            return None

    monkeypatch.setattr(mr, "get_lookup", lambda provider, **kwargs: StubLookup())
    row = mr.compose("openai", "base3.8:27b-tagged")
    # The family tier runs FIRST: the longer-boundary prefix wins the
    # scalar merge; the base-key row supplies only what the family
    # row leaves undeclared.
    assert row.context_window == 96000


def test_compose_capability_ladder_reads_family_first(monkeypatch):
    from llmkit import model_resolve as mr
    from llmkit.model_info_parse import ModelInfo
    base = ModelInfo(
        id="base3.8", provider="openai", source="bundled-exact",
        raw={"capabilities": {"thinking": True}})
    seen = []

    class CapLookup:
        def exact_row(self, mid):
            seen.append("exact")
            return base if mid == "base3.8" else None

        def family_lookup(self, mid):
            return None

        def defaults(self):
            return {"tool_use": False}

        def family_capabilities(self, mid):
            seen.append("family_caps")
            return ({"tool_use": True}, False)

    monkeypatch.setattr(mr, "get_lookup", lambda provider, **kwargs: CapLookup())
    row = mr.compose("openai", "base3.8:27b-tagged")
    assert row.capabilities.get("tool_use") is True
    assert seen[-1] == "family_caps"  # the family tier consulted


# -- messages: the ToolUseBlock dict/string-key law ----------------------

def test_tooluse_input_string_keys_enforced():
    from llmkit.messages import Message, Role, ToolUseBlock
    from llmkit.messages import validate_messages
    msg = Message(Role.ASSISTANT, [ToolUseBlock(
        id="c1", name="f", input={1: "x"})])
    with pytest.raises(LLMKitRequestError, match="string keys"):
        validate_messages([msg])


def test_tooluse_provider_data_dict_first_then_keys():
    from llmkit.messages import Message, Role, ToolUseBlock, validate_messages
    m1 = Message(Role.ASSISTANT, [ToolUseBlock(
        id="c1", name="f", input={}, provider_data=[1, 2])])
    with pytest.raises(LLMKitRequestError, match="dict or None"):
        validate_messages([m1])
    m2 = Message(Role.ASSISTANT, [ToolUseBlock(
        id="c1", name="f", input={}, provider_data={97: 1})])
    with pytest.raises(LLMKitRequestError, match="string keys"):
        validate_messages([m2])


# -- client_engine doors: speak + embed_images ---------------------------

class _FakeProvider:
    provider_key = "mock"


class _FakeClient:
    def __init__(self):
        self._provider = _FakeProvider()

    def _resolve(self, model, capability):  # door probe, engine level
        return (_FakeProvider(), "m")


def test_speak_text_str_typed():
    from llmkit.client_engine import _SpeakOp, _execute_speak_sync
    with pytest.raises(LLMKitRequestError, match="non-empty string"):
        _execute_speak_sync(_FakeClient(), _SpeakOp(model="m", text=123))


def test_speak_text_empty_typed():
    from llmkit.client_engine import _SpeakOp, _execute_speak_sync
    with pytest.raises(LLMKitRequestError, match="non-empty string"):
        _execute_speak_sync(_FakeClient(), _SpeakOp(model="m", text=""))


def test_embed_images_list_of_bytes_typed():
    from llmkit.client_engine import _EmbedImagesOp, _execute_embed_images_sync
    with pytest.raises(LLMKitRequestError, match="list of bytes"):
        _execute_embed_images_sync(_FakeClient(), _EmbedImagesOp(
            model="m", images=[b"a", "b"]))
    with pytest.raises(LLMKitRequestError, match="list of bytes"):
        _execute_embed_images_sync(_FakeClient(), _EmbedImagesOp(
            model="m", images=None))


def test_embed_async_door_order_matches_sync():
    from llmkit.client_engine import _EmbedOp, _execute_embed_async
    with pytest.raises(LLMKitRequestError, match="list of strings"):
        asyncio.run(_execute_embed_async(
            _FakeClient(), _EmbedOp(model="m", texts=None)))


# -- density: the estimate doors -----------------------------------------

def test_estimate_request_tools_shape_typed():
    from llmkit.density import estimate_request
    with pytest.raises(LLMKitRequestError):
        estimate_request("hi", tools="tool-string")


def test_estimate_request_nonserializable_typed():
    from llmkit.density import estimate_request
    from llmkit.messages import Message, Role
    with pytest.raises(LLMKitRequestError, match="serializable"):
        estimate_request(
            [Message(Role.USER, "hi")],
            format_schema={"x": {1, 2}})


# -- openai convert: the finish-reason attribution -----------------------

def test_finish_reason_names_the_calling_provider():
    from llmkit.providers.openai.convert import _openai_response_to_chat
    with pytest.raises(LLMKitProviderError, match="unknown vllm"):
        _openai_response_to_chat(
            "vllm", "m",
            {"choices": [{"finish_reason": "definitely-not-a-word"}]})


# -- reasoning: the native payload's dict law ----------------------------

def _patch_block(monkeypatch, block):
    import llmkit.reasoning as rs
    import llmkit.model_resolve as mr
    monkeypatch.setattr(mr, "reasoning_block", lambda provider: block)
    return rs


def test_reasoning_string_native_refused(monkeypatch):
    rs = _patch_block(monkeypatch, {
        "profiles": {"default": {
            "off": {"native": "some_string", "exact": True}}},
        "default_profile": "default"})
    with pytest.raises(LLMKitConfigurationError, match="must produce a dict"):
        rs.resolve_reasoning("mock", "mock/m", "off")


def test_reasoning_effort_template_result_refused(monkeypatch):
    rs = _patch_block(monkeypatch, {
        "profiles": {"default": {"levels": ["high"]}},
        "default_profile": "default",
        "effort_template": "not-a-dict"})
    with pytest.raises(LLMKitConfigurationError, match="must produce a dict"):
        rs.resolve_reasoning("mock", "mock/m", {"effort": "high"})


def test_reasoning_budget_template_result_refused(monkeypatch):
    rs = _patch_block(monkeypatch, {
        "profiles": {"default": {"budget": True}},
        "default_profile": "default",
        "budget_template": "nope"})
    with pytest.raises(LLMKitConfigurationError, match="must produce a dict"):
        rs.resolve_reasoning("mock", "mock/m", {"budget_tokens": 512})


# -- repl: the guard-failure rollback ------------------------------------

def test_repl_guard_failure_pops_queued_user_message(monkeypatch):
    import llmkit.cli_helpers.repl as repl

    class StubState:
        model = "mock/m"
        stream = False
        debug = False
        client = None
        format_schema = None

        def __init__(self):
            self.history = ["queued-user"]

    monkeypatch.setattr(repl, "build_options", lambda s: None)

    def boom(*a, **k):
        raise LLMKitConfigurationError("bad model data")

    monkeypatch.setattr(repl, "guard_sampling_params", boom)
    state = StubState()
    repl.do_user_turn(state, 3, 0.0)
    assert state.history == []


# -- slash /max-tokens: the positive-integer guard -----------------------

def test_max_tokens_refuses_nonpositive():
    from llmkit.cli_state import ReplState
    import llmkit.cli_slash._config as cfg
    s = ReplState(
        history=[], image_queue=[], model=None, show_usage=False,
        show_timing=False, temperature=1.0, max_tokens=None,
        stream=False)
    out = cfg._cmd_max_tokens(s, "0")
    assert any("positive" in m for m in out.messages)
    out = cfg._cmd_max_tokens(s, "-3")
    assert any("positive" in m for m in out.messages)
    assert s.max_tokens is None
    out = cfg._cmd_max_tokens(s, "2048")
    assert s.max_tokens == 2048


# -- schema_utils: the profile-free pattern scan -------------------------

def test_validate_pattern_scan_still_fires():
    from llmkit.schema_utils import _validate_pattern
    with pytest.raises(LLMKitRequestError):
        _validate_pattern("(?=x)", "$")


# -- compose: the live api_caps vocabulary gate ---------------------------

def test_live_api_caps_refuses_unknown_vocabulary_word():
    import pytest
    from llmkit import model_resolve as mr
    from llmkit.errors import LLMKitConfigurationError
    from llmkit.model_info import get_lookup
    from llmkit.model_info_parse import ModelInfo

    mid = next(iter(get_lookup("openai").iter_models())).id
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={"telepathy": True}, api_caps_exhaustive=False)
    with pytest.raises(LLMKitConfigurationError, match="invalid entries"):
        mr.compose("openai", mid, live)


def test_live_api_caps_refuses_non_bool_value():
    import pytest
    from llmkit import model_resolve as mr
    from llmkit.errors import LLMKitConfigurationError
    from llmkit.model_info import get_lookup
    from llmkit.model_info_parse import ModelInfo

    mid = next(iter(get_lookup("openai").iter_models())).id
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={"vision": "yes"}, api_caps_exhaustive=False)
    with pytest.raises(LLMKitConfigurationError, match="invalid entries"):
        mr.compose("openai", mid, live)
