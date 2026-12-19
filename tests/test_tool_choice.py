"""Tests for the ToolChoice dataclass and per-provider translation."""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitRequestError
from llmkit.types import Tool, ToolChoice
from llmkit.providers.anthropic.convert import _tool_choice_to_anthropic
from llmkit.providers.openai.convert import _tool_choice_to_openai
from llmkit.providers.ollama.payload import _build_chat_payload
from llmkit.messages import Message, Role, TextBlock


class TestToolChoice:
    """The ToolChoice dataclass factory methods."""

    def test_auto(self):
        c = ToolChoice.auto()
        assert c.mode == "auto"
        assert c.name is None

    def test_none(self):
        c = ToolChoice.none()
        assert c.mode == "none"
        assert c.name is None

    def test_required(self):
        c = ToolChoice.required()
        assert c.mode == "required"
        assert c.name is None

    def test_tool(self):
        c = ToolChoice.tool("get_weather")
        assert c.mode == "tool"
        assert c.name == "get_weather"

    def test_equality(self):
        assert ToolChoice.auto() == ToolChoice.auto()
        assert ToolChoice.tool("x") == ToolChoice.tool("x")
        assert ToolChoice.tool("x") != ToolChoice.tool("y")
        assert ToolChoice.auto() != ToolChoice.required()

    def test_repr(self):
        assert "auto" in repr(ToolChoice.auto())
        assert "get_weather" in repr(ToolChoice.tool("get_weather"))

    def test_disable_parallel_tool_use_default(self):
        """disable_parallel_tool_use defaults to False."""
        c = ToolChoice.auto()
        assert c.disable_parallel_tool_use is False

    def test_disable_parallel_tool_use_set(self):
        """disable_parallel_tool_use can be set via constructor."""
        c = ToolChoice(mode="auto", disable_parallel_tool_use=True)
        assert c.disable_parallel_tool_use is True

    # -- mode validation fails loud -------------------
    # A typo'd mode (e.g. "requried") passed construction and
    # fell through every provider's translation switch into the
    # forced-tool branch, silently shipping {"type": "tool",
    # "name": None} to the API.

    def test_invalid_mode_rejected(self):
        with pytest.raises(LLMKitRequestError, match="ToolChoice.mode"):
            ToolChoice(mode="bogus")

    def test_typo_mode_rejected(self):
        with pytest.raises(LLMKitRequestError, match="ToolChoice.mode"):
            ToolChoice(mode="requried")

    def test_tool_mode_without_name_rejected(self):
        with pytest.raises(LLMKitRequestError, match="string tool name"):
            ToolChoice(mode="tool")

    def test_tool_mode_with_name_ok(self):
        c = ToolChoice(mode="tool", name="get_weather")
        assert c.name == "get_weather"

    def test_all_valid_modes_construct(self):
        for mode in ("auto", "none", "required"):
            assert ToolChoice(mode=mode).mode == mode


class TestAnthropicTranslation:
    """Anthropic tool_choice wire shape: always a dict with type field."""

    def test_auto(self):
        assert _tool_choice_to_anthropic(ToolChoice.auto()) == {"type": "auto"}

    def test_none(self):
        assert _tool_choice_to_anthropic(ToolChoice.none()) == {"type": "none"}

    def test_required(self):
        # Anthropic uses "any" for required.
        assert _tool_choice_to_anthropic(ToolChoice.required()) == {"type": "any"}

    def test_specific_tool(self):
        assert _tool_choice_to_anthropic(ToolChoice.tool("get_weather")) == {
            "type": "tool", "name": "get_weather",
        }

    def test_string_auto(self):
        assert _tool_choice_to_anthropic("auto") == {"type": "auto"}

    def test_string_tool_name(self):
        # A bare string is interpreted as a tool name.
        assert _tool_choice_to_anthropic("get_weather") == {
            "type": "tool", "name": "get_weather",
        }

    def test_dict_passthrough(self):
        # Dicts are passed through verbatim (escape hatch).
        custom = {"type": "tool", "name": "x", "extra": "field"}
        assert _tool_choice_to_anthropic(custom) == custom

    def test_invalid_type_raises(self):
        # Per-call input validation.
        with pytest.raises(LLMKitRequestError, match="tool_choice"):
            _tool_choice_to_anthropic(42)

    def test_disable_parallel_tool_use_auto(self):
        """disable_parallel_tool_use=True is added to the wire dict."""
        c = ToolChoice(mode="auto", disable_parallel_tool_use=True)
        assert _tool_choice_to_anthropic(c) == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }

    def test_disable_parallel_tool_use_required(self):
        """disable_parallel_tool_use works with required (any) mode."""
        c = ToolChoice(mode="required", disable_parallel_tool_use=True)
        assert _tool_choice_to_anthropic(c) == {
            "type": "any",
            "disable_parallel_tool_use": True,
        }

    def test_disable_parallel_tool_use_tool(self):
        """disable_parallel_tool_use works with specific tool mode."""
        c = ToolChoice(mode="tool", name="get_weather", disable_parallel_tool_use=True)
        assert _tool_choice_to_anthropic(c) == {
            "type": "tool",
            "name": "get_weather",
            "disable_parallel_tool_use": True,
        }

    def test_disable_parallel_tool_use_false_omitted(self):
        """disable_parallel_tool_use=False does not add the flag."""
        c = ToolChoice(mode="auto", disable_parallel_tool_use=False)
        result = _tool_choice_to_anthropic(c)
        assert "disable_parallel_tool_use" not in result


class TestOpenAITranslation:
    """OpenAI tool_choice: string for the common cases, dict for specific tool."""

    def test_auto(self):
        assert _tool_choice_to_openai(ToolChoice.auto()) == "auto"

    def test_none(self):
        assert _tool_choice_to_openai(ToolChoice.none()) == "none"

    def test_required(self):
        assert _tool_choice_to_openai(ToolChoice.required()) == "required"

    def test_specific_tool(self):
        assert _tool_choice_to_openai(ToolChoice.tool("get_weather")) == {
            "type": "function", "function": {"name": "get_weather"},
        }

    def test_string_passthrough(self):
        assert _tool_choice_to_openai("auto") == "auto"

    def test_dict_passthrough(self):
        custom = {"type": "function", "function": {"name": "x"}, "extra": "field"}
        assert _tool_choice_to_openai(custom) == custom

    def test_invalid_type_raises(self):
        # An object that is not ToolChoice/str/dict is a caller error;
        # Per-call input validation, fail loud rather than mis-route.
        with pytest.raises(LLMKitRequestError):
            _tool_choice_to_openai(42)


class TestOllamaToolChoiceTranslation:
    """Ollama tool_choice lives inline in _build_chat_payload (no separate
    converter). Ollama's wire shape mirrors OpenAI's: the common cases are
    bare strings, a specific tool is a function dict. Pin the translation
    so the inline block can't drift silently."""

    @staticmethod
    def _choice(tool_choice):
        payload = _build_chat_payload(
            "mock-model",
            [Message(role=Role.USER, content=[TextBlock(text="hi")])],
            stream=False,
            tool_choice=tool_choice,
        )
        return payload.get("tool_choice")

    def test_auto(self):
        assert self._choice(ToolChoice.auto()) == "auto"

    def test_none(self):
        assert self._choice(ToolChoice.none()) == "none"

    def test_required(self):
        assert self._choice(ToolChoice.required()) == "required"

    def test_specific_tool(self):
        assert self._choice(ToolChoice.tool("get_weather")) == {
            "type": "function", "function": {"name": "get_weather"},
        }

    def test_string_passthrough(self):
        assert self._choice("auto") == "auto"

    def test_dict_passthrough(self):
        custom = {"type": "function", "function": {"name": "x"}, "extra": "field"}
        assert self._choice(custom) == custom


# --- disable_parallel_tool_use parity --------------------

def test_openai_parallel_switch_lands_on_wire():
    """OpenAI's request-level parallel_tool_calls
    carries the flag; the sentinel never reaches the payload."""
    from llmkit import ToolChoice
    from llmkit.providers.openai.convert import _build_payload
    choice = ToolChoice(mode="auto", disable_parallel_tool_use=True)
    from llmkit import Tool
    payload = _build_payload(
        "gpt-4o", [Message(Role.USER, "hi")], stream=False,
        tools=[Tool(name="f", description="f", parameters={})],
        tool_choice=choice, model_info=None,
        format_schema=None,
        options=None, seed=None, stop=None, reasoning=None,
        output_cap=None,
    )
    assert payload["parallel_tool_calls"] is False
    assert "tool_choice" not in payload or payload["tool_choice"] != "parallel_tool_calls_off"


def test_openai_forced_mode_survives_parallel_disable():
    """disable_parallel_tool_use must not erase the forced choice."""
    from llmkit import Message, Role, Tool, ToolChoice
    from llmkit.providers.openai.convert import _build_payload
    payload = _build_payload(
        "gpt-4o", [Message(Role.USER, "hi")], stream=False,
        tools=[Tool(name="f", description="f", parameters={})],
        tool_choice=ToolChoice(
            mode="tool", name="get_weather", disable_parallel_tool_use=True),
        model_info=None, format_schema=None,
        options=None, seed=None, stop=None, reasoning=None,
        output_cap=None,
    )
    assert payload["tool_choice"] == {
        "type": "function", "function": {"name": "get_weather"}}
    assert payload["parallel_tool_calls"] is False


def test_gemini_parallel_switch_refused_loud():
    """Gemini's toolConfig has no parallel-call
    switch -- the flag is refused, never silently dropped."""
    import pytest
    from llmkit import ToolChoice
    from llmkit.errors import LLMKitNotSupportedError
    from llmkit.providers.gemini.convert import _tool_choice_to_gemini
    with pytest.raises(LLMKitNotSupportedError, match="parallel"):
        _tool_choice_to_gemini(ToolChoice(mode="auto", disable_parallel_tool_use=True))


def test_ollama_parallel_switch_refused_loud():
    """Ollama's /api/chat has no parallel-call
    switch -- same parity law (honored or refused, never dropped)."""
    import pytest
    from llmkit import ToolChoice
    from llmkit.errors import LLMKitNotSupportedError
    from llmkit.providers.ollama.payload import _build_chat_payload
    with pytest.raises(LLMKitNotSupportedError, match="parallel"):
        _build_chat_payload(
            "llama3.2", [Message(Role.USER, "hi")], stream=False,
            tools=[Tool(name="f", description="f", parameters={})],
            tool_choice=ToolChoice(mode="auto", disable_parallel_tool_use=True),
            format_schema=None,
            options=None, seed=None, stop=None, reasoning=None,
            output_cap=None, model_info=None,
        )
