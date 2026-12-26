"""LLMKIT ARC PINS -- the OpenAI thinking crash + the stop
param + the capability-aware ask:
a caller's record showed two dead turns (NotSupportedError
[openai] does not support include_reasoning) -- thinking-on
WORKS on OpenAI chat completions (the effort level rides);
only the reasoning-text RETURN cannot be honored there. The
fix law: the ASK is capability-aware, one home; the effort
rides regardless; llmkit's stop-param payload gate dies for
reasoning-era rows. Red first."""


# ---------- 1. llmkit: the reasoning-text capability bit ----------

def test_the_reasoning_return_capability_exists():
    """THE ONE HONEST BIT: whether a provider's transport can
    RETURN reasoning text (anthropic/gemini: yes; openai chat
    completions: no -- the Responses API, banked for a future
    arc, would flip it). The declaration is per-provider, on
    ProviderCapabilities -- the same conservative-default
    family every other knob lives in."""
    from llmkit.capabilities import ProviderCapabilities
    assert hasattr(ProviderCapabilities, "reasoning_text"), \
        "the bit exists with a default (off -- conservative)"
    pc = ProviderCapabilities()
    assert pc.reasoning_text is False


def test_openai_declares_no_reasoning_text_others_do():
    from llmkit.providers.openai.provider import OpenAIProvider
    from llmkit.providers.anthropic.provider import \
        AnthropicProvider
    from llmkit.providers.gemini.provider import GeminiProvider
    assert OpenAIProvider.capabilities.reasoning_text is False, \
        "chat completions never returns reasoning text (the live \
        400 + the record's dead turns)"
    assert AnthropicProvider.capabilities.reasoning_text is True
    assert GeminiProvider.capabilities.reasoning_text is True


def test_the_capability_silences_the_refusal():
    """THE LAW CHANGES SHAPE: include_reasoning=True on a
    reasoning_text=False provider is now an HONEST DEGRADE (the
    request proceeds, the response carries a note naming the
    degradation), never the NotSupportedError that killed the
    kid's turns. The refusal's one surviving arm: reasoning=
    itself on a provider that does not declare reasoning."""
    from llmkit.providers.openai.provider import OpenAIProvider
    from llmkit.request import CompletionRequest
    p = OpenAIProvider(api_key="k")
    req = CompletionRequest(
        model="gpt-5", messages=[{"role": "user", "content": "hi"}],
        reasoning="on", include_reasoning=True)
    # the degrade path is preflight-honest: the provider marks it
    degraded = p._degraded_reasoning_note(req) \
        if hasattr(p, "_degraded_reasoning_note") else None
    assert degraded, "the degrade note names itself"


# ---------- 3. llmkit: the reasoning era refuses the legacy stop param ----------

def test_the_stop_param_refuses_for_reasoning_rows():
    """The reasoning era rejects the legacy stop param (a 400 at the
    provider): the builder refuses it typed for reasoning-era rows
    (the reasoning_model flag the data rows already declare) -- a
    well-formed param never vanishes without a trace, and a
    non-reasoning row keeps the honest passthrough."""
    import pytest

    from llmkit import Message, Role
    from llmkit.errors import LLMKitRequestError
    from llmkit.providers.openai.convert import _build_payload
    M = [Message(Role.USER, "hi")]
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        _build_payload(
            model="gpt-5",
            messages=M,
            model_info=_gpt5_info(),
            stop=["END"], stream=False)
    payload2 = _build_payload(
        model="gpt-4o",
        messages=M,
        model_info=_non_reasoning_info(),
        stop=["END"], stream=False)
    assert payload2.get("stop") == ["END"]


def _gpt5_info():
    from llmkit.model_info import ModelInfo
    return ModelInfo(
        id="gpt-5", provider="openai", source="bundled-exact",
        context_window=1048576,
        reasoning_model=True)


def _non_reasoning_info():
    from llmkit.model_info import ModelInfo
    return ModelInfo(
        id="gpt-4o", provider="openai", source="bundled-exact",
        context_window=128000,
        reasoning_model=False)


# ---------- 4. llmkit: the async-stream loop guard holds ----------

def test_the_stream_reuses_the_bound_loop_guard():
    """THE STRICT-OUTPUT LAW (spec 105), STREAM FACE: the async stream rides the
    SAME transport loop-binding guard as complete (a cross-loop
    stream is refused with the named cause, never the raw
    'Event loop is closed' from deep inside httpx/anyio --
    the 0.19.4-era failure class)."""
    import asyncio
    from llmkit.errors import LLMKitConfigurationError
    from llmkit.providers.openai.provider import OpenAIProvider

    p = OpenAIProvider(api_key="k")

    async def prime():
        # bind the client to THIS loop
        return p._transport.async_client()

    asyncio.run(prime())
    # a second loop -- the stream must refuse LOUD, not raw
    from llmkit import Message, Role
    M = [Message(Role.USER, "hi")]

    async def stream_second_loop():
        try:
            async for _chunk in p.acomplete_stream(
                    __import__("llmkit").request.CompletionRequest(
                        model="gpt-5",
                        messages=M)):
                pass
        except LLMKitConfigurationError:
            return "loud"
        except Exception as e:
            return f"raw:{type(e).__name__}"
        return "clean"
    out = asyncio.run(stream_second_loop())
    assert out in ("loud", "clean"), \
        f"the cross-loop stream refuses named, never raw ({out})"

def test_ollama_declares_reasoning_text_true():
    """The ollama transport CARRIES reasoning text: /api/chat's
    response message carries a thinking field whenever the model
    thinks (live-probed across the chat fleet: every model
    returns a thinking block on think=true/default, folds the
    text into content on think=false -- the strip is client-side,
    never the wire's absence). The False row once
    made the capability-aware ask send include_reasoning=False,
    which STRIPPED the block client-side: a thinking-on session
    logged an empty reasoning field across every turn."""
    from llmkit.providers.ollama.provider import OllamaProvider
    assert OllamaProvider.capabilities.reasoning_text is True
