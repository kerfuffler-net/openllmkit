"""The vLLM serving-engine live face, exercised directly against the engine.

Real calls over the keyless consent path (no VLLM_API_KEY: the provider's
EMPTY sentinel rides with allow_insecure_http). The live suite is OFF by
default -- ``pytest tests/live`` never spends, and the declared gate
deselects it -- on demand: ``pytest -m live tests/live/test_vllm_engine_live.py``.

Discovery resolves live from /v1/models; an unreachable engine skips by
name (presence only is checked; the value is never read into output).
Assertions are on shape and invariants, never on model wording. The row's
classification decides which leg rides: a plain call rides reasoning off
explicitly; the thinking face asks reasoning on only where the row carries
a reasoning face, and the stop face cuts on the wire only where it does not.
A transient face (5xx, rate limit, quota, stream fault -- library-wrapped
to the typed families) is retried once, then the call raises; a real
assertion failure or an auth error stays red. The window riders scale
against the row the engine actually serves and skip honestly on small
serving; the near-window ask is the run's most expensive face (a real
long prefill) and is the only one that proves a wide-window prompt rides.
"""
from __future__ import annotations

import os
import time

import httpx
import pytest

from llmkit import (
    Message, ResponseSchema, Role, Tool, ToolResultBlock, ToolUseBlock,
    estimate_request, parse_json,
    LLMClient, LLMKitError, LLMKitNotSupportedError, LLMKitProviderError,
    LLMKitQuotaError, LLMKitRateLimitError, LLMKitRequestError,
    LLMKitStreamError, LLMKitStreamTimeoutError,
)
from llmkit.model_resolve import resolve

pytestmark = pytest.mark.live

FINISH = {"stop", "length", "tool_calls", "content_filter"}
SAY_HI = [Message(Role.USER, "Reply with the single word: pong")]
TRUNC_ASK = [Message(Role.USER, "Explain in great detail, over many paragraphs, how a steam turbine works.")]
SCHEMA = ResponseSchema(
    name="city", strict=True,
    schema={"type": "object",
            "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
            "required": ["city", "country"], "additionalProperties": False},
)
WEATHER = Tool(
    name="get_weather", description="Get the current weather for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
TOOL_ASK = [Message(Role.USER, "Use the get_weather tool to look up the weather in Paris.")]

_PROVIDER_CONFIG = {"vllm": {"type": "vllm", "allow_insecure_http": True}}


def _client() -> LLMClient:
    return LLMClient(default_provider="vllm", default_model="vllm/x",
                     provider_configs=dict(_PROVIDER_CONFIG))


def _transient(e: LLMKitError) -> bool:
    return isinstance(
        e,
        (LLMKitRateLimitError, LLMKitQuotaError, LLMKitStreamError, LLMKitStreamTimeoutError),
    ) or (
        isinstance(e, LLMKitProviderError) and (getattr(e, "status", None) or 0) >= 500
    )


def _call(fn):
    """One retry on a transient face, then the raise: a real assertion
    failure or an auth error never retries."""
    try:
        return fn()
    except LLMKitError as e:
        if not _transient(e):
            raise
        time.sleep(2)
        return fn()


def _usage_ok(usage) -> None:
    """The canonical five-key shape: the two counters are live ints; the
    extended keys are present (None allowed when the engine does not report them)."""
    assert usage, "no usage block"
    assert isinstance(usage.get("input_tokens"), int) and usage["input_tokens"] > 0
    assert isinstance(usage.get("output_tokens"), int) and usage["output_tokens"] >= 0
    for key in ("cached_input_tokens", "cache_creation_input_tokens", "reasoning_tokens"):
        assert key in usage, f"{key} missing from the canonical shape"


def _window(rows_id: str) -> int:
    """The served row's window, read through the resolve ladder (no wire)."""
    return resolve("vllm", rows_id).context_window or 0


@pytest.fixture(scope="module")
def vllm():
    if not os.environ.get("VLLM_BASE_URL"):
        pytest.skip("vllm: VLLM_BASE_URL not set")
    client = _client()
    try:
        rows = _call(lambda: client.list_models_full("vllm"))
    except (LLMKitError, httpx.HTTPError, OSError) as e:
        pytest.skip(f"vllm: serving engine not reachable ({type(e).__name__})")
    if not rows:
        pytest.skip("vllm: the engine lists no models")
    return client, f"vllm/{rows[0].id}", rows[0].id


# -- the consent face -------------------------------------------------------------------------

def test_the_empty_sentinel_is_configured(vllm):
    """No api_key configured: the provider's key resolves to vLLM's common
    EMPTY sentinel for unauthenticated serving. (The engine answering on
    that path is every other face here.)"""
    client, _, _ = vllm
    prov = client.get_provider("vllm")
    key = getattr(prov, "api_key", None) or getattr(prov, "_api_key", None)
    if key is None:
        pytest.skip("provider key attribute not exposed for inspection")
    if key != "EMPTY":
        # An assert would let the rewritten comparison echo the live value
        # into the log on a misconfigured run; the message carries no value.
        pytest.fail("provider key is not the keyless EMPTY sentinel")


def test_unknown_model_is_a_typed_error(vllm):
    """An unknown model on the wire arrives typed (404), never a raw traceback."""
    client, _, _ = vllm
    with pytest.raises(LLMKitProviderError) as e:
        client.complete(SAY_HI, model="vllm/definitely-not-a-model-xyz")
    assert getattr(e.value, "status", None) == 404


# -- completion face ---------------------------------------------------------------------------

def test_completion_shape_and_five_key_usage(vllm):
    client, model, _ = vllm
    r = _call(lambda: client.complete(SAY_HI, model=model, options={"max_tokens": 64},
                                      reasoning="off"))
    assert r.text.strip() and r.provider == "vllm"
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)


def test_a_tiny_cap_truncates(vllm):
    client, model, _ = vllm
    r = _call(lambda: client.complete(TRUNC_ASK, model=model, options={"max_tokens": 16},
                                      reasoning="off"))
    assert r.finish_reason == "length"


def test_stop_face_rides_the_row_classification(vllm):
    """The face branches on the served row's classification: a reasoning
    row refuses the legacy stop knob typed inside the payload builder,
    before any wire call (a well-formed param never vanishes); a
    non-reasoning row receives it on the wire and the engine cuts the
    generation at the marker -- the marker never lands twice."""
    client, model, rows_id = vllm
    info = resolve("vllm", rows_id)
    token = "XYZSTOP"
    ask = [Message(Role.USER, f"Repeat the token {token} exactly three times, "
                              "separated by single spaces. Output nothing else.")]
    if info.capabilities.get("thinking") is not True:
        r = _call(lambda: client.complete(ask, model=model,
                                          options={"max_tokens": 64},
                                          stop=[token], reasoning="off"))
        assert r.finish_reason in FINISH
        assert r.text.count(token) <= 1
        return
    with pytest.raises(LLMKitRequestError) as e:
        _call(lambda: client.complete(SAY_HI, model=model,
                                      options={"max_tokens": 64},
                                      stop=["KEEP"], reasoning="off"))
    assert "reasoning era carries no 'stop'" in str(e.value)


def test_thinking_face_carries_reasoning_info(vllm):
    """A thinking ask rides the engine's reasoning face: the answer carries
    reasoning info and canonical usage. The face is the reasoning-capable
    engine's: the served row classifies reasoning."""
    client, model, rows_id = vllm
    info = resolve("vllm", rows_id)
    if info.capabilities.get("thinking") is not True:
        pytest.skip("the served row carries no reasoning face; the thinking matrix rides the reasoning engine")
    r = _call(lambda: client.complete(
        [Message(Role.USER, "What is 2+2? Answer with one digit.")],
        model=model, options={"max_tokens": 256}, reasoning="on"))
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)
    assert r.reasoning_info is not None


# -- streaming face ------------------------------------------------------------------------------

def test_stream_deltas_finish_usage(vllm):
    client, model, _ = vllm
    chunks = _call(lambda: list(client.complete_stream(
        SAY_HI, model=model, options={"max_tokens": 64}, reasoning="off")))
    assert chunks and chunks[-1].final
    assert "".join(c.text for c in chunks).strip()
    assert chunks[-1].finish_reason in FINISH
    _usage_ok(chunks[-1].usage)


# -- exact tokens ---------------------------------------------------------------------------------

def test_exact_tokens_matches_the_estimate_band(vllm):
    """/tokenize is exact and sits in a sane band around the offline estimate."""
    client, _, rows_id = vllm
    text = "The quick brown fox jumps over the lazy dog."
    prov = client.get_provider("vllm")
    n = _call(lambda: prov.exact_tokens(text, model=rows_id))
    assert isinstance(n, int) and n > 0
    est = estimate_request([Message(Role.USER, text)]).tokens
    assert 0.25 < n / est < 4.0, (n, est)


# -- structured output / tools --------------------------------------------------------------------

def test_structured_output_or_typed_refusal(vllm):
    """A strict-shape ask either rides guided decoding or refuses typed at
    the door -- never silent non-JSON. Assertions are shape-only: the
    schema itself pins the keys."""
    client, model, _ = vllm
    try:
        r = _call(lambda: client.complete(
            [Message(Role.USER, "Name the capital of France and its country.")],
            model=model, format_schema=SCHEMA, reasoning="off"))
    except LLMKitNotSupportedError:
        pytest.skip("engine refuses guided/strict decoding: typed at the door")
    parsed = parse_json(r.text)
    assert parsed.data is not None, "the shaped answer did not parse as JSON"
    assert isinstance(parsed.data.get("city"), str) and parsed.data["city"].strip()
    assert isinstance(parsed.data.get("country"), str) and parsed.data["country"].strip()


def test_tool_round_trip_when_the_model_calls(vllm):
    client, model, _ = vllm
    r = _call(lambda: client.complete(TOOL_ASK, model=model, tools=[WEATHER],
                                      options={"max_tokens": 512}, reasoning="off"))
    if not r.tool_calls:
        pytest.skip("the model answered prose instead of calling the tool")
    tc = r.tool_calls[0]
    assert tc.name == "get_weather" and isinstance(tc.arguments, dict)
    assert r.finish_reason == "tool_calls"
    follow_up = TOOL_ASK + [
        Message(Role.ASSISTANT, [ToolUseBlock(id=tc.id, name=tc.name,
                                              input=tc.arguments,
                                              provider_data=tc.provider_data)]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id=tc.id, content="18C and sunny")]),
    ]
    r2 = _call(lambda: client.complete(follow_up, model=model, tools=[WEATHER],
                                       options={"max_tokens": 256}, reasoning="off"))
    assert r2.text.strip() and r2.finish_reason in FINISH


# -- the window faces -----------------------------------------------------------------------------

def test_the_over_window_ask_refuses_typed(vllm):
    """An ask past the derived message cap refuses locally, typed, before
    any wire call -- never a raw engine drop. The ask scales with the
    served row's window, so the face proves on any serving size."""
    client, model, rows_id = vllm
    window = _window(rows_id)
    huge = [Message(Role.USER, "x" * (window * 4 + 1_000_000))]
    with pytest.raises(LLMKitError) as e:
        client.complete(huge, model=model)
    assert "exceeds" in str(e.value)


def test_the_near_window_rider_completes(vllm):
    """A prompt at ~30% of the served token window rides through a real
    long prefill and answers -- the run's most expensive face, and the
    only one that proves a wide-window ask really rides. Skips honestly
    on a small serving window."""
    client, model, rows_id = vllm
    window = _window(rows_id)
    if window < 400_000:
        pytest.skip(f"the served window is {window}; the wide-window rider scopes to wide serving")
    unit = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
    units = window * 30 // 100 * 4 // len(unit)
    rider = [Message(Role.USER, unit * units + "\nEnter the single digit that equals two plus two.")]
    r = _call(lambda: client.complete(rider, model=model, options={"max_tokens": 32},
                                      reasoning="off"))
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)
