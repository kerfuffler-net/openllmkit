"""Mirror tests for the boundary laws: the stream wrap policy, the
date-field provenance messages, calibration positivity, and pricing
rate legality.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import llmkit.density as density
from llmkit.density import _validate_calibration
from llmkit.errors import (
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitStreamError,
    LLMKitStreamTimeoutError,
)
from llmkit.model_read import _check_iso_date
from llmkit.pricing import coerce_pricing
from llmkit.stream_session import _StreamSession
from llmkit.types import StreamChunk


def _session(text: str = "hello") -> _StreamSession:
    session = _StreamSession("stub", "m")
    session.note_chunk(StreamChunk(text=text))
    return session


def _ship() -> dict[str, Any]:
    path = Path(density.__file__).parent / "data" / "token_families.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_wrap_error_attaches_partial_text_in_place_on_stream_timeout():
    session = _session("partial ")
    err = LLMKitStreamTimeoutError("stub", "stalled")
    wrapped = session.wrap_error(err)
    assert wrapped is err
    assert err.partial_text == "partial "


def test_wrap_error_wraps_typed_provider_error():
    session = _session("kept")
    err = LLMKitProviderError("stub", 500, "boom")
    wrapped = session.wrap_error(err)
    assert isinstance(wrapped, LLMKitStreamError)
    assert wrapped.partial_text == "kept"


def test_wrap_error_wraps_typed_malformed_error():
    session = _session("tok")
    err = LLMKitMalformedResponseError("stub", 200, "truncated body")
    wrapped = session.wrap_error(err)
    assert isinstance(wrapped, LLMKitStreamError)
    assert wrapped.partial_text == "tok"


def test_wrap_error_passes_auth_errors_bare():
    session = _session()
    err = LLMKitAuthError("stub", 401, "bad key")
    assert session.wrap_error(err) is err


def test_wrap_error_passes_quota_errors_bare():
    session = _session()
    err = LLMKitQuotaError("stub", 402, "out of quota")
    assert session.wrap_error(err) is err


def test_iso_date_messages_name_the_field():
    with pytest.raises(ValueError, match="effective_from for p/m1"):
        _check_iso_date("nope", "p/m1", field="effective_from")
    with pytest.raises(ValueError, match="verified_at for p/m2"):
        _check_iso_date("2026-13-40", "p/m2")


def test_validate_calibration_rejects_negative_density_clip():
    data = _ship()
    data["universal"]["density_clip"] = [-0.1, 3.0]
    with pytest.raises(ValueError, match="nonnegative"):
        _validate_calibration(data)


def test_validate_calibration_rejects_negative_bounds():
    data = _ship()
    data["bounds"]["cjk"] = [-0.5, 1.3]
    with pytest.raises(ValueError, match="nonnegative"):
        _validate_calibration(data)


def test_coerce_pricing_rejects_negative_tuple_rates():
    for bad in ((-1.0, 2.0), (1.0, -2.0)):
        with pytest.raises(LLMKitConfigurationError, match="negative"):
            coerce_pricing("m", bad)
    with pytest.raises(LLMKitConfigurationError, match="negative"):
        coerce_pricing("m", (1.0, 2.0, -0.5))


def test_coerce_pricing_rejects_nonfinite_tuple_rates():
    for bad in ((float("inf"), 2.0), (1.0, float("nan"))):
        with pytest.raises(LLMKitConfigurationError, match="non-finite rates"):
            coerce_pricing("m", bad)
    with pytest.raises(
        LLMKitConfigurationError, match="non-finite cached rate"
    ):
        coerce_pricing("m", (1.0, 2.0, float("inf")))


def test_coerce_pricing_zero_rates_are_legal():
    p = coerce_pricing("m", (0.0, 2.0))
    assert p.input_per_million == 0.0
    assert coerce_pricing("m", (0.0, 2.0, 0.0)).cached_input_per_million == 0.0
