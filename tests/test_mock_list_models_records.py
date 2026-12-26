"""The mock's list_models / list_models_full must build and
record their response INSIDE the error-tracking context, so a failure while materializing a scripted value
reaches CallRecord.raised_error and the call-log contract holds."""
from __future__ import annotations

import pytest

from llmkit.providers.mock import MockLLMProvider


@pytest.mark.parametrize("method", ["list_models", "list_models_full"])
def test_a_failure_building_the_listing_is_recorded(method):
    m = MockLLMProvider()
    m.responses[method] = 5  # not iterable: materializing it raises TypeError
    with pytest.raises(TypeError):
        getattr(m, method)()
    rec = m.calls[-1]
    assert rec.method == method
    assert isinstance(rec.raised_error, TypeError)


@pytest.mark.parametrize("method", ["list_models", "list_models_full"])
def test_a_clean_listing_records_its_response_and_no_error(method):
    m = MockLLMProvider()
    out = getattr(m, method)()
    rec = m.calls[-1]
    assert rec.raised_error is None and rec.response == out


@pytest.mark.parametrize("method", ["list_models", "list_models_full"])
def test_a_seen_models_failure_is_recorded(method):
    # The seen-models derivation rides inside the error-tracking
    # context: a failure there lands in CallRecord.raised_error
    # like every other mocked call.
    m = MockLLMProvider()
    m._seen_models_with_canned = lambda: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError):
        getattr(m, method)()
    rec = m.calls[-1]
    assert rec.method == method
    assert isinstance(rec.raised_error, ValueError)
