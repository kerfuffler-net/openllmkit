"""Tests for spec 091: retry policy on LLMClient.complete()."""

from __future__ import annotations

import logging
import time
from unittest.mock import MagicMock, patch

import pytest

from llmkit.client import LLMClient
from llmkit.errors import (
    LLMKitAuthError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)
from llmkit.messages import Message, Role
from llmkit.types import ChatResponse
from llmkit.retry import (
    _decide_retry,
    _retry_loop_async,
    _retry_loop_sync,
)
pytestmark = pytest.mark.usefixtures("_mock_env")


def _mock_response(text="ok", model="test"):
    return ChatResponse(
        text=text,
        raw={},
        model=model,
        provider="test",
        usage={"input_tokens": 10, "output_tokens": 5},
    )


def _make_client_with_mock(mock_provider, provider_key="ollama"):
    """Build an LLMClient with a pre-injected mock provider."""
    client = LLMClient(default_provider=provider_key)
    client.swap_provider(provider_key, mock_provider)
    return client


class _FlakyMock:
    """Mock provider that fails N times then succeeds."""

    provider_key = "ollama"

    def __init__(self, fail_count, error_cls=LLMKitProviderError, error_args=None):
        self._fail_count = fail_count
        self._calls = 0
        self._error_cls = error_cls
        self._error_args = error_args or ("ollama", 503, "server error")

    def complete(self, request):
        self._calls += 1
        if self._calls <= self._fail_count:
            raise self._error_cls(*self._error_args)
        return _mock_response()

    def close(self):
        pass


class _AlwaysFailsMock:
    """Mock provider that always fails with a given error."""

    provider_key = "ollama"

    def __init__(self, error_cls=LLMKitProviderError, error_args=None):
        self._error_cls = error_cls
        self._error_args = error_args or ("ollama", 503, "server error")
        self._calls = 0

    def complete(self, request):
        self._calls += 1
        raise self._error_cls(*self._error_args)

    def close(self):
        pass


# -- Retryable errors -------------------------------------------------------


class TestRetryableErrors:
    def test_503_retried_then_succeeds(self):
        mock = _FlakyMock(fail_count=2, error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
            retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        assert resp.text == "ok"
        assert mock._calls == 3

    def test_502_retried_then_succeeds(self):
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 502, "bad gateway"))
        client = _make_client_with_mock(mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
            retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        assert resp.text == "ok"
        assert mock._calls == 2

    def test_500_retried_then_succeeds(self):
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 500, "internal error"))
        client = _make_client_with_mock(mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
            retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        assert resp.text == "ok"
        assert mock._calls == 2

    def test_rate_limit_retried_then_succeeds(self):
        mock = _FlakyMock(
            fail_count=1,
            error_cls=LLMKitRateLimitError,
            error_args=("ollama", 429, "slow down"),
        )
        client = _make_client_with_mock(mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
            retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        assert resp.text == "ok"
        assert mock._calls == 2

    def test_transport_error_retried_then_succeeds(self):
        # status=None means transport error (no HTTP response received)
        mock = _FlakyMock(
            fail_count=1,
            error_args=("ollama", None, "connection refused"),
        )
        client = _make_client_with_mock(mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
            retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        assert resp.text == "ok"
        assert mock._calls == 2


# -- Non-retryable errors ---------------------------------------------------


class TestNonRetryableErrors:
    def test_auth_error_not_retried(self):
        mock = _AlwaysFailsMock(
            error_cls=LLMKitAuthError,
            error_args=("ollama", 401, "bad key"),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitAuthError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        assert mock._calls == 1

    def test_quota_error_not_retried(self):
        mock = _AlwaysFailsMock(
            error_cls=LLMKitQuotaError,
            error_args=("ollama", 429, "insufficient_quota"),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitQuotaError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        assert mock._calls == 1

    def test_400_not_retried(self):
        mock = _AlwaysFailsMock(
            error_args=("ollama", 400, "bad request"),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitProviderError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        assert mock._calls == 1

    def test_404_not_retried(self):
        mock = _AlwaysFailsMock(
            error_args=("ollama", 404, "not found"),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitProviderError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        assert mock._calls == 1

    def test_json_decode_error_retried(self):
        """JSONDecodeError (a 200 body truncated mid-JSON) is retryable.

        The old phrase-matched transient ValueError branch is gone;
        JSONDecodeError is the one ValueError that signals a transient
        network condition (a garbled/truncated transmission), so it
        retries like any other transient. A bare ValueError does NOT.
        """
        from json import JSONDecodeError

        mock = _AlwaysFailsMock(
            error_cls=JSONDecodeError,
            error_args=("Expecting value", "", 0),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(JSONDecodeError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        # JSONDecodeError is retryable: called retries+1 = 4 times.
        assert mock._calls == 4

    def test_bare_value_error_not_retried(self):
        """A bare ValueError is NOT retried regardless of its message
        wording. Bare ValueErrors are not phrase-matched; that second
        classifier is gone — retry decisions are type/status-based only.
        A transient overload
        surfaces as LLMKitRateLimitError at the boundary, never as a bare
        ValueError, so phrase-matching was dead weight."""
        mock = _AlwaysFailsMock(
            error_cls=ValueError,
            error_args=("model is overloaded",),
        )
        client = _make_client_with_mock(mock)
        with pytest.raises(ValueError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        # Bare ValueError is not retryable: called once.
        assert mock._calls == 1

    def test_value_error_permanent_not_retried(self):
        """ValueError without a transient pattern is NOT retryable.

        Previously ALL ValueError was blanket-retryable, which wasted
        retry budget on permanent input bugs (bad arguments, malformed
        payloads, empty messages). Now only ValueError whose message
        matches a known transient vendor overload pattern is retried.
        """
        mock = _AlwaysFailsMock(error_cls=ValueError, error_args=("bad input",))
        client = _make_client_with_mock(mock)
        with pytest.raises(ValueError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        # Permanent ValueError is not retried: called once.
        assert mock._calls == 1

    def test_type_error_not_retried(self):
        """TypeError stays non-retryable.

        TypeError is a wrong-arg-type programming bug; retrying just
        delays the crash. Remains in _NON_RETRYABLE.
        """
        mock = _AlwaysFailsMock(error_cls=TypeError, error_args=("wrong type",))
        client = _make_client_with_mock(mock)
        with pytest.raises(TypeError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
            )
        assert mock._calls == 1


# -- Retry limits and budget ------------------------------------------------


class TestRetryLimits:
    def test_max_retries_exhausted(self):
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitProviderError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=2,
                retry_backoff=0.01,
                retry_budget=1.0,
            )
        # 1 original + 2 retries = 3 total calls
        assert mock._calls == 3

    def test_retries_zero_no_retry(self):
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with pytest.raises(LLMKitProviderError):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=0,
            )
        assert mock._calls == 1

    def test_budget_exhausted_before_max_retries(self, caplog):
        """Tiny budget with large backoff: budget exhaustion raises
        LLMKitProviderError with a 'budget exhausted' log message.

        With near-zero waits (budget caps the sleep to ~0.0001s),
        the loop sometimes runs all 5 retries within the budget:
        the budget exhaustion IS working (LLMKitProviderError is raised),
        but it may fire on the last retry instead of before it.
        The caplog assertion proves budget exhaustion (not retry
        exhaustion) was the cause.
        """
        import logging
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitProviderError):
                client.complete(
                    [Message(Role.USER, "hi")],
                    model="ollama/llama3.2",
                    retries=5,
                    retry_backoff=10.0,
                    retry_budget=0.0,  # zero budget: first retry exhausts immediately
                )
        # Budget exhaustion logs "retry budget exhausted", not
        # "failed after N retries" (that's the retry-exhausted path).
        assert any("budget exhausted" in r.message for r in caplog.records)

    def test_default_retries_from_constructor(self):
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 503, "server error"))
        client = LLMClient(
            default_provider="ollama",
            default_retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        client.swap_provider("ollama", mock)
        resp = client.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        )
        assert resp.text == "ok"
        assert mock._calls == 2


# -- Logging ----------------------------------------------------------------


class TestRetryLogging:
    def test_debug_log_on_routine_retry(self, caplog):
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with caplog.at_level(logging.DEBUG, logger="llmkit.llmclient"):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
                retry_budget=1.0,
            )
        assert any("retrying" in r.message for r in caplog.records)
        assert any(r.levelno == logging.DEBUG for r in caplog.records if "retrying" in r.message)

    def test_warning_log_on_budget_exhausted(self, caplog):
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitProviderError):
                client.complete(
                    [Message(Role.USER, "hi")],
                    model="ollama/llama3.2",
                    retries=2,
                    retry_backoff=0.01,
                    retry_budget=0.05,
                )
        assert any("failed" in r.message for r in caplog.records)
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_info_log_on_success_after_retry(self, caplog):
        mock = _FlakyMock(fail_count=2, error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        with caplog.at_level(logging.INFO, logger="llmkit.llmclient"):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.01,
                retry_budget=1.0,
            )
        assert any("succeeded after" in r.message for r in caplog.records)
        assert any(r.levelno == logging.INFO for r in caplog.records if "succeeded" in r.message)


# -- Backoff timing ---------------------------------------------------------


class TestBackoffTiming:
    def test_exponential_backoff_schedule(self):
        """Verify that backoff increases exponentially (approximately)."""
        mock = _FlakyMock(fail_count=3, error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        sleep_calls: list[float] = []
        original_sleep = time.sleep

        def track_sleep(secs):
            sleep_calls.append(secs)
            original_sleep(0)  # don't actually wait

        with patch("llmkit.retry.time.sleep", side_effect=track_sleep):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=5,
                retry_backoff=0.1,
                retry_budget=100.0,  # large budget so it doesn't cut off
            )

        # 3 failures -> 3 sleep calls before success
        assert len(sleep_calls) == 3
        # First wait ~0.1, second ~0.2, third ~0.4 (with jitter)
        # Check approximate ordering (jitter makes exact values variable)
        assert sleep_calls[0] < sleep_calls[1] < sleep_calls[2]

    def test_jitter_in_backoff(self):
        """Verify jitter is applied (sleep values are not exact powers)."""
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        sleep_calls: list[float] = []

        def track_sleep(secs):
            sleep_calls.append(secs)

        with patch("llmkit.retry.time.sleep", side_effect=track_sleep):
            client.complete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
                retries=3,
                retry_backoff=0.1,
                retry_budget=100.0,
            )

        # One sleep call. With 25% jitter it should be between
        # 0.075 and 0.125
        assert len(sleep_calls) == 1
        assert 0.075 <= sleep_calls[0] <= 0.125


class TestStormAlert:
    """Tests for the retry storm alert (spec 091).

    The storm alert should fire when retries exceed the client's
    default_retries baseline, NOT the per-call max_retries override.
    This prevents the alert from firing on routine last-retry attempts.
    """

    def test_no_storm_alert_on_routine_last_retry(self, caplog):
        """3 retries with default=3 should NOT fire storm alert.

        The comparison is against default_retries, not
        attempt+1 > max_retries, so the last routine retry (attempt 3)
        never triggers it.
        """
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        client.default_retries = 3
        with caplog.at_level(logging.INFO, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitProviderError):
                client.complete(
                    [Message(Role.USER, "hi")],
                    model="ollama/llama3.2",
                    retries=3,
                    retry_backoff=0.01,
                    retry_budget=1.0,
                )
        # Should NOT have a "retry storm" INFO log.
        assert not any("retry storm" in r.message for r in caplog.records)

    def test_storm_alert_fires_when_exceeding_default(self, caplog):
        """7 retries with default=3 SHOULD fire storm alert."""
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = _make_client_with_mock(mock)
        client.default_retries = 3
        with caplog.at_level(logging.INFO, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitProviderError):
                client.complete(
                    [Message(Role.USER, "hi")],
                    model="ollama/llama3.2",
                    retries=7,
                    retry_backoff=0.01,
                    retry_budget=10.0,
                )
        # Should have at least one "retry storm" INFO log
        # (attempts 4-7 exceed the default of 3).
        storm_logs = [r for r in caplog.records if "retry storm" in r.message]
        assert len(storm_logs) >= 1
        assert all(r.levelno == logging.INFO for r in storm_logs)


# -- retry bookkeeping + jitter budget ------------------------------------

def test_log_success_after_retry_handles_none_usage():
    """_log_success_after_retry must not crash when usage values are None.

    Some providers return a usage dict where keys exist but values are
    None (e.g. empty usage block). '%d' % None raises TypeError.
    """
    from llmkit.retry import _log_success_after_retry
    log = logging.getLogger("llmkit.test_none_usage")
    # Should not raise TypeError
    _log_success_after_retry(
        log, "test/model", attempt=2, total_wait=1.0,
        usage={"input_tokens": None, "output_tokens": None},
    )
    _log_success_after_retry(
        log, "test/model", attempt=2, total_wait=1.0,
        usage={"input_tokens": 100, "output_tokens": 50},
    )
    _log_success_after_retry(
        log, "test/model", attempt=2, total_wait=1.0,
        usage={},
    )


def test_compute_retry_wait_jitter_preserved_under_tight_budget():
    """Jitter should preserve randomness even when budget is tight.

    The budget cap binds the base wait; the jitter rides on top so
    tight budgets do not swallow the randomness.
    """
    from llmkit.retry import _compute_retry_wait
    # With a tight budget, the jitter should still vary the wait.
    # Run multiple times to confirm we get different values.
    waits = set()
    for _ in range(100):
        wait = _compute_retry_wait(attempt=1, backoff=10.0, budget_remaining=1.0)
        # Must be within budget
        assert wait <= 1.0
        # Must be positive
        assert wait > 0
        waits.add(round(wait, 4))
    # With 100 samples and +/-25% jitter, we should get more than 1 unique value.
    # If jitter is lost (old bug), every wait is exactly 1.0.
    assert len(waits) > 1, "Jitter lost: all waits are identical under tight budget"


# -- F3 shared retry decision -------------------------------------------


class TestF3DecideRetry:
    """_decide_retry is the single source of truth for the retry
    decision. Each error class must map to the correct action, and
    the exhaustion-vs-budget ordering is pinned here.
    """

    def test_non_retryable_rethrows(self):
        err = LLMKitAuthError("anthropic", 401, "bad key")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "rethrow"

    def test_not_supported_error_rethrows(self):
        err = LLMKitNotSupportedError("anthropic", "embed")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "rethrow"

    def test_value_error_not_retryable(self):
        # A bare ValueError is not retryable regardless of message
        # wording (the phrase matcher was deleted). Transient overload is
        # LLMKitRateLimitError at the boundary, not a bare ValueError.
        d = _decide_retry(ValueError("model is overloaded"), attempt=1,
                          max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "rethrow"

    def test_json_decode_error_retryable(self):
        # JSONDecodeError (truncated 200 body) is the one ValueError
        # that retries — a transient network condition.
        from json import JSONDecodeError

        d = _decide_retry(JSONDecodeError("Expecting value", "", 0), attempt=1,
                          max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "retry"
        assert d.wait > 0

    def test_value_error_permanent_not_retryable(self):
        # ValueError without a transient pattern is NOT retryable.
        d = _decide_retry(ValueError("bad input"), attempt=1,
                          max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "rethrow"

    def test_rate_limit_retryable(self):
        err = LLMKitRateLimitError("ollama", 429, "slow down")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "retry"
        assert d.wait > 0

    def test_server_error_retryable(self):
        err = LLMKitProviderError("ollama", 503, "server error")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "retry"

    def test_client_error_not_retryable(self):
        err = LLMKitProviderError("ollama", 400, "bad request")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "rethrow"

    def test_transport_error_no_status_retryable(self):
        err = LLMKitProviderError("ollama", None, "connection refused")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=10.0, base_wait=1.0)
        assert d.action == "retry"

    def test_exhausted_checked_before_budget(self):
        """When BOTH attempt > max_retries AND budget is spent, the
        decision is "exhausted": the exhaustion check precedes
        the budget check."""
        err = LLMKitProviderError("ollama", 503, "server error")
        d = _decide_retry(err, attempt=4, max_retries=3, budget_remaining=-1.0, base_wait=1.0)
        assert d.action == "exhausted"

    def test_budget_exhausted_when_retries_remain(self):
        err = LLMKitProviderError("ollama", 503, "server error")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=0.0, base_wait=1.0)
        assert d.action == "budget_exhausted"

    def test_wait_respects_budget_cap(self):
        """With a tiny remaining budget the wait is capped to it."""
        err = LLMKitProviderError("ollama", 503, "server error")
        d = _decide_retry(err, attempt=1, max_retries=3, budget_remaining=0.05, base_wait=1.0)
        assert d.action == "retry"
        assert d.wait <= 0.05


class TestF3SyncAsyncParity:
    """The sync and async retry loops must produce identical retry
    sequences (attempt count, exhaustion, budget behavior) for the
    same error pattern. The only allowed difference is the sleep
    primitive."""

    def _flaky(self, fail_count, error_cls=LLMKitProviderError, error_args=("ollama", 503, "server error")):
        """A call factory that fails fail_count times then succeeds.

        Returns (call_sync, call_async, counter) where the calls
        record the attempt number they were invoked with.
        """
        attempts = {"n": 0}

        def call_sync(attempt, total_wait):
            attempts["n"] += 1
            if attempts["n"] <= fail_count:
                raise error_cls(*error_args)
            return f"ok-{attempts['n']}"

        async def call_async(attempt, total_wait):
            attempts["n"] += 1
            if attempts["n"] <= fail_count:
                raise error_cls(*error_args)
            return f"ok-{attempts['n']}"

        return call_sync, call_async, attempts

    def _run(self):
        import asyncio
        fail_count = 2
        call_sync, call_async, attempts = self._flaky(fail_count)
        log = logging.getLogger("test.f3")

        sync_result = _retry_loop_sync(
            log, "test/model", base_wait=0.001, budget=100.0,
            max_retries=5, call=call_sync,
        )

        attempts["n"] = 0
        async_result = asyncio.new_event_loop().run_until_complete(
            _retry_loop_async(
                log, "test/model", base_wait=0.001, budget=100.0,
                max_retries=5, call=call_async,
            )
        )

        return sync_result, async_result, attempts["n"]

    def test_same_attempt_count_and_result(self):
        sync_result, async_result, attempts = self._run()
        # 2 failures + 1 success = 3 attempts on each path.
        assert attempts == 3
        assert sync_result == "ok-3"
        assert async_result == sync_result

    def test_exhaustion_parity(self):
        """Both loops raise the same error after max_retries."""
        import asyncio
        log = logging.getLogger("test.f3")
        err = LLMKitProviderError("ollama", 503, "server error")

        def call_sync(attempt, total_wait):
            raise err

        async def call_async(attempt, total_wait):
            raise err

        with pytest.raises(LLMKitProviderError):
            _retry_loop_sync(
                log, "test/model", base_wait=0.001, budget=100.0,
                max_retries=2, call=call_sync,
            )
        with pytest.raises(LLMKitProviderError):
            asyncio.new_event_loop().run_until_complete(
                _retry_loop_async(
                    log, "test/model", base_wait=0.001, budget=100.0,
                    max_retries=2, call=call_async,
                )
            )

    def test_budget_exhaustion_parity(self):
        """Both loops stop on a zero budget (not on max_retries)."""
        import asyncio
        log = logging.getLogger("test.f3")
        err = LLMKitProviderError("ollama", 503, "server error")

        def call_sync(attempt, total_wait):
            raise err

        async def call_async(attempt, total_wait):
            raise err

        with pytest.raises(LLMKitProviderError):
            _retry_loop_sync(
                log, "test/model", base_wait=0.001, budget=0.0,
                max_retries=10, call=call_sync,
            )
        with pytest.raises(LLMKitProviderError):
            asyncio.new_event_loop().run_until_complete(
                _retry_loop_async(
                    log, "test/model", base_wait=0.001, budget=0.0,
                    max_retries=10, call=call_async,
                )
            )

    def test_non_retryable_no_retry_parity(self):
        """Both loops re-raise immediately on a non-retryable error."""
        import asyncio
        log = logging.getLogger("test.f3")
        calls = {"s": 0, "a": 0}

        def call_sync(attempt, total_wait):
            calls["s"] += 1
            raise LLMKitAuthError("anthropic", 401, "bad key")

        async def call_async(attempt, total_wait):
            calls["a"] += 1
            raise LLMKitAuthError("anthropic", 401, "bad key")

        with pytest.raises(LLMKitAuthError):
            _retry_loop_sync(
                log, "test/model", base_wait=0.001, budget=100.0,
                max_retries=5, call=call_sync,
            )
        with pytest.raises(LLMKitAuthError):
            asyncio.new_event_loop().run_until_complete(
                _retry_loop_async(
                    log, "test/model", base_wait=0.001, budget=100.0,
                    max_retries=5, call=call_async,
                )
            )
        # No retry: exactly one call each.
        assert calls == {"s": 1, "a": 1}

# -- retry/stream safety --------------------------------------------------

class TestGeneratorCleanupMasksOriginalError:
    """Generator close()/aclose() in retry cleanup must NOT
    mask the original error that triggered the retry decision."""

    def test_sync_cleanup_exception_logged_not_raised(self, caplog):
        """If gen.close() raises, the original retry-triggering error
        must propagate, not the cleanup error."""
        from llmkit.retry import _retry_first_chunk_sync
        log = logging.getLogger("test")

        bad_gen = MagicMock()
        bad_gen.close.side_effect = RuntimeError("cleanup boom")
        bad_gen.__next__.side_effect = ConnectionError("stream died")

        def open_stream():
            return bad_gen

        with caplog.at_level("WARNING", logger="test"):
            # Exhaust retries quickly so the test is fast.
            with pytest.raises(ConnectionError, match="stream died"):
                _retry_first_chunk_sync(
                    log, "test/model",
                    base_wait=0.001, budget=100.0,
                    max_retries=1, open_stream=open_stream,
                )
        # The cleanup exception was logged, not raised.
        assert any("cleanup boom" in r.message for r in caplog.records)

    def test_async_cleanup_exception_logged_not_raised(self, caplog):
        """If agen.aclose() raises, the original retry-triggering
        error must propagate, not the cleanup error."""
        import asyncio
        from llmkit.retry import _retry_first_chunk_async
        log = logging.getLogger("test")

        class BadAgen:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise ConnectionError("async stream died")

            async def aclose(self):
                raise RuntimeError("async cleanup boom")

        def open_stream():
            return BadAgen()

        async def _run():
            with pytest.raises(ConnectionError, match="async stream died"):
                await _retry_first_chunk_async(
                    log, "test/model",
                    base_wait=0.001, budget=100.0,
                    max_retries=1, open_stream=open_stream,
                )

        with caplog.at_level("WARNING", logger="test"):
            asyncio.new_event_loop().run_until_complete(_run())
        assert any("async cleanup boom" in r.message for r in caplog.records)


# -- None retry settings normalization ------------------------------------
#
# The documented None-clears contract (spec 100) lets a caller pass
# default_retries=None / retry_budget=None / retry_backoff=None to
# clear a config field. A raw None reaching the retry
# loops raised TypeError on the first FAILED attempt (budget - total_wait
# with budget=None), so the crash surfaced exactly when retries were
# needed -- not at construction. ClientMixin.__init__ now normalizes the
# three values at the single storage point (None retries -> 0, None
# budget -> inf, None backoff -> 0.5), so every call path is covered.


class TestNoneRetrySettingsNormalize:
    """None retry settings must not crash the retry loop on failure."""

    def test_normalization_at_construction(self):
        # The normalized instance attributes are set correctly when the
        # caller clears the fields.
        client = LLMClient(
            default_provider="ollama",
            default_retries=None,
            retry_budget=None,
            retry_backoff=None,
        )
        assert client.default_retries == 0
        assert client.default_retry_budget == float("inf")
        assert client.default_retry_backoff == 0.5

    def test_explicit_integers_preserved(self):
        client = LLMClient(
            default_provider="ollama",
            default_retries=2,
            retry_budget=5.0,
            retry_backoff=0.1,
        )
        assert client.default_retries == 2
        assert client.default_retry_budget == 5.0
        assert client.default_retry_backoff == 0.1

    def test_none_retries_no_retry_on_failure(self):
        # default_retries=None -> 0, so a retryable failure is re-raised
        # immediately (no retry), not a TypeError.
        mock = _AlwaysFailsMock(error_args=("ollama", 503, "server error"))
        client = LLMClient(
            default_provider="ollama",
            default_retries=None,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        client.swap_provider("ollama", mock)
        with pytest.raises(LLMKitProviderError):
            client.complete([Message(Role.USER, "hi")], model="ollama/llama3.2")
        # Exactly one attempt: no retry (max_retries=0).
        assert mock._calls == 1

    def test_none_budget_unlimited_no_typeerror(self):
        # retry_budget=None -> inf, so 'budget - total_wait' does not
        # raise TypeError on a failed attempt: a flaky provider that
        # fails once then succeeds must still be retried with an
        # unlimited budget.
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 503, "server error"))
        client = LLMClient(
            default_provider="ollama",
            default_retries=3,
            retry_backoff=0.01,
            retry_budget=None,
        )
        client.swap_provider("ollama", mock)
        resp = client.complete([Message(Role.USER, "hi")], model="ollama/llama3.2")
        assert resp.text == "ok"
        assert mock._calls == 2

    def test_none_backoff_uses_class_default(self):
        # retry_backoff=None -> 0.5 (the class default), so the backoff
        # math has a finite base wait. A retryable failure is retried
        # with the default backoff, not a TypeError.
        mock = _FlakyMock(fail_count=1, error_args=("ollama", 503, "server error"))
        client = LLMClient(
            default_provider="ollama",
            default_retries=1,
            retry_backoff=None,
            retry_budget=1.0,
        )
        client.swap_provider("ollama", mock)
        resp = client.complete([Message(Role.USER, "hi")], model="ollama/llama3.2")
        assert resp.text == "ok"
        assert mock._calls == 2


def test_seed_jitter_seeds_the_process_jitter():
    # The public seeding helper makes retry waits deterministic:
    # same seed, same uniform draw.
    import llmkit.retry as retry

    retry.seed_jitter(42)
    first = retry._jitter_rng.random()
    retry.seed_jitter(42)
    second = retry._jitter_rng.random()
    assert first == second


def test_compute_retry_wait_huge_attempt_clamps_instead_of_overflowing():
    """A user-supplied max_retries >= 1024 used to raise bare
    OverflowError out of the retry loop (2 ** 1024 overflows float
    space before the budget min); the exponent clamps to the largest
    finite float power of two and the budget cap takes over."""
    from llmkit.retry import _compute_retry_wait

    wait_1023 = _compute_retry_wait(
        attempt=1024, backoff=0.01, budget_remaining=30.0)
    wait_2000 = _compute_retry_wait(
        attempt=2001, backoff=0.01, budget_remaining=30.0)
    # Two honest draws: each lands in the jittered-budget band
    # (0.75x-1.0x of the clamp); neither overflows float space.
    for w in (wait_1023, wait_2000):
        assert 22.5 <= w <= 30.0


# -- the retryable declaration (spec 091) --------------------------------

class TestRetryableDeclaration:
    """The class-level declaration wins over the status rule; None
    derives from it. One home for the classification: the class."""

    def test_declared_false_wins_over_transient_shape(self):
        from llmkit.errors import LLMKitProviderError
        from llmkit.retry import _is_retryable

        class _Perm(LLMKitProviderError):
            retryable = False

        assert _is_retryable(_Perm("p", None, "x")) is False

    def test_declared_true_wins_over_permanent_shape(self):
        from llmkit.errors import LLMKitProviderError
        from llmkit.retry import _is_retryable

        class _Trans(LLMKitProviderError):
            retryable = True

        assert _is_retryable(_Trans("p", 400, "x")) is True

    def test_undeclared_derives_from_status_rule(self):
        from llmkit.errors import LLMKitProviderError
        from llmkit.retry import _is_retryable

        class _Plain(LLMKitProviderError):
            pass

        assert _is_retryable(_Plain("p", None, "x")) is True
        assert _is_retryable(_Plain("p", 400, "x")) is False
        assert _is_retryable(_Plain("p", 500, "x")) is True

    def test_shipped_declarations(self):
        from llmkit.errors import (
            LLMKitAuthError,
            LLMKitMalformedResponseError,
            LLMKitQuotaError,
            LLMKitRateLimitError,
        )

        assert LLMKitAuthError.retryable is False
        assert LLMKitQuotaError.retryable is False
        assert LLMKitRateLimitError.retryable is True
        assert LLMKitMalformedResponseError.retryable is True

    def test_declared_true_wins_over_a_fast_path_member_in_the_classifier(self):
        # The classifier reads the declaration before every type arm;
        # a rescued Auth subclass reads retryable HERE. The retry
        # loops' fast-path arm still re-raises its members before the
        # classifier (the documented boundary).
        from llmkit.errors import LLMKitAuthError
        from llmkit.retry import _is_retryable

        class _RescuedAuth(LLMKitAuthError):
            retryable = True

        assert _is_retryable(_RescuedAuth("p", 401, "x")) is True


def test_retry_wait_has_an_absolute_ceiling_under_infinite_budget():
    # The always-finite, always-sleepable face: with a budget of
    # ``inf`` (the unlimited default) no budget min() binds, so the
    # absolute ceiling owns the wait -- never an inf (a sleep of it
    # would raise a bare OverflowError mid-retry, contradicting the
    # never-escapes contract).
    import math

    from llmkit import retry as retry_mod

    wait = retry_mod._compute_retry_wait(
        attempt=10_000, backoff=2.0, budget_remaining=math.inf)
    assert math.isfinite(wait)
    assert 0.0 < wait <= retry_mod._MAX_RETRY_WAIT_S
    # A finite budget still binds below the ceiling (the budget cap
    # stays the caller-shaping face).
    capped = retry_mod._compute_retry_wait(10_000, 2.0, 10.0)
    assert math.isfinite(capped) and capped <= 10.0
