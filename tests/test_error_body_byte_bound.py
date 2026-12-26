"""A provider error body with a multi-megabyte
error.message may not ride the exception verbatim (then logged on every retry and carried in
tracebacks). The extracted message is bounded; a short message is untouched and the cut is marked."""
from __future__ import annotations

import httpx
import json

from llmkit.errors import MAX_ERROR_MESSAGE_CHARS
from llmkit.provider import _RESPONSE_BODY_MAX_BYTES
from llmkit.providers.mock import MockLLMProvider


def _resp(msg):
    return httpx.Response(500, json={"error": {"message": msg, "code": "boom"}})


def test_a_huge_message_is_bounded_and_marked():
    p = MockLLMProvider()
    # Within the bounded-parse buffer; the 5MB past-the-buffer face
    # is owned by test_a_body_beyond_the_parse_bound_degrades_to_none.
    code, msg = p._error_code_and_message(_resp("x" * 100_000))
    assert code == "boom"
    assert len(msg) <= MAX_ERROR_MESSAGE_CHARS + 40
    assert "truncated" in msg and msg.startswith("x" * 100)


def test_the_exception_text_is_bounded_too():
    e = MockLLMProvider()._http_error(_resp("y" * 100_000))
    assert len(str(e)) < MAX_ERROR_MESSAGE_CHARS + 200


def test_a_short_message_is_untouched():
    _code, msg = MockLLMProvider()._error_code_and_message(_resp("rate limited"))
    assert msg == "rate limited"


def _resp_raw(body: bytes, status: int = 500) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        request=httpx.Request("POST", "http://x/"),
        content=body,
    )


def test_a_body_beyond_the_parse_bound_degrades_to_none():
    """The bounded-parse law, both faces discriminated: a body that
    is valid JSON whole but invalid when sliced degrades to the
    status-line message (the slice is load-bearing), the same shape
    within the buffer still parses through, and a megabyte body
    stays a bounded read."""
    p = MockLLMProvider()
    big = "y" * (_RESPONSE_BODY_MAX_BYTES + 10_000)
    over = _resp_raw(json.dumps(
        {"error": {"code": "boom", "message": big}}).encode())
    code, msg = p._error_code_and_message(over)
    assert code is None
    assert msg == "HTTP 500"
    # Control: the identical shape inside the buffer parses through
    # (and the extracted-message cap still bounds it).
    small = _resp_raw(json.dumps(
        {"error": {"code": "boom", "message": "x" * 100_000}}).encode())
    code2, msg2 = p._error_code_and_message(small)
    assert code2 == "boom"
    assert msg2.startswith("x" * 100)
    assert "truncated" in msg2
    # Robustness: a megabyte body is a bounded read that parses as
    # None when malformed.
    assert p._response_body(
        _resp_raw(b'{"error": "x' + b"z" * 5_000_000)) is None


def test_anthropic_error_scan_is_bounded_to_the_prefix():
    """The scan face reads the bounded prefix: param name plus phrase
    inside the buffer still trips the typed NotSupportedError, the
    same wording past the buffer degrades to the generic error face
    (the tail is never materialized for a substring scan)."""
    from llmkit.errors import LLMKitNotSupportedError

    from llmkit.providers.anthropic.provider import AnthropicProvider

    p = AnthropicProvider(
        api_key="k", base_url="http://a.test", allow_insecure_http=True
    )
    in_bound = b"`temperature` has been deprecated " + b"z" * 300_000
    e = p._http_error(_resp_raw(in_bound, status=400))
    assert isinstance(e, LLMKitNotSupportedError)
    out_of_bound = b"x" * 70_000 + b"`temperature` has been deprecated"
    e2 = p._http_error(_resp_raw(out_of_bound, status=400))
    assert not isinstance(e2, LLMKitNotSupportedError)
