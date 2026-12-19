"""Error-message cap pins: honest truncation accounting + hard bounds.

The cap law: the returned string never exceeds MAX_ERROR_MESSAGE_CHARS
(a cap smaller than the count's own text rides the count alone), and
the marker's dropped-char count is the number of message characters
actually dropped (the marker's own bytes ride outside that count). The
rendered exception face obeys the same bound with its prefix included.
"""

import re

import llmkit.errors as E
from llmkit.errors import LLMKitProviderError, MAX_ERROR_MESSAGE_CHARS, _cap_error_message


def test_under_cap_and_at_cap_return_unmodified():
    assert _cap_error_message("x" * 1_500) == "x" * 1_500
    assert _cap_error_message("x" * MAX_ERROR_MESSAGE_CHARS) == "x" * MAX_ERROR_MESSAGE_CHARS


def test_marker_reports_true_dropped_characters():
    n = 3_100
    out = _cap_error_message("x" * n)
    assert len(out) == MAX_ERROR_MESSAGE_CHARS
    idx = out.index("... [truncated ")
    marker = out[idx:]
    kept = len(out) - len(marker)
    reported = int(re.search(r"truncated (\d+) chars", marker).group(1))
    assert reported == n - kept
    assert out[:kept] == "x" * kept


def test_marker_count_survives_width_growth_of_the_count():
    n = 2_010
    out = _cap_error_message("y" * n)
    marker = out[out.index("... [truncated "):]
    kept = len(out) - len(marker)
    reported = int(re.search(r"truncated (\d+) chars", marker).group(1))
    assert reported == n - kept
    assert len(out) == MAX_ERROR_MESSAGE_CHARS


def test_returned_string_never_exceeds_the_cap():
    for n in (2_001, 3_010, 10_000, 500_000):
        assert len(_cap_error_message("x" * n)) <= MAX_ERROR_MESSAGE_CHARS


def test_small_cap_renders_the_count_alone(monkeypatch):
    monkeypatch.setattr(E, "MAX_ERROR_MESSAGE_CHARS", 20)
    out = E._cap_error_message("y" * 30)
    assert out == "[truncated 10 chars]"
    assert len(out) <= 20


def test_rendered_face_includes_the_prefix_inside_the_cap():
    exc = LLMKitProviderError("prov", 500, "y" * 2_010)
    assert str(exc).startswith("[prov] 500 ")
    assert len(str(exc)) <= MAX_ERROR_MESSAGE_CHARS
    assert exc.message.endswith(" chars]")

    statusless = LLMKitProviderError("prov", None, "y" * 2_010)
    assert str(statusless).startswith("[prov] ")
    assert len(str(statusless)) <= MAX_ERROR_MESSAGE_CHARS

def test_rendered_payload_ties_to_the_message_face(monkeypatch):
    # The tie lives on the payload: the stored .message field carries
    # the message cap verbatim, and the rendered face obeys the same
    # constant (prefix included; a truncated rendered face cuts the
    # marker's tail and carries no complete marker by construction).
    monkeypatch.setattr(E, "MAX_ERROR_MESSAGE_CHARS", 30)
    n = 120
    payload = E._cap_error_message("y" * n)
    exc = LLMKitProviderError("p", 500, "y" * n)
    assert exc.message == payload
    assert len(str(exc)) <= 30
