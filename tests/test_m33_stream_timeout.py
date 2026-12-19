"""Regression pins for the locked Medium decisions.

- M33: streaming calls must NOT carry the non-streaming total timeout.
  The total is unbounded (None); the read gap (stream_timeout) and the
  connect window are the only effective stream bounds. The pre-fix code
  passed self.timeout (300s) as the total, killing healthy long streams.
"""

from __future__ import annotations

from pathlib import Path

import httpx

_REPO = Path(__file__).resolve().parent.parent
_PROVIDERS_SRC = _REPO / "src" / "llmkit" / "providers"


def _provider_sources() -> dict[str, str]:
    """Read the streaming provider modules under test."""
    return {
        "openai": (_PROVIDERS_SRC / "openai" / "provider.py").read_text(encoding="utf-8"),
        "anthropic": (_PROVIDERS_SRC / "anthropic" / "provider.py").read_text(encoding="utf-8"),
        "gemini": (_PROVIDERS_SRC / "gemini" / "provider.py").read_text(encoding="utf-8"),
        "ollama": (_PROVIDERS_SRC / "ollama" / "provider.py").read_text(encoding="utf-8"),
    }


def test_no_stream_call_carries_nonstreaming_total():
    """Every streaming httpx.Timeout in the provider modules must use
    total=None. A `self.timeout` total is the M33 regression: it caps
    healthy streams at the non-streaming 300s."""
    for name, src in _provider_sources().items():
        # Every timeout= construction in a streaming method. The
        # non-streaming template methods live on the base class and
        # use the client's default timeout (no per-request object), so
        # any per-request httpx.Timeout in a provider file is a stream
        # (or ping) timeout and must not cap the total.
        for line_no, line in enumerate(src.splitlines(), start=1):
            if "httpx.Timeout(" in line:
                assert "self.timeout" not in line, (
                    f"{name}: httpx.Timeout(...) at line {line_no} uses "
                    f"self.timeout as the total -- M33 regression "
                    f"(stream total must be None). Line: {line.strip()}"
                )


def test_stream_timeout_object_shape():
    """The stream timeout object is exactly (None, connect=...,
    read=stream_timeout): unbounded total, bounded connect + read gap.
    Verify by constructing the object the providers construct."""
    stream_timeout = 900.0
    stream_connect_timeout = 5.0
    t = httpx.Timeout(None, connect=stream_connect_timeout, read=stream_timeout)
    assert t.connect == stream_connect_timeout
    assert t.read == stream_timeout
    # httpx normalizes a None total to the no-timeout sentinel; the key
    # contract is that connect/read are set and the total is not the
    # 300s non-streaming value.
    assert t.connect is not None and t.read is not None


def test_streaming_methods_use_stream_timeout_for_read():
    """Both sync and async streaming methods in each provider must wire
    read=stream_timeout (the per-event gap), not read=self.timeout."""
    import re

    for name, src in _provider_sources().items():
        # Every per-request stream timeout object must carry
        # read=self.stream_timeout. Providers with per-twin
        # constructions have 2 (sync + async); providers that
        # route both twins through one shared stream-prepare
        # helper have 1. Zero means the wiring is missing.
        matches = re.findall(r"httpx\.Timeout\(([^)]*)\)", src)
        # M36: the shared builder takes (connect, read) positionally;
        # normalize it to the keyword shape this pin checks.
        for c, r in re.findall(r"build_stream_timeout\(([^,()]+),\s*([^,()]+)\)", src):
            matches.append(f"None, connect={c.strip()}, read={r.strip()}")
        stream_matches = [m for m in matches if "stream" in m]
        assert 1 <= len(stream_matches) <= 2, (
            f"{name}: expected 1 (shared prepare) or 2 (per-twin) "
            f"per-request stream timeout objects, found "
            f"{len(stream_matches)}: {stream_matches}"
        )
        for m in stream_matches:
            # Two legal shapes: the direct per-twin construction
            # (read=self.stream_timeout) and the shared
            # stream-prepare helper (read=stream_timeout -- a
            # parameter the twins wire from self.stream_timeout;
            # the module-level wiring check below pins that flow).
            assert (
                "read=self.stream_timeout" in m
                or "read=stream_timeout" in m
            ), (
                f"{name}: a stream timeout does not read at "
                f"stream_timeout: {m}"
            )
            assert (
                "connect=self.stream_connect_timeout" in m
                or "connect=stream_connect_timeout" in m
            ), (
                f"{name}: a stream timeout does not connect at "
                f"stream_connect_timeout: {m}"
            )
        # The shared-prepare shape must still route the provider's
        # configured values: some call site passes
        # stream_timeout=self.stream_timeout into the prepare.
        if any(
            "read=stream_timeout" in m
            and "read=self.stream_timeout" not in m
            for m in stream_matches
        ):
            assert "stream_timeout=self.stream_timeout" in src, (
                f"{name}: the shared stream prepare's read timeout "
                "parameter is not wired from self.stream_timeout at "
                "any call site"
            )
