"""Mirrors for the transport error-body collar and the stub, compose, and
options-twin cures: a 4xx body is read under the parse bound at the transport
collar while a 200 body is read whole, the stub error satisfies the base-class
catch contract without losing the pin-style NotImplementedError face, compose()
hands out private copies, and Anthropic options stop twins conflict loudly."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest

from llmkit.client import AsyncLLMClient, LLMClient
from llmkit.client_engine import (
    _CompleteOp,
    _execute_complete_async,
    _execute_complete_sync,
)
from llmkit.errors import LLMKitError, LLMKitRequestError, LLMKitUnavailableError
from llmkit.messages import Message
from llmkit.model_info import ModelInfoLookup
from llmkit.model_resolve import compose
from llmkit.provider import _RESPONSE_BODY_MAX_BYTES
from llmkit.providers.anthropic.convert import _build_chat_payload
from llmkit.providers.stub import StubProvider
from llmkit.stream_template import _LIMITED_ERROR_BODY_BYTES
from llmkit.transport import ProviderTransport


def _resolve_boom(*args, **kwargs):
    raise AssertionError("resolve ran before boundary validation")


class _P:
    _log = logging.getLogger("llmkit.test")
    provider_key = "collartest"
    timeout = 5.0


def _t(handler) -> ProviderTransport:
    """A transporter whose sync client rides a MockTransport handler."""
    t = ProviderTransport(_P())  # type: ignore[arg-type]
    t.init_client(
        client=httpx.Client(transport=httpx.MockTransport(handler), timeout=5.0)
    )
    return t


_OVERSIZED_BODY = b'{"error":{"message":"' + b"x" * 600_000 + b'"}}'


class TestCollarBoundedErrorRead:
    def test_sync_error_body_read_is_bounded(self):
        t = _t(lambda request: httpx.Response(429, content=_OVERSIZED_BODY))
        resp = t.post("http://collar/complete", json={"model": "m"})
        assert resp.status_code == 429
        assert len(resp.content) == ProviderTransport.ERROR_BODY_MAX_BYTES
        assert resp.request is not None

    def test_success_body_is_read_whole(self):
        big = b'{"data": "' + b"y" * 500_000 + b'"}'
        t = _t(lambda request: httpx.Response(200, content=big))
        resp = t.post("http://collar/complete", json={"model": "m"})
        assert resp.status_code == 200
        assert resp.content == big

    @pytest.mark.asyncio
    async def test_async_error_body_read_is_bounded(self, monkeypatch):
        t = ProviderTransport(_P())  # type: ignore[arg-type]
        ac = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503, content=_OVERSIZED_BODY)
            ),
            timeout=5.0,
        )
        monkeypatch.setattr(t, "async_client", lambda: ac)
        try:
            resp = await t.apost("http://collar/complete", json={"model": "m"})
        finally:
            monkeypatch.undo()
            await ac.aclose()
        assert resp.status_code == 503
        assert len(resp.content) == ProviderTransport.ERROR_BODY_MAX_BYTES

    def test_error_bound_matches_parse_and_stream_bounds(self):
        assert ProviderTransport.ERROR_BODY_MAX_BYTES == _RESPONSE_BODY_MAX_BYTES
        assert ProviderTransport.ERROR_BODY_MAX_BYTES == _LIMITED_ERROR_BODY_BYTES

    def test_rebuild_keeps_public_face_carries_original_headers(self):
        t = _t(
            lambda request: httpx.Response(
                429, content=_OVERSIZED_BODY,
                headers={"x-original": "carried"},
            )
        )
        resp = t.post("http://collar/complete", json={"model": "m"})
        # The diagnostic family rides the rebuild (the mapper docstrings
        # point callers at Retry-After); content-length alone is rebuilt
        # fresh for the bounded body.
        assert resp.headers["x-original"] == "carried"
        assert resp.headers["content-length"] == str(
            ProviderTransport.ERROR_BODY_MAX_BYTES
        )


class TestStubErrorDualFace:
    def test_stub_error_is_llmkiterror_and_notimplementederror(self):
        stub = StubProvider(key="archived", reason="module gone")
        err = None
        try:
            stub.complete()
        except LLMKitError as caught:
            err = caught
        assert isinstance(err, LLMKitUnavailableError)
        assert isinstance(err, NotImplementedError)


class TestAnthropicOptionsStopTwinsConflict:
    def test_options_stop_and_stop_sequences_conflict(self):
        with pytest.raises(LLMKitRequestError, match="not both"):
            _build_chat_payload(
                "claude-sonnet-4-6",
                [Message("user", "hi")],
                stop=None,
                options={"stop": ["a"], "stop_sequences": ["b"]},
            )


class TestComposeHandsOutPrivateCopies:
    def test_compose_terminal_is_a_private_copy(self):
        info = compose("anthropic", "claude-sonnet-4-6")
        assert info is not None and info.raw
        target = next(v for v in info.raw.values() if isinstance(v, dict))
        target["__pin_sentinel__"] = True
        fresh = compose("anthropic", "claude-sonnet-4-6")
        for value in fresh.raw.values():
            if isinstance(value, dict):
                assert "__pin_sentinel__" not in value
        lookup = ModelInfoLookup("anthropic")
        row = lookup.exact_row("claude-sonnet-4-6")
        assert row is not None
        for value in row.raw.values():
            if isinstance(value, dict):
                assert "__pin_sentinel__" not in value


class TestExecutorValidatesBeforeAnyResolution:
    def test_sync_executor_rejects_none_messages_directly(self):
        client = LLMClient()
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(client, "_resolve", _resolve_boom)
            op = _CompleteOp(model=None, messages=None)
            with pytest.raises(LLMKitRequestError, match="got None"):
                _execute_complete_sync(client, op)
        finally:
            monkeypatch.undo()


class TestMapperBanFacesScan:
    def test_error_mappers_read_no_response_body_side_channels(self):
        root = Path(__file__).resolve().parents[1]
        # Census-driven watched list: every file defining a mapper
        # override or a collar body-read rides the scan, so a future
        # provider cannot open a side channel unseen.
        watched = sorted(
            str(p.relative_to(root))
            for p in (root / "src" / "llmkit").rglob("*.py")
            if "def _http_error" in p.read_text()
            or "def _error_code_and_message" in p.read_text()
            or "_bounded_error" in p.read_text()
        )
        import ast
        import re

        for rel in watched:
            src = (root / rel).read_text()
            stripped_lines = src.splitlines()
            tree = ast.parse(src)
            # Docstrings are prose, not code: blank their spans before
            # the textual scan so documentation cannot false-positive
            # (``delta.text`` rendered in a docstring, a .text mention
            # in a narrative line). Comments blank via the leading-#
            # filter below. The patterns stay wide -- only executable
            # lines are judged.
            for node in ast.walk(tree):
                if (
                    isinstance(
                        node,
                        (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                    )
                    and node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    ds = node.body[0]
                    for ln in range(ds.lineno, (ds.end_lineno or ds.lineno) + 1):
                        stripped_lines[ln - 1] = "#"
            # The ban targets the response object's side-channel faces;
            # content-attribute reads (a chunk's .text, a message block's
            # .text) are the data plane and ride legally.
            offenders = [
                line
                for line in stripped_lines
                if (
                    ".headers" in line
                    or ".full_body" in line
                    or re.search(r"\b\w*(response|resp)\.(text|full_body)\b", line)
                )
                and not line.strip().startswith("#")
            ]
            assert offenders == [], f"{rel}: {offenders}"

    @pytest.mark.asyncio
    async def test_apost_success_body_is_read_whole(self, monkeypatch):
        big = b'{"data": "' + b"y" * 500_000 + b'"}'
        ac = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=big)
            ),
            timeout=5.0,
        )
        t = ProviderTransport(_P())  # type: ignore[arg-type]
        monkeypatch.setattr(t, "async_client", lambda: ac)
        try:
            resp = await t.apost("http://collar/complete", json={"model": "m"})
        finally:
            monkeypatch.undo()
            await ac.aclose()
        assert resp.status_code == 200
        assert resp.content == big

    def test_post_closes_probe_stream_before_legacy_fallback(self):
        closed = []

        class Probe:
            status_code = "800"  # non-int: the legacy-face trigger

            def close(self):
                closed.append("probe-close")

        class Double:
            def build_request(self, method, url, **kwargs):
                return object()

            def send(self, request, stream=False):
                return Probe()

            def post(self, url, **kwargs):
                closed.append("legacy-post")
                return "legacy-response"

        t = ProviderTransport(_P())  # type: ignore[arg-type]
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(t, "client", lambda: Double())
            resp = t.post("http://collar/complete", json={"model": "m"})
        finally:
            monkeypatch.undo()
        assert closed == ["probe-close", "legacy-post"]
        assert resp == "legacy-response"


class TestNamedStopArgWithTwinConflicts:
    def test_named_stop_arg_with_options_twin_refuses(self):
        with pytest.raises(LLMKitRequestError, match="not both"):
            _build_chat_payload(
                "claude-sonnet-4-6",
                [Message("user", "hi")],
                stop=["a"],
                options={"stop_sequences": ["b"]},
            )


class TestAsyncExecutorValidatesBeforeAnyResolution:
    @pytest.mark.asyncio
    async def test_async_executor_rejects_none_messages_directly(self):
        client = AsyncLLMClient()
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(client, "_resolve", _resolve_boom)
            op = _CompleteOp(model=None, messages=None)
            with pytest.raises(LLMKitRequestError, match="got None"):
                await _execute_complete_async(client, op)
        finally:
            monkeypatch.undo()
