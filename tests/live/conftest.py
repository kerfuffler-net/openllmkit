"""Live smoke suite for llmkit.

Real model calls against OpenAI, Anthropic, Gemini, Ollama, a vLLM serving engine and the OpenAI Responses wire. OFF by default: run on demand with
``pytest -m live tests/live``. It is never part of the normal gate or CI: it spends real tokens and depends
on vendor uptime. Cases assert shape and invariants, never model wording. Each provider's models are
resolved from the bundle (the cheapest current row that carries a live-verified output limit) or, for the serving engine, live from /v1/models -- never
hardcoded, and the ids used are printed in the run receipt. A provider whose key or serving URL is absent is skipped by
name (presence only is checked; the value is never read into output).

Flake policy: a rate-limit, quota, stream or 5xx error is retried once, then the case is skipped with the
named reason. A real assertion failure (or an auth error) stays red.
Budget: LLMKIT_LIVE_TOKEN_BUDGET (default 300000 total tokens); past it the remaining cases skip.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from llmkit import (
    AsyncLLMClient, LLMKitAuthError, ClientConfig, LLMClient, LLMKitError, Message, LLMKitProviderError, LLMKitQuotaError,
    LLMKitRateLimitError, Role, LLMKitStreamError, LLMKitStreamTimeoutError,
)
from llmkit.model_info import get_lookup

PROVIDERS = ('openai', 'anthropic', 'gemini', 'ollama', 'vllm', 'openai-responses')
_KEY_ENV = {'openai': 'OPENAI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY', 'gemini': 'GEMINI_API_KEY',
            'openai-responses': 'OPENAI_API_KEY', 'vllm': 'VLLM_BASE_URL'}
_NOT_CHAT = ('codex', 'pro', 'image', 'tts', 'live', 'audio', 'embed', 'transcribe', 'realtime', 'search',
             'deep-research', 'antigravity', 'lyria', 'veo', 'robotics', 'computer-use', 'customtools',
             'nano-banana', 'omni', '-latest')
TOKEN_BUDGET = int(os.environ.get('LLMKIT_LIVE_TOKEN_BUDGET', '300000'))


@dataclass
class _Row:
    calls: int = 0
    passed: int = 0
    skipped: int = 0
    failed: int = 0
    tokens: int = 0
    cost: float = 0.0
    models: set = field(default_factory=set)


class _Ledger:
    def __init__(self) -> None:
        self.rows = {p: _Row() for p in PROVIDERS}

    @property
    def total_tokens(self) -> int:
        return sum(r.tokens for r in self.rows.values())

    def note(self, provider: str, model: str, out: object) -> None:
        usage = None
        if isinstance(out, list):
            usage = next((c.usage for c in reversed(out) if getattr(c, 'usage', None)), None)
        else:
            usage = getattr(out, 'usage', None)
        row = self.rows[provider]
        row.calls += 1
        row.models.add(model.split('/', 1)[-1])
        if usage:
            row.tokens += int(usage.get('input_tokens') or 0) + int(usage.get('output_tokens') or 0)
            try:
                from llmkit.pricing import compute_cost
                row.cost += compute_cost(
                    _bundle_pricing(provider, model.split('/', 1)[-1]),
                    usage,
                ) or 0.0
            except Exception:
                pass


def _bundle_pricing(provider: str, model_id: str) -> Any:
    """The bundle row's pricing face for the cost receipt: the id
    resolves through the bundled lookup; a live row outside the
    bundle rides unpriced (the $ column stays honest)."""
    rows = _BUNDLE_ROWS.get(provider)
    if rows is None:
        rows = _BUNDLE_ROWS[provider] = {
            i.id: i for i in get_lookup(provider).iter_models()
        }
    info = rows.get(model_id)
    return info.pricing if info is not None else None


_BUNDLE_ROWS: dict = {}


LEDGER = _Ledger()


def _transient(e: LLMKitError) -> bool:
    if isinstance(e, LLMKitAuthError):
        return False
    if isinstance(e, (LLMKitRateLimitError, LLMKitQuotaError, LLMKitStreamError, LLMKitStreamTimeoutError)):
        return True
    return isinstance(e, LLMKitProviderError) and (getattr(e, 'status', None) or 0) >= 500


def _call(ctx: 'Ctx', model: str, fn):
    if LEDGER.total_tokens > TOKEN_BUDGET:
        pytest.skip(f'live token budget {TOKEN_BUDGET} spent')
    last: LLMKitError | None = None
    for _ in (1, 2):
        try:
            out = fn()
            LEDGER.note(ctx.provider, model, out)
            return out
        except LLMKitError as e:
            if not _transient(e):
                raise
            last = e
            time.sleep(2)
    pytest.skip(f'{ctx.provider}: {type(last).__name__} after one retry: {str(last)[:100]}')


def _candidates(provider: str, thinking: bool) -> list[str]:
    rows = []
    for i in get_lookup(provider).iter_models():
        if i.deprecated or i.max_output_tokens is None or not i.pricing or not i.pricing.output_per_million:
            continue
        if i.capabilities.get('completion') is False or any(w in i.id for w in _NOT_CHAT):
            continue
        if bool(i.capabilities.get('thinking')) != thinking:
            continue
        rows.append(i)
    rows.sort(key=lambda i: i.pricing.output_per_million)
    return [i.id for i in rows]


def _first_answering(client: LLMClient, provider: str, ids: list[str]) -> str | None:
    """The cheapest candidate the API actually answers for. A row the vendor withdrew (HTTP 404, e.g.
    Gemini 2.5 'no longer available to new users') is passed over, never picked and then failed on."""
    for mid in ids:
        try:
            client.complete([Message(Role.USER, 'hi')], model=f'{provider}/{mid}', options={'max_tokens': 2048})
            return mid
        except LLMKitProviderError as e:
            if getattr(e, 'status', None) == 404:
                continue
            if getattr(e, 'status', None) == 400 and 'max_tokens' in str(e):
                return mid  # a thinking model spent the probe's cap: the model exists and answers
            raise
    return None


def _discover_ollama(client: LLMClient) -> tuple[str | None, str | None]:
    plain = thinking = None
    for i in client.list_models_full('ollama'):
        if i.capabilities.get('completion') is False or 'embed' in i.id:
            continue
        if i.capabilities.get('thinking'):
            thinking = thinking or i.id
        else:
            plain = plain or i.id
    # A server whose every model thinks has no 'plain' one: a thinking model serves the plain cases.
    return plain or thinking, thinking


def _discover_vllm(client: LLMClient) -> tuple[str | None, str | None]:
    plain = thinking = None
    for i in client.list_models_full('vllm'):
        if i.capabilities.get('completion') is False or 'embed' in i.id:
            continue
        if i.capabilities.get('thinking'):
            thinking = thinking or i.id
        else:
            plain = plain or i.id
    # A serving engine whose model thinks in its default template has no 'plain' one:
    # the thinking row serves the plain faces (their calls ride reasoning off).
    return plain or thinking, thinking


@dataclass
class Ctx:
    provider: str
    plain: str
    thinking: str | None
    client: LLMClient

    def model(self, thinking: bool = False) -> str:
        mid = self.thinking if thinking else self.plain
        if not mid:
            pytest.skip(f'{self.provider}: no {"thinking-capable" if thinking else "plain"} model resolved')
        return f'{self.provider}/{mid}'

    def info(self, thinking: bool = False):
        from llmkit.model_resolve import resolve
        return resolve(self.provider, self.model(thinking).split('/', 1)[-1])

    def _reasoning_default(self, thinking: bool, kw: dict) -> None:
        if self.provider == 'vllm' and 'reasoning' not in kw:
            # The qwen4 default template thinks for tens of thousands of tokens before
            # the first visible one: plain faces ride off, thinking faces ride the
            # profile's curated on rung (effort low).
            kw['reasoning'] = 'on' if thinking else 'off'

    def complete(self, messages, *, thinking: bool = False, **kw):
        m = self.model(thinking)
        self._reasoning_default(thinking, kw)
        return _call(self, m, lambda: self.client.complete(messages, model=m, **kw))

    def stream(self, messages, *, thinking: bool = False, **kw):
        m = self.model(thinking)
        self._reasoning_default(thinking, kw)
        return _call(self, m, lambda: list(self.client.complete_stream(messages, model=m, **kw)))

    def config(self) -> ClientConfig:
        # The cleartext serving engine rides its hatch through the config face too.
        extra = {'vllm': {'type': 'vllm', 'allow_insecure_http': True}} if self.provider == 'vllm' else None
        return ClientConfig(default_provider=self.provider, default_model=self.model(),
                            provider_configs=extra)

    def async_client(self) -> AsyncLLMClient:
        return AsyncLLMClient(config=self.config())

    def live(self, model: str, fn):
        """One arbitrary provider face through the suite's laws: budget
        gate, one-retry flake policy, ledger receipt."""
        return _call(self, model, fn)


@pytest.fixture(params=PROVIDERS)
def ctx(request):
    provider = request.param
    env = _KEY_ENV.get(provider)
    if env and not os.environ.get(env):
        pytest.skip(f'{provider}: {env} not set')
    if provider == 'vllm':
        client = LLMClient(config=ClientConfig(
            default_provider='vllm', default_model='vllm/x',
            provider_configs={'vllm': {'type': 'vllm', 'allow_insecure_http': True}}))
        try:
            plain, thinking = _discover_vllm(client)
        except (LLMKitError, httpx.HTTPError, OSError) as e:
            client.close()
            pytest.skip(
                f'vllm: serving engine not reachable ({type(e).__name__}: {str(e)[:100]})'
            )
    elif env:
        cands_p, cands_t = _candidates(provider, False), _candidates(provider, True)
        client = LLMClient(config=ClientConfig(
            default_provider=provider, default_model=f'{provider}/{(cands_p or cands_t or ["x"])[0]}'))
        try:
            plain = _first_answering(client, provider, cands_p)
            thinking = _first_answering(client, provider, cands_t)
        except LLMKitAuthError as e:
            client.close()
            pytest.skip(f'{provider}: key rejected ({type(e).__name__}: {str(e)[:100]})')
    else:
        client = LLMClient(config=ClientConfig(default_provider='ollama', default_model='ollama/x'))
        try:
            plain, thinking = _discover_ollama(client)
        except (LLMKitError, httpx.HTTPError, OSError) as e:
            client.close()
            pytest.skip(
                f'ollama: server not reachable ({type(e).__name__}: {str(e)[:100]})'
            )
    if not plain:
        client.close()
        pytest.skip(f'{provider}: no plain model resolved')
    c = Ctx(provider, plain, thinking, client)
    yield c
    client.close()


@pytest.fixture()
def wire_ctx():
    # The Responses wire's dedicated faces ride the suite's laws through the
    # same Ctx: discovery via _first_answering, ledger routing, retry, budget,
    # and the per-run receipt row are all shared.
    provider = 'openai-responses'
    env = _KEY_ENV.get(provider)
    if env and not os.environ.get(env):
        pytest.skip(f'{provider}: {env} not set')
    cands = _candidates(provider, False) + _candidates(provider, True)
    client = LLMClient(config=ClientConfig(
        default_provider=provider, default_model=f'{provider}/{(cands or ["x"])[0]}'))
    try:
        plain = _first_answering(client, provider, cands)
    except LLMKitAuthError as e:
        client.close()
        pytest.skip(f'{provider}: key rejected ({type(e).__name__}: {str(e)[:100]})')
    if not plain:
        client.close()
        pytest.skip(f'{provider}: no plain model resolved')
    c = Ctx(provider, plain, None, client)
    yield c
    client.close()


@pytest.fixture()
def gemini_media():
    # The media doors' dedicated faces (music, image, embeddings): the
    # shared laws ride (budget gate, one-retry flake policy, ledger
    # receipt) and the aimed rows resolve live by capability at call
    # time -- never hardcoded.
    provider = 'gemini'
    env = _KEY_ENV.get(provider)
    if env and not os.environ.get(env):
        pytest.skip(f'{provider}: {env} not set')
    client = LLMClient(config=ClientConfig(
        default_provider=provider, default_model=f'{provider}/x'))
    c = Ctx(provider, 'x', None, client)
    yield c
    client.close()


def pytest_collection_modifyitems(config, items):
    expr = config.getoption('markexpr') or ''
    if re.search(r'(?<!not )\blive\b', expr):
        return
    skip = pytest.mark.skip(reason='live suite: run with `pytest -m live tests/live` (spends real tokens)')
    for item in items:
        if item.get_closest_marker('live'):
            item.add_marker(skip)


def _ledger_row_for(nodeid: str):
    # Longest provider name first: the hyphenated wire's nodeids must not
    # land in the prefix provider's ledger row. The dedicated wire-faces
    # file carries no provider param: its nodeids ride the wire's row by
    # its file name.
    for p in sorted(PROVIDERS, key=len, reverse=True):
        if f'[{p}' in nodeid:
            return LEDGER.rows[p]
    if 'test_openai_responses_live' in nodeid:
        return LEDGER.rows['openai-responses']
    if 'test_gemini_media_live' in nodeid:
        return LEDGER.rows['gemini']
    return None


def pytest_runtest_logreport(report):
    row = _ledger_row_for(report.nodeid)
    if row is None:
        return
    if report.when == 'call' and report.passed:
        row.passed += 1
    elif report.skipped:
        row.skipped += 1
    elif report.failed:
        row.failed += 1


def pytest_terminal_summary(terminalreporter):
    if not any(r.calls for r in LEDGER.rows.values()):
        return
    w = terminalreporter.write_line
    w('')
    w('llmkit live smoke receipt (per provider: calls / passed / skipped / failed / tokens / cost)')
    for p, r in LEDGER.rows.items():
        w(f'  {p:10s} {r.calls:3d} calls  {r.passed:3d} passed  {r.skipped:3d} skipped  {r.failed:3d} failed  '
          f'{r.tokens:7d} tokens  ${r.cost:.4f}  models: {", ".join(sorted(r.models)) or "-"}')
    w(f'  total tokens {LEDGER.total_tokens} of budget {TOKEN_BUDGET}')
