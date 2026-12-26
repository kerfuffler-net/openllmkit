"""The Gemini media doors live face: one short music clip, one small
image, and the embeddings leg.

Real calls over the standard key path via the suite's shared laws (the
budget gate, the one-retry flake policy, the per-run receipt -- see
conftest.py). OFF by default -- the live suite never rides the declared
gate -- on demand: ``pytest -m live tests/live`` (this file alone:
``pytest -m live tests/live/test_gemini_media_live.py``). Aimed models
resolve live from the provider's listing by capability -- never
hardcoded, and the ids used are printed in the run receipt; a
withdrawn row (HTTP 404) is passed over, never picked and failed on.
Assertions are on shape and invariants, never on wording; generated
artifacts are never written to the tree by the battery (the run's
artifact face rides the run receipt instead). A transient face is
retried once, then skipped; a real assertion failure or an auth error
stays red.
"""
from __future__ import annotations

import pytest

from llmkit import (
    AUDIO_GENERATION_CAPABILITY, EMBED_CAPABILITY,
    IMAGE_GENERATION_CAPABILITY, LLMKitProviderError,
)

pytestmark = pytest.mark.live


def _rows(gemini_media, capability: str, prefer: str = '') -> list[str]:
    """Live listing rows carrying the capability: concrete serving ids
    (family prefixes compose through the resolution ladder; deprecated
    rows drop out). ``prefer`` sorts the cheaper class first ('lite'
    images, 'clip' music) without naming any one row."""
    rows = [i.id for i in gemini_media.client.list_models_full('gemini')
            if not i.deprecated and i.capabilities.get(capability, False)]
    rows.sort(key=lambda mid: (0 if (prefer and prefer in mid) else 1, mid))
    print(f'gemini {capability} candidates: {rows}')
    return rows


def _first_media(gemini_media, capability: str, prefer: str, fn):
    """First serving row that actually answers the media face: a
    withdrawn row (HTTP 404) passes over; a non-404 typed failure
    raises."""
    for mid in _rows(gemini_media, capability, prefer):
        model = f'gemini/{mid}'
        try:
            return model, gemini_media.live(model, lambda m=model: fn(m))
        except LLMKitProviderError as e:
            if getattr(e, 'status', None) == 404:
                continue
            raise
    pytest.skip(f'gemini: every {capability} row answered 404')


def test_live_music_clip(gemini_media):
    def clip(model: str):
        return gemini_media.client.generate_audio(
            'A two-bar lo-fi drum loop at 90 bpm', model=model)

    model, resp = _first_media(
        gemini_media, AUDIO_GENERATION_CAPABILITY, 'clip', clip)
    assert len(resp.media) == 1
    assert resp.media[0].media_type.startswith('audio/')
    assert resp.media[0].data
    assert isinstance(resp.usage, dict)


def test_live_small_image(gemini_media):
    def square(model: str):
        return gemini_media.client.generate_image(
            'A tiny 64x64 flat red square centered on a white background',
            model=model)

    model, resp = _first_media(
        gemini_media, IMAGE_GENERATION_CAPABILITY, 'lite', square)
    assert len(resp.media) == 1
    assert resp.media[0].media_type.startswith('image/')
    assert resp.media[0].data
    assert isinstance(resp.usage, dict)


def test_live_embeddings(gemini_media):
    for mid in _rows(gemini_media, EMBED_CAPABILITY):
        model = f'gemini/{mid}'
        try:
            vecs = gemini_media.live(
                model, lambda m=model: gemini_media.client.embed(
                    ['hello', 'world'], model=m))
        except LLMKitProviderError as e:
            if getattr(e, 'status', None) == 404:
                continue
            raise
        assert len(vecs) == 2
        assert len(vecs[0]) == len(vecs[1]) > 0
        assert all(isinstance(x, float) for x in vecs[0][:8])
        return
    pytest.skip('gemini: every embedding row answered 404')
