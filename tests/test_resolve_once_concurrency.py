"""concurrency (TOCTOU in
resolve_model_info). The resolve-once law: N concurrent first calls for the
same (provider, id) pay ONE fetch."""
import threading
import time

import llmkit


def test_resolve_model_info_is_single_flight(monkeypatch):
    from llmkit.model_resolve import ResolveOutcome

    calls = []

    def slow_resolve(prov, mid, **kw):
        calls.append(mid)
        time.sleep(0.2)
        return ResolveOutcome(info=None, degraded=False)

    monkeypatch.setattr("llmkit.model_resolve.resolve_outcome", slow_resolve)
    c = llmkit.LLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))
    ts = [threading.Thread(target=lambda: c.resolve_model_info("mock/x"))
          for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1


# -- Ollama fetch_model_info is single-flight per id -------

def test_ollama_fetch_model_info_is_single_flight():
    import httpx
    import respx
    from llmkit.providers.ollama.provider import OllamaProvider

    hits = []

    def slow_show(request):
        hits.append(1)
        time.sleep(0.2)
        return httpx.Response(200, json={"details": {}, "model_info": {}})

    with respx.mock:
        respx.post("http://x:11434/api/show").mock(side_effect=slow_show)
        p = OllamaProvider(base_url="http://x:11434")
        ts = [threading.Thread(target=lambda: p.fetch_model_info("same"))
              for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    assert len(hits) == 1
