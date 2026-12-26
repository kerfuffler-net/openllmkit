"""Consumer data-dir load-and-use contract.

Pinned against the retired-row cleanup: a provider-retired model id
loses its exact/pricing rows in the bundle and falls to the family
guardrail (capabilities only, no pricing); the consumer-provided
table (ClientConfig.model_data_files) is the documented escape hatch
-- consumer-exact resolves over the bundled family rung and
resurrects the retired id's exact facts.
"""

from __future__ import annotations

import json
from pathlib import Path

import llmkit
from llmkit import ClientConfig, LLMClient
from llmkit.model_resolve import resolve as ladder_resolve

# An id whose exact row retires with the bundled cleanup while a
# family prefix stays live: the ladder must answer capabilities-only.
_RETIRED_ID = "gpt-4-turbo"
_RETIRED_PREFIXLESS_ID = "o4-mini-deep-research"


def _consumer_path(tmp_path: Path) -> str:
    src = Path(llmkit.__file__).parent / "data" / "openai_models.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    # The consumer's own table carries the retired model's facts
    # (the documented escape hatch): exact pricing + caps.
    data["models"][_RETIRED_ID] = {
        "context_window": 128000,
        "pricing": {"input_per_million": 10.0, "output_per_million": 30.0},
    }
    out = tmp_path / "consumer" / "openai_models.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return str(out)


def test_retired_ids_fall_past_exact_to_the_family_guardrail() -> None:
    for mid, family in (
        (_RETIRED_ID, "gpt-4"),
        (_RETIRED_PREFIXLESS_ID, "o4"),
    ):
        info = ladder_resolve("openai", mid, fetch_hook=None, consumer=None)
        assert info is not None and info.source == "bundled-family"
        assert info.raw["prefix"] == family
        assert info.raw["capabilities"]
        assert info.capabilities
        assert info.pricing is None and info.max_output_tokens is None


def test_consumer_data_loads_and_serves_the_retired_id(tmp_path) -> None:
    path = _consumer_path(tmp_path)
    cfg = ClientConfig(
        default_provider="mock",
        default_model="mock/test",
        model_data_files={"openai": [path]},
        # Containment by default: the absolute path rides under the
        # declared root (confine_model_data=False is the opt-out).
        model_data_dir=str(tmp_path),
    )
    client = LLMClient(config=cfg)
    consumer = client._consumer_data.get("openai")
    assert consumer is not None
    # USE face: consumer-exact outranks the bundled family rung, so
    # the consumer's exact row wins for the retired id.
    info = ladder_resolve(
        "openai", _RETIRED_ID, fetch_hook=None, consumer=consumer
    )
    assert info is not None and info.source == "consumer-exact"
    assert info.raw["pricing"]["input_per_million"] == 10.0
    assert info.raw["pricing"]["output_per_million"] == 30.0
