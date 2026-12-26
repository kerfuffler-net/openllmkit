"""Consumer-defined reasoning blocks (spec 050 consumer section).

A consumer drop file may define profiles in its own top-level
``reasoning`` block; the block rides the resolved row at runtime
(``consumer_reasoning_block``, a runtime-only stamp) so
``resolve_reasoning`` reads consumer profiles and they shadow the
shipped block's profile names. The shipped block stays the fallback:
rows referencing shipped profiles stay legal WITHOUT embedding the
shipped block in the file (the load-time guard unions the file-local
names with the shipped ones). The stamp is runtime-only: the strict
loader refuses the field name in files, bundled-only composed rows
carry None, and the shipped singleton's faces stay untouched.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.model_info import get_lookup
from llmkit.model_info_parse import SOURCE_BUNDLED_EXACT

if TYPE_CHECKING:
    from llmkit.model_resolve import ConsumerModelData


def _consumer(provider: str, tmp_path: Path, files: list[dict]) -> "ConsumerModelData":
    from llmkit.model_resolve import ConsumerModelData

    paths = []
    for i, doc in enumerate(files):
        p = tmp_path / f"drop{i}_{provider}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        paths.append(str(p))
    return ConsumerModelData(provider, *paths)


# ---------------------------------------------------------------------------
# (a) capture + the merged face, later files win


def test_consumer_blocks_capture_and_merge_later_file_wins(tmp_path):
    block1 = {
        "effort_template": {"reasoning_effort": "$effort"},
        "profiles": {
            "think": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": True}, "exact": True},
                "max": {"native": {"think": True}, "exact": True},
            },
        },
        "default_profile": "think",
    }
    block2 = {
        "profiles": {
            "think": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": "always"}, "exact": True},
                "max": {"native": {"think": "always"}, "exact": True},
            },
        },
        "default_profile": "think",
    }
    row = {
        "display_name": "Local Astra",
        "reasoning_profile": "think",
        "capabilities": {"completion": True, "tool_use": True},
    }
    c = _consumer("ollama", tmp_path, [
        {"schema_version": 4, "provider": "ollama", "reasoning": block1,
         "models": {"local-astra": row}},
        {"schema_version": 4, "provider": "ollama", "reasoning": block2,
         "models": {}},
    ])
    merged = c.reasoning_block()
    assert merged is not None
    assert merged["profiles"]["think"]["on"]["native"] == {"think": "always"}
    assert merged["default_profile"] == "think"
    # the consumer's face shares nothing mutable with a caller copy
    before = copy.deepcopy(merged)
    merged["profiles"]["think"]["on"]["native"]["think"] = "clobber"
    assert c.reasoning_block()["profiles"]["think"]["on"]["native"] == before["profiles"]["think"]["on"]["native"]


# ---------------------------------------------------------------------------
# (b) compose stamps the block when a consumer rung is on the ladder


def test_compose_stamps_consumer_block_and_bundled_only_carries_none(tmp_path):
    block = {
        "profiles": {
            "local-face": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": True}, "exact": True},
                "max": {"native": {"think": True}, "exact": True},
            },
        },
    }
    row = {
        "display_name": "Local Qwen",
        "reasoning_profile": "local-face",
        "capabilities": {"completion": True, "tool_use": True},
    }
    c = _consumer("ollama", tmp_path, [
        {"schema_version": 4, "provider": "ollama", "reasoning": block,
         "models": {"local-qwen": row,
                    # the bundled-exact dominance law: a consumer row on
                    # a bundled-exact id is gap-fill only, so the answer
                    # is a bundled row and carries no stamp
                    "qwen3.5": {"display_name": "Gap Fill"}}},
    ])
    from llmkit.model_resolve import compose

    stamped = compose("ollama", "local-qwen", consumer=c)
    assert stamped is not None
    assert stamped.consumer_reasoning_block is not None
    assert "local-face" in stamped.consumer_reasoning_block["profiles"]
    # bundled-only answers carry no consumer block
    unstamped = compose("ollama", "qwen3.8:27b", consumer=c)
    assert unstamped is not None
    assert unstamped.consumer_reasoning_block is None
    bare = compose("openai", "gpt-6.3-astra", consumer=None)
    assert bare is not None
    assert bare.consumer_reasoning_block is None
    # the gap-fill face: the bundled exact outranks the consumer rung,
    # the answer is a bundled row (source bundled-exact), no consumer stamp
    gapfill = compose("ollama", "qwen3.5", consumer=c)
    assert gapfill is not None
    assert gapfill.source == SOURCE_BUNDLED_EXACT
    assert gapfill.consumer_reasoning_block is None
    # the composed row's own copy shares nothing with the consumer tables
    stamped.consumer_reasoning_block["profiles"]["local-face"]["on"]["native"][
        "think"
    ] = "clobber"
    again = compose("ollama", "local-qwen", consumer=c)
    assert again.consumer_reasoning_block["profiles"]["local-face"]["on"][
        "native"
    ]["think"] is True


# ---------------------------------------------------------------------------
# (b) runtime-only field: never parsed from a file, never on the loader


def test_consumer_reasoning_block_is_runtime_only(tmp_path):
    row = {
        "display_name": "Sneaky",
        "consumer_reasoning_block": {"profiles": {}},
    }
    doc = {
        "schema_version": 4,
        "provider": "ollama",
        "models": {"sneaky": row},
    }
    p = tmp_path / "sneaky.json"
    p.write_text(json.dumps(doc), encoding="utf-8")

    from llmkit.model_resolve import ConsumerModelData

    with pytest.raises(LLMKitConfigurationError):
        ConsumerModelData("ollama", str(p))

    from llmkit.model_info_parse import ModelInfo, private_info_copy

    info = ModelInfo(id="x", provider="ollama")
    assert info.consumer_reasoning_block is None
    stamp = {"profiles": {"p": {}}}
    info.consumer_reasoning_block = stamp
    copy_row = private_info_copy(info)
    assert copy_row.consumer_reasoning_block == stamp
    assert copy_row.consumer_reasoning_block is not stamp


# ---------------------------------------------------------------------------
# (c) consumer profiles resolve at runtime and shadow shipped names


def test_consumer_profile_resolves_and_shadows_shipped(tmp_path):
    shadow = {
        "profiles": {
            # shadows the shipped ollama profile of the SAME name
            "think": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": "always"}, "exact": True},
                "max": {"native": {"think": "always"}, "exact": True},
            },
            # consumer-only name
            "local-face": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": "compact"}, "exact": True},
                "max": {"native": {"think": "compact"}, "exact": True},
            },
        },
    }
    row = {
        "display_name": "Local Shadow",
        "reasoning_profile": "local-face",
        "capabilities": {"completion": True, "tool_use": True},
    }
    shadow_row = {
        "display_name": "Local Thinks",
        "reasoning_profile": "think",
        "capabilities": {"completion": True, "tool_use": True},
    }
    c = _consumer("ollama", tmp_path, [
        {"schema_version": 4, "provider": "ollama", "reasoning": shadow,
         "models": {"local-shadow": row, "local-thinks": shadow_row}},
    ])
    from llmkit.model_resolve import compose
    from llmkit.reasoning import resolve_reasoning

    row_model = compose("ollama", "local-shadow", consumer=c)
    out = resolve_reasoning("ollama", "local-shadow", "on", row_model)
    assert out is not None
    assert out.native == {"think": "compact"}
    assert out.rung == row_model.source

    shadow_row_model = compose("ollama", "local-thinks", consumer=c)
    out2 = resolve_reasoning("ollama", "local-thinks", "on", shadow_row_model)
    assert out2 is not None
    assert out2.native == {"think": "always"}


# ---------------------------------------------------------------------------
# (c/d) a bare consumer row referencing a shipped profile loads and runs


def test_bare_consumer_row_uses_shipped_profile_without_embed(tmp_path):
    row = {
        "display_name": "Local Thinks Bare",
        "reasoning_profile": "think",
        "capabilities": {"completion": True, "tool_use": True},
    }
    c = _consumer("ollama", tmp_path, [
        {"schema_version": 4, "provider": "ollama",
         "models": {"local-bare": row}},
    ])
    from llmkit.model_resolve import compose
    from llmkit.reasoning import resolve_reasoning

    model = compose("ollama", "local-bare", consumer=c)
    assert model is not None
    # no shipped block in the file: the stamp carries none, shipped fills
    assert model.consumer_reasoning_block is None
    out = resolve_reasoning("ollama", "local-bare", "on", model)
    assert out is not None
    assert out.native == {"think": True}
    assert out.rung == model.source


# ---------------------------------------------------------------------------
# (d) the load-time guard: shipped names are legal without an embed


def test_load_guard_accepts_shipped_profile_names(tmp_path):
    from llmkit.model_read import _parse_file

    row = {
        "display_name": "Bare",
        "reasoning_profile": "think",
        "capabilities": {"completion": True},
    }
    doc = {
        "schema_version": 4,
        "provider": "ollama",
        "defaults": {"completion": True},
        "models": {"bare": row},
    }
    shipped = get_lookup("ollama").reasoning_block()
    assert shipped is not None
    extra = set((shipped.get("profiles") or {}).keys())
    parsed = _parse_file(doc, "ollama", consumer=True,
                         extra_profile_names_fn=lambda: frozenset(extra))
    assert "bare" in parsed.parsed

    # without the shipped face (bundled-load law): the own-block rule holds
    with pytest.raises(ValueError, match="names no profile"):
        _parse_file(doc, "ollama")

    # a consumer row naming NOTHING legal still refuses
    row2 = dict(row, reasoning_profile="nowhere")
    doc2 = dict(doc, models={"bare": row2})
    with pytest.raises(ValueError, match="names no profile"):
        _parse_file(doc2, "ollama", consumer=True,
                    extra_profile_names_fn=lambda: frozenset(extra))


# ---------------------------------------------------------------------------
# bundled faces byte-unchanged by the whole build


def test_bundled_rows_and_loader_unchanged():
    from llmkit.model_resolve import compose
    from llmkit.reasoning import resolve_reasoning

    model = compose("ollama", "qwen3.8:27b")
    assert model is not None
    assert model.consumer_reasoning_block is None
    out = resolve_reasoning("ollama", "qwen3.8:27b", "on", model)
    assert out is not None
    assert out.native == {"think": True}
    # a bundled row's reasoning_profile was always validated against its
    # own block: the strict loader never grew the field into its allowlists
    from llmkit.model_read import TOP_LEVEL_KEYS

    assert "consumer_reasoning_block" not in TOP_LEVEL_KEYS


def test_consumer_profile_rides_its_block_under_a_live_headline(tmp_path):
    # A consumer rung may supply reasoning_profile while the merge's
    # headline is another rung (live here): an advertised profile must
    # carry its block, or resolve refuses the profile the merge itself
    # declared.
    block = {
        "profiles": {
            "local-face": {
                "levels": ["off", "on", "max"],
                "off": {"native": {"think": False}, "exact": True},
                "on": {"native": {"think": "always"}, "exact": True},
                "max": {"native": {"think": "always"}, "exact": True},
            },
        },
    }
    row = {
        "display_name": "Live-headed consumer",
        "reasoning_profile": "local-face",
        "capabilities": {"completion": True, "tool_use": True},
    }
    c = _consumer("ollama", tmp_path, [
        {"schema_version": 4, "provider": "ollama", "reasoning": block,
         "models": {"local-live-x": row}},
    ])
    from llmkit.model_info_parse import ModelInfo
    from llmkit.model_resolve import resolve_outcome
    from llmkit.reasoning import resolve_reasoning

    live = ModelInfo(id="local-live-x", provider="ollama",
                     context_window=1000, source="live")
    merged = resolve_outcome("ollama", "local-live-x",
                     fetch_hook=lambda mid: live, consumer=c).info
    assert merged is not None
    assert merged.source == "live"
    assert merged.reasoning_profile == "local-face"
    assert merged.consumer_reasoning_block is not None
    out = resolve_reasoning("ollama", "local-live-x", "on", merged)
    assert out is not None
    assert out.native == {"think": "always"}
