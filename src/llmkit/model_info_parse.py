"""Bundled-JSON model-metadata data model.

Leaf module: the data classes (``ModelInfo`` / ``ModelPricing``),
the capability vocabulary, the provenance rungs, the schema
version and the strict key allowlists, the boundary-safe prefix
match. The reading faces (the section parsers and the ``_parse_file``
walk) live in the sibling reader ``model_read.py``, which imports
this module.

Zero llmkit imports: this module must stay a leaf (no circular
dependency with the loader).
"""

from __future__ import annotations

import copy

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterable, Mapping, TypeVar


# The fixed vocabulary of capability flags. New entries are added
# when a provider's native response surfaces a feature that
# doesn't fit any of these. Each flag is a bool; consumers can
# ask ``entry.capabilities.get("vision", False)`` and get a
# sensible default.
#
# The canonical and only location for the capability vocabulary.
CAPABILITY_FIELDS: tuple[str, ...] = (
    "completion",          # chat / text generation
    "vision",              # image input
    "embedding",           # produces embeddings
    "embed_images",        # local image embeddings (onnx provider, spec 106)
    "transcription",       # audio -> text (onnx provider, spec 106 v2;
                           #   ONNX's original spelling -- the CLI grades
                           #   it beside audio_transcribe)
    "tool_use",            # function / tool calling
    "thinking",            # extended thinking / reasoning
    "code_execution",      # can run code
    "structured_output",   # JSON-mode / schema-constrained output
    "audio_transcribe",    # audio input -> text (the transcribe door)
    "audio_speak",         # audio output (the speak/synthesis door)
    "pdf",                 # PDF input
    "image_output",        # generated-image bytes on the response face (spec 117)
    "image_edit",          # reference-image-constrained generation (the edit face)
    "audio_output",        # generated-audio bytes (the generate_audio door;
                           #   voice synthesis stays the audio_speak row)
)


# Current bundled-JSON schema version. Bump when the
# shape changes in a breaking way. The loader raises on any
# version other than this constant.
# Schema 2: capability inference moved to data -- the file
# now carries a `defaults` block and capability `prefixes` rows that
# the base provider class's inference ladder reads. Schema 1 files
# (no `defaults`, name-keyed `prefixes` dict only) are rejected --
# no compatibility shim is kept (spec 050).
# v3 added the pricing block -- tiers (per-request long-context
# cliffs), rate_steps (effective dates), cache_write_per_million;
# code and data ship as one unit. v4 -- the bundle is exact
# `models` rows plus ONE ordered `families` list
# (longest-prefix rows carrying any row field, incl. capabilities and
# `complete`). `caps_prefixes` and the name-keyed behavioral `prefixes`
# dict are gone; behavioral flags are ordinary row fields.
SCHEMA_VERSION: int = 4

# Strict key allowlists. The bundled JSON
# ships inside the same wheel as the loader, so there is no
# version-skew case that forward-compatible unknown keys would protect.
# A typo'd key (``context_widnow``, ``prcing``) must not load silently
# and degrade (no context window, no pricing) with no error anywhere.
# Unknown keys now fail the load atomically, naming the offender.
# `_meta` (file-level provenance: source/verified_at/pricing_promise,
# spec 050 "Pricing provenance") and `_note` (per-model
# verified/unverified status) are regular known keys -- no prefix
# special-casing.
TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "provider",
        "_meta",
        "defaults",
        "fallthrough_max_tokens",
        "minimum_output_cap",
        "families",
        "error_taxonomy",
        "reasoning",
        "models",
    }
)
MODEL_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "context_window",
        "default_max_tokens",
        "max_output_tokens",
        "capabilities",
        "pricing",
        "display_name",
        "tier",
        "deprecated",
        "_note",
        # Row provenance: optional, additive.
        "verified_at",
        "source",
        # Behavioral row fields (schema 4, spec 050): wire-format
        # decisions that ride the resolved row.
        "reasoning_model",
        "sampling_deprecated",
        # Names a profile in the file's top-level `reasoning` block.
        "reasoning_profile",
    }
)
# A `families` row: any row field plus the match key and `complete`.
FAMILY_ROW_KEYS: frozenset[str] = MODEL_ENTRY_KEYS | {"prefix", "complete"}
PRICING_KEYS: frozenset[str] = frozenset(
    {"input_per_million", "output_per_million", "cached_input_per_million",
     "cache_write_per_million", "tiers", "rate_steps", "verified_at"}
)
# The rate-set members shared by the base block, tiers, and rate_steps.
# cached/write stay optional (None = the documented
# degrade: bill at the input rate).
_RATE_SET_KEYS: frozenset[str] = frozenset(
    {"input_per_million", "output_per_million", "cached_input_per_million",
     "cache_write_per_million"}
)
TIER_KEYS: frozenset[str] = _RATE_SET_KEYS | {"over_prompt_tokens"}
STEP_KEYS: frozenset[str] = _RATE_SET_KEYS | {"effective_from", "tiers"}
ERROR_TAXONOMY_KEYS: frozenset[str] = frozenset(
    {"billing_codes", "billing_phrases"}
)

# Per-provider additions to MODEL_ENTRY_KEYS. The onnx provider reads
# its spec-106 task/io fields straight from the raw entry (task,
# io, task_config); they are not read by the loader itself and belong
# to no other provider, so they are allowed only in onnx_models.json
# rather than leaking into the global entry allowlist.
PROVIDER_EXTRA_MODEL_KEYS: dict[str, frozenset[str]] = {
    "onnx": frozenset({"task", "io", "task_config"}),
    # spec 112: reasoning-text return is a serve-time behavior (the
    # server's --reasoning-parser boot flag), not a canonical model
    # capability -- it rides the vllm row as a ModelInfo-level field
    # the include_reasoning guard reads (fail-closed without it).
    "vllm": frozenset({"reasoning_text"}),
}


# Boundary rule for capability prefix matching (schema 2).
# A prefix matches a model id only when the character immediately
# after it is one of these, or the id ends exactly at the prefix.
# `gpt-5` matches `gpt-5.5-2025-08-07` and `gpt-5` itself but NOT
# `gpt-50-future`; `o1` does NOT match `o10`. Single location for the
# whole library: the data files never repeat this set, and the
# consumers are the model_info loader and the OpenAI reasoning-prefix
# check (which imports it rather than keeping a copy; a drift here
# would silently route non-reasoning models to the wrong
# max_tokens key and cause OpenAI 400s). Spec 050, "boundary rule".
PREFIX_BOUNDARY_CHARS: frozenset[str] = frozenset("-./:")


# PROVENANCE vocabulary (one home, spec 050 -- the resolution ladder):
# where a row's claims came from. Consumers must be able to
# distinguish live server truth from a bundled snapshot from a family
# guess from consumer data. ``ModelInfo.source`` carries one of these
# (or "" when the row was constructed directly / via API translate).
# The per-row ``source`` keys in the data files are a separate,
# free-text provenance contract (citation prose) -- only these rung
# names ride the runtime vocabulary.
SOURCE_LIVE = "live"
SOURCE_BUNDLED_EXACT = "bundled-exact"
SOURCE_CONSUMER_EXACT = "consumer-exact"
SOURCE_BUNDLED_FAMILY = "bundled-family"
SOURCE_CONSUMER_FAMILY = "consumer-family"
# Not a rung: the defaults block supplied the capability set (the
# ladder's no-rung face). Named beside the rungs; the merge-decision
# faces (merged/default) live with the merge itself in model_resolve.
SOURCE_BUNDLED_DEFAULTS = "bundled-defaults"
# The bundled-file rows' vocabulary face: the reader (model_read.py)
# stamps it so the field holds ONLY the SOURCE_* vocabulary -- the data files'
# per-row ``source`` keys are citation prose and stay in raw.
SOURCE_BUNDLED_ROW = "bundled-row"


def _prefix_matches(prefix: str, model_id: str) -> bool:
    """Boundary-safe prefix match (see ``PREFIX_BOUNDARY_CHARS``)."""
    if not model_id.startswith(prefix):
        return False
    if len(model_id) == len(prefix):
        return True
    return model_id[len(prefix)] in PREFIX_BOUNDARY_CHARS


def _family_of(model_id: str) -> str:
    """The id's family: the segment before the first ``-`` (the whole id when untagged)."""
    return model_id.split("-", 1)[0] if "-" in model_id else model_id


@dataclass
class PricingTier:
    """One long-context cliff: absolute rates for requests whose
    prompt package exceeds ``over_prompt_tokens``.

    Research-grounded: all three providers price long-context
    PER-REQUEST -- a request over the threshold bills its ENTIRE
    package at these rates (OpenAI: "for the full request";
    Anthropic: "pays the higher prices even when part of its
    prompt is a cache hit"), never pro-rated. The basis is the
    full prompt package (our canonical ``input_tokens`` -- the
    Anthropic fold includes cache reads and writes).
    ``cached_input``/``cache_write`` stay optional: None bills
    that bucket at THIS tier's input rate (the documented
    degrade -- a tier's rate set is self-contained).
    """
    over_prompt_tokens: int
    input_per_million: float
    output_per_million: float
    cached_input_per_million: float | None = None
    cache_write_per_million: float | None = None


@dataclass
class PricingStep:
    """One effective-date re-pricing: absolute rates from
    ``effective_from`` (a strict YYYY-MM-DD string).

    Gemini publishes fixed date steps ("$4.00
    starting December 1, 2026"); OpenAI's promo language is soft
    (the snapshot + refresh doctrine covers it). ``None`` members
    inherit the base block (a step is a patch); a step may carry
    its own ``tiers`` for its period.
    """
    effective_from: str
    input_per_million: float | None = None
    output_per_million: float | None = None
    cached_input_per_million: float | None = None
    cache_write_per_million: float | None = None
    tiers: tuple[PricingTier, ...] | None = None


@dataclass
class ModelPricing:
    """Per-model pricing in USD per million tokens.

    The BASE rate set plus two optional axes (schema
    v3): ``tiers`` (long-context cliffs) and ``rate_steps``
    (effective dates). Base fields default to ``None``; the table
    membership law is :attr:`complete` (both base rates present).

    ``cache_write_per_million`` is the short-duration cache-WRITE
    rate (a premium: 1.25x base input at all three providers).
    None = creation tokens ride inside the prompt package at the
    input rate (the documented degrade; OpenAI/Gemini usage carries
    no write tokens, so the field bills only where usage can).

    Source: provider pricing pages (bundled in the shipped JSON;
    refreshed per release).
    """
    input_per_million: float | None = None
    output_per_million: float | None = None
    cached_input_per_million: float | None = None
    cache_write_per_million: float | None = None
    tiers: tuple[PricingTier, ...] | None = None
    rate_steps: tuple[PricingStep, ...] | None = None

    @property
    def complete(self) -> bool:
        """Both base rates present -- the pricing-table membership
        law (the table carries the ModelPricing object itself).
        """
        return (
            self.input_per_million is not None
            and self.output_per_million is not None
        )


@dataclass
class ModelInfo:
    """Canonical model metadata.

    A single provider's ``list_models_full()`` returns a list of
    these. The shape is fixed; new fields go in ``raw`` until we
    decide to promote them.

    ``tier`` and ``deprecated`` are read from the bundled JSON
    (``*_models.json``) and exposed to consumers (the ``cli /models``
    command can filter deprecated models). ``pricing`` is a
    :class:`ModelPricing` (schema v3: base rates, cache
    write, tiers, rate_steps). All
    other fields (``family``, ``max_output_tokens``,
    ``display_name``) are unchanged. ``__post_init__`` still
    fills missing capability keys with ``False`` so consumers
    can call ``info.capabilities.get("vision", False)`` without
    an explicit membership check.
    """
    id: str
    provider: str
    family: str = ""
    display_name: str = ""
    context_window: int | None = None
    max_output_tokens: int | None = None
    # The library's chosen default output-token cap
    # for this model, distinct from the model's hard output cap. Read from
    # the bundled JSON ``default_max_tokens``; ``None`` means the row does
    # not carry one. Providers never pick per-provider fallbacks: the
    # output cap is computed in ONE place (llmkit.output_cap, spec 050)
    # from the resolved row, and every provider ships a cap.
    default_max_tokens: int | None = None
    capabilities: dict[str, bool] = field(default_factory=dict)
    pricing: ModelPricing | None = None
    tier: str = ""
    deprecated: bool = False
    # Behavioral row fields (schema 4, spec 050). Tri-state: None = no
    # rung declared it (the field-by-field merge needs absent != False).
    reasoning_model: bool | None = None
    sampling_deprecated: bool | None = None
    reasoning_profile: str | None = None
    # PROVENANCE [the resolution ladder]: where this row's claims
    # came from. The dataclass's own
    # raw-until-promoted law exercised deliberately: consumers
    # must be able to distinguish live server truth from a
    # bundled snapshot from a family guess from consumer data
    # (e.g. a consumer's auto-grant requires model_max to be a
        # real claim, never a guess). Vocabulary (one home, spec
    # 050): "live" | "bundled-exact" | "consumer-exact" |
    # "bundled-family" | "consumer-family" | "bundled-row" |
    # "" (constructed directly / API translate -- the historical
    # default). The runtime vocabulary lives in the SOURCE_*
    # constants above (one home). The data files' per-row
    # ``source`` keys are the files' own citation prose (loaded
    # verbatim into raw), NOT this field: the reader
    # (model_read.py) stamps every bundled-file row
    # SOURCE_BUNDLED_ROW.
    source: str = ""
    # When a live fetch produced this row (ISO 8601, the
    # client's clock); None for every other source. Server
    # truth drifts -- a stale live row is distinguishable from
    # a fresh one only if the stamp rides the row.
    fetched_at: str | None = None
    # Per-field provenance (spec 050): field name -> the rung (or
    # the composite face the merge itself declares: a merged OR, a
    # defaulted name, a live overlay) that supplied it.
    # ``source`` stays the headline (top contributing rung); this is the detail.
    field_sources: dict[str, str] = field(default_factory=dict)
    # The live API's capability verdict (spec 050): what the
    # provider's own listing declared (None when the row carries no
    # verdict) and whether that set replaces the bundled ladder
    # (True, mode B) or overlays it key by key (False). ``raw``
    # keeps the provider payload verbatim. A composed/resolved row
    # carries None here: compose() consumes the verdict to merge rung
    # 0's capabilities and does not re-set the field on its output.
    api_caps: dict[str, bool] | None = None
    api_caps_exhaustive: bool = False
    # RUNTIME-ONLY (spec 050 consumer face): the composing consumer's
    # top-level ``reasoning`` block, stamped by compose() when a
    # consumer rung contributed — consumer-defined profiles resolve
    # against it, shadowing shipped profile names, with the shipped
    # block as the fallback. NEVER parsed from any file: the strict
    # loader's key allowlists do not carry the name, so a file
    # declaring the field refuses loud. None on bundled-only answers.
    consumer_reasoning_block: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Ensure all known capability keys are present (default
        # False). Makes the render function's life easier and
        # gives consumers a stable shape to query. The fill runs
        # on a private copy: setdefault on a caller-held dict
        # would leak the default rows into it (aliasing).
        self.capabilities = {
            **{key: False for key in CAPABILITY_FIELDS},
            **self.capabilities,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict. Useful for JSON dumps and tests."""
        # asdict is the one representation: no hand-maintained key
        # list to drift against the dataclass -- pricing and every
        # promoted dataclass field serialize through it.
        return asdict(self)


def _deep_copy_plain(obj: Any) -> Any:
    """Deep-copies a JSON-oid payload (dicts, lists, tuples, atoms)
    without deepcopy's generic dispatch machinery; anything not
    plain still rides ``copy.deepcopy`` per leaf, so exotic values
    (custom objects) copy exactly as before."""
    if type(obj) is dict:
        return {
            _deep_copy_plain(k): _deep_copy_plain(v)
            for k, v in obj.items()
        }
    if type(obj) is list:
        return [_deep_copy_plain(v) for v in obj]
    if type(obj) is tuple:
        return tuple(_deep_copy_plain(v) for v in obj)
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return copy.deepcopy(obj)


def private_info_copy(
    row: ModelInfo,
    *,
    source: str | None = None,
) -> ModelInfo:
    """The ONE private-copy home: a caller-owned copy of a
    ``ModelInfo`` that shares NOTHING mutable with the row it
    came from -- capabilities (dict), raw (deepcopy), pricing (a
    mutable ModelPricing with mutable tiers/rate_steps lists),
    api_caps (the live verdict dict), field_sources (a plain
dict) and the consumer reasoning stamp (a plain dict) are copied
    per their shapes; every other field is scalar and
rides the replace. ONE home
    matters: a mutable field added to ModelInfo is a field every
    live cache copies here, not once per implementation.
    ``source`` re-stamps the copy's provenance (the consumer
    exact/family lookups).
    """
    kwargs: dict[str, Any] = {}
    if source is not None:
        kwargs["source"] = source
    return replace(
        row,
        capabilities=dict(row.capabilities),
        raw=_deep_copy_plain(row.raw),
        pricing=copy.deepcopy(row.pricing) if row.pricing is not None else None,
        field_sources=dict(row.field_sources),
        api_caps=dict(row.api_caps) if row.api_caps is not None else None,
        consumer_reasoning_block=(
            copy.deepcopy(row.consumer_reasoning_block)
            if row.consumer_reasoning_block is not None else None
        ),
        **kwargs,
    )

_RowT = TypeVar("_RowT")


def longest_prefix_match(
    scan_key: str,
    tables: Iterable[Mapping[str, _RowT]],
) -> tuple[str, _RowT] | None:
    """THE boundary-safe longest-prefix-wins scan. The visible
    consumer is llmkit.client.base's consumer-tables family step; the
    bundled family fallback and the other prefix scans walk
    inline twin loops of this matcher.

    Iterates each table's keys in order and keeps the longest key
    that matches *scan_key* at a boundary (``_prefix_matches`` +
    ``PREFIX_BOUNDARY_CHARS`` -- the single matcher). Exact keys
    are skipped: an exact match is ``lookup``'s answer, never a
    family claim. A key of equal length never displaces an earlier
    claim (iteration order is precedence). Returns ``(key, value)``
    for the winning row, or ``None`` when nothing matches -- the
    honest-None step, never a guess.
    """
    best_key: str | None = None
    best_len = 0
    best_table: Mapping[str, _RowT] | None = None
    for table in tables:
        for key in table:
            if key == scan_key:
                continue   # exact matches are lookup()'s answer,
                            # never a family claim
            if len(key) <= best_len:
                continue
            if not _prefix_matches(key, scan_key):
                continue
            best_key = key
            best_len = len(key)
            best_table = table
    if best_key is None or best_table is None:
        return None
    return best_key, best_table[best_key]


__all__ = [
    "CAPABILITY_FIELDS",
    "FAMILY_ROW_KEYS",
    "ERROR_TAXONOMY_KEYS",
    "MODEL_ENTRY_KEYS",
    "ModelInfo",
    "ModelPricing",
    "PricingStep",
    "PricingTier",
    "PREFIX_BOUNDARY_CHARS",
    "PRICING_KEYS",
    "PROVIDER_EXTRA_MODEL_KEYS",
    "SCHEMA_VERSION",
    "SOURCE_BUNDLED_DEFAULTS",
    "SOURCE_BUNDLED_EXACT",
    "SOURCE_BUNDLED_FAMILY",
    "SOURCE_CONSUMER_EXACT",
    "SOURCE_CONSUMER_FAMILY",
    "SOURCE_LIVE",
    "TOP_LEVEL_KEYS",
    "_family_of",
    "_prefix_matches",
    "longest_prefix_match",
]
