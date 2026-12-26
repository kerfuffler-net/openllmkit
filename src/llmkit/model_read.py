"""llmkit.model_info_parse's execution half: the strict readers for
``data/{provider}_models.json`` -- every section parser and the
``_parse_file`` file walk the loader door runs, with the parser-private
block keys defined here (``_REASONING_*``); the row stamp rides the
leaf's ``SOURCE_BUNDLED_ROW``.

Imports the contracts upward from the leaf ``llmkit.model_info_parse``
(the data classes, the key allowlists, the capability
vocabulary, the boundary-safe matchers); the file-reading chain stays
``model_info -> model_catalog -> model_read -> model_info_parse`` and
the leaf keeps its zero-llmkit-imports law.
"""

from __future__ import annotations

import datetime
import math
import re

from collections.abc import Mapping
from typing import Any, Callable, NamedTuple

from llmkit.model_info_parse import (
    CAPABILITY_FIELDS,
    ERROR_TAXONOMY_KEYS,
    FAMILY_ROW_KEYS,
    MODEL_ENTRY_KEYS,
    PRICING_KEYS,
    PROVIDER_EXTRA_MODEL_KEYS,
    SCHEMA_VERSION,
    SOURCE_BUNDLED_ROW,
    STEP_KEYS,
    TIER_KEYS,
    TOP_LEVEL_KEYS,
    ModelInfo,
    ModelPricing,
    PricingStep,
    PricingTier,
    _family_of,
)



def _check_iso_date(
    value: object, where: str, *, field: str = "verified_at"
) -> None:
    """Row provenance: a strict YYYY-MM-DD date field.

    ``field`` names the checked column -- callers validate
    ``verified_at`` rows and ``effective_from`` rate steps with the
    one helper, and the messages must name the field they mean.
    """

    if (
        not isinstance(value, str)
        or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
    ):
        raise ValueError(
            f"{field} for {where} is {value!r}, expected an ISO date "
            "string YYYY-MM-DD"
        )
    try:
        datetime.date.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"{field} for {where}: {e}") from e


def _unknown_keys(
    keys: "Mapping[str, Any]", allowed: frozenset[str], where: str
) -> "ValueError | None":
    """Build the ValueError for unknown keys at *where*, or None."""
    bad = sorted(set(keys) - allowed)
    if not bad:
        return None
    return ValueError(f"{where}: unknown key(s) {bad}")



def _check_rates(
    rates: dict[str, Any], fields: tuple[str, ...], where: str
) -> None:
    """Rate members must be nonnegative finite numbers (the
    pricing family law); ``None`` = unset, legal."""
    for fname in fields:
        fval = rates.get(fname)
        if fval is not None and (
            not isinstance(fval, (int, float))
            or isinstance(fval, bool)
            or fval < 0
            or not math.isfinite(fval)
        ):
            raise ValueError(
                f"{where}.{fname} is {type(fval).__name__}, "
                f"expected a nonnegative finite number"
            )

def _parse_pricing_tiers(
    raw_tiers: Any, where: str
) -> tuple[PricingTier, ...]:
    """Parse the ``tiers`` list: long-context cliffs (schema v3).

    Validation law: entries are dicts under a strict allowlist;
    ``over_prompt_tokens`` a positive int (never bool); thresholds
    strictly ASCENDING (a duplicate is not ascending); rates
    nonnegative finite; ``input``+``output`` required (a cliff
    re-prices the full request, so a tier with no base rates is a
    data error).
    """
    if not isinstance(raw_tiers, list) or not raw_tiers:
        raise ValueError(f"{where}.tiers must be a non-empty list")
    tiers: list[PricingTier] = []
    prev_threshold: int | None = None
    for row in raw_tiers:
        if not isinstance(row, dict):
            raise ValueError(f"{where}.tiers entries must be dicts")
        _err = _unknown_keys(row, TIER_KEYS, f"{where}.tiers")
        if _err is not None:
            raise _err
        thr = row.get("over_prompt_tokens")
        if not isinstance(thr, int) or isinstance(thr, bool) or thr <= 0:
            raise ValueError(
                f"{where}.tiers over_prompt_tokens is {thr!r}, "
                f"expected a positive int"
            )
        if prev_threshold is not None and thr <= prev_threshold:
            raise ValueError(
                f"{where}.tiers must ascend by over_prompt_tokens "
                f"(got {prev_threshold} then {thr})"
            )
        prev_threshold = thr
        inp = row.get("input_per_million")
        outp = row.get("output_per_million")
        # Bind-then-check: mypy --strict does not carry .get() narrowing
        # across separate calls; the locals keep the required-rate law
        # visible to the type checker.
        if inp is None or outp is None:
            raise ValueError(
                f"{where}.tiers entries require input_per_million and "
                f"output_per_million (a cliff re-prices the full request)"
            )
        _check_rates(
            row,
            ("input_per_million", "output_per_million",
             "cached_input_per_million", "cache_write_per_million"),
            f"{where}.tiers",
        )
        tiers.append(PricingTier(
            over_prompt_tokens=thr,
            input_per_million=inp,
            output_per_million=outp,
            cached_input_per_million=row.get("cached_input_per_million"),
            cache_write_per_million=row.get("cache_write_per_million"),
        ))
    return tuple(tiers)

def _parse_pricing_steps(
    raw_steps: Any, where: str
) -> tuple[PricingStep, ...]:
    """Parse the ``rate_steps`` list: effective-date re-pricings.

    Validation law: entries are dicts under a strict allowlist;
    ``effective_from`` a strict ISO date (the _check_iso_date law);
    dates strictly ASCENDING (string compare on validated
    YYYY-MM-DD is date compare); rates nonnegative finite;
    ``input``+``output`` ride the base block when absent (a step is
    a patch); a step may carry its own
    ``tiers`` (the same tier law, namespaced under this step).
    """
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError(f"{where}.rate_steps must be a non-empty list")
    steps: list[PricingStep] = []
    prev_from: str | None = None
    for row in raw_steps:
        if not isinstance(row, dict):
            raise ValueError(f"{where}.rate_steps entries must be dicts")
        _err = _unknown_keys(row, STEP_KEYS, f"{where}.rate_steps")
        if _err is not None:
            raise _err
        eff = row.get("effective_from")
        # Type-narrowing guard: _check_iso_date raises on non-str too,
        # but mypy cannot see through a raising helper; the isinstance
        # check keeps the str guarantee visible for the date compare.
        if not isinstance(eff, str):
            raise ValueError(
                f"{where}.rate_steps effective_from is {eff!r}, "
                f"expected an ISO date string YYYY-MM-DD"
            )
        _check_iso_date(eff, f"{where}.rate_steps", field="effective_from")
        if prev_from is not None and eff <= prev_from:
            raise ValueError(
                f"{where}.rate_steps must ascend by effective_from "
                f"(got {prev_from} then {eff})"
            )
        prev_from = eff
        inp = row.get("input_per_million")
        outp = row.get("output_per_million")
        # A step is a patch (the PricingStep docstring law): absent
        # primary rates inherit the base block.
        # _check_rates still bounds every PRESENT rate nonnegative
        # finite (None = unset, legal).
        _check_rates(
            row,
            ("input_per_million", "output_per_million",
             "cached_input_per_million", "cache_write_per_million"),
            f"{where}.rate_steps",
        )
        tiers = (
            _parse_pricing_tiers(row["tiers"], f"{where}.rate_steps")
            if "tiers" in row else None
        )
        steps.append(PricingStep(
            effective_from=eff,
            input_per_million=inp,
            output_per_million=outp,
            cached_input_per_million=row.get("cached_input_per_million"),
            cache_write_per_million=row.get("cache_write_per_million"),
            tiers=tiers,
        ))
    return tuple(steps)


def _parse_pricing_block(
    raw_pricing: dict[str, Any], where: str
) -> ModelPricing:
    """Parse the schema-v3 pricing block: base rates + cache write
    + tiers + rate_steps.

    The allowlist and the pricing ``verified_at`` ISO check run in
    the caller (the entry parser); this is the rate/structure law
    -- one home for the pricing family.
    """
    _check_rates(
        raw_pricing,
        ("input_per_million", "output_per_million",
         "cached_input_per_million", "cache_write_per_million"),
        where,
    )
    tiers = (
        _parse_pricing_tiers(raw_pricing["tiers"], where)
        if "tiers" in raw_pricing
        else None
    )
    steps = (
        _parse_pricing_steps(raw_pricing["rate_steps"], where)
        if "rate_steps" in raw_pricing
        else None
    )
    return ModelPricing(
        input_per_million=raw_pricing.get("input_per_million"),
        output_per_million=raw_pricing.get("output_per_million"),
        cached_input_per_million=raw_pricing.get("cached_input_per_million"),
        cache_write_per_million=raw_pricing.get("cache_write_per_million"),
        tiers=tiers,
        rate_steps=steps,
    )

def _parse_model_entry(
    provider: str,
    model_id: str,
    entry: dict[str, Any],
    *,
    family_row: bool = False,
) -> ModelInfo:
    """Parse a single model entry from the bundled JSON.

    The expected shape::

        {
            "context_window": 1048576,                # int | None
            "capabilities": {                          # optional
                "completion": true,
                "tool_use": true,
                ...
            },
            "pricing": {                                # optional
                "input_per_million": 5.00,
                "output_per_million": 25.00,
                "cached_input_per_million": 1.25        # optional
            },
            "display_name": "Claude Opus 4.8",          # optional
            "tier": "flagship",                          # optional
            "deprecated": false                          # optional
        }

    Missing keys take defaults. Raises ``ValueError`` on type
    mismatches and on unknown keys (strict allowlist):
    the bundled JSON ships in the same wheel as the loader, so a
    typo'd key must fail the load, not silently degrade. The loader
    converts the ValueError to ``LLMKitConfigurationError`` (fail
    loud; a broken install never rides a degraded cache).
    """
    if not isinstance(entry, dict):
        raise ValueError(
            f"entry for {provider}/{model_id} is "
            f"{type(entry).__name__}, expected dict"
        )
    allowed = (FAMILY_ROW_KEYS if family_row else MODEL_ENTRY_KEYS) | (
        PROVIDER_EXTRA_MODEL_KEYS.get(provider, frozenset()))
    _err = _unknown_keys(entry, allowed, f"{provider}/{model_id}")
    if _err is not None:
        raise _err

    ctx = entry.get("context_window")
    if ctx is not None and (not isinstance(ctx, int) or isinstance(ctx, bool)):
        raise ValueError(
            f"context_window for {provider}/{model_id} is "
            f"{type(ctx).__name__}, expected int"
        )
    # A zero/negative window is unusable (cap math
    # divides by it; APIs reject it); refuse at load like
    # default_max_tokens.
    if ctx is not None and ctx <= 0:
        raise ValueError(
            f"context_window for {provider}/{model_id} must be a positive int, got {ctx}"
        )

    # Per-model default output-token cap (see ModelInfo field).
    dmt = entry.get("default_max_tokens")
    if dmt is not None and (not isinstance(dmt, int) or isinstance(dmt, bool)):
        raise ValueError(
            f"default_max_tokens for {provider}/{model_id} is "
            f"{type(dmt).__name__}, expected int"
        )
    # A zero or negative default cap would later be sent to the provider as the
    # output cap (an API error); refuse it at load like context_window and max_output_tokens.
    if dmt is not None and dmt <= 0:
        raise ValueError(
            f"default_max_tokens for {provider}/{model_id} must be a positive int, got {dmt}"
        )

    # The model's hard output limit (optional): clamps the calculated default cap.
    mot = entry.get("max_output_tokens")
    if mot is not None and (not isinstance(mot, int) or isinstance(mot, bool) or mot <= 0):
        raise ValueError(
            f"max_output_tokens for {provider}/{model_id} is "
            f"{mot!r}, expected a positive int"
        )

    caps: dict[str, bool] = {}
    raw_caps = entry.get("capabilities")
    if raw_caps is not None:
        if not isinstance(raw_caps, dict):
            raise ValueError(
                f"capabilities for {provider}/{model_id} is "
                f"{type(raw_caps).__name__}, expected dict"
            )
        # Capability keys are a PINNED VOCABULARY (CAPABILITY_FIELDS,
        # the one home above): a typo like "visionn" would otherwise
        # load silently while __post_init__ False-fills the real key.
        _err = _unknown_keys(
            raw_caps, frozenset(CAPABILITY_FIELDS),
            f"{provider}/{model_id} capabilities",
        )
        if _err is not None:
            raise _err
        for k, v in raw_caps.items():
            if not isinstance(v, bool):
                raise ValueError(
                    f"capabilities.{k} for {provider}/{model_id} "
                    f"is {type(v).__name__}, expected bool"
                )
            caps[k] = v

    if "verified_at" in entry:
        _check_iso_date(entry["verified_at"], f"{provider}/{model_id}")
    if "source" in entry and not isinstance(entry["source"], str):
        raise ValueError(
            f"source for {provider}/{model_id} is "
            f"{type(entry['source']).__name__}, expected str"
        )

    pricing: ModelPricing | None = None
    raw_pricing = entry.get("pricing")
    if raw_pricing is not None:
        if not isinstance(raw_pricing, dict):
            raise ValueError(
                f"pricing for {provider}/{model_id} is "
                f"{type(raw_pricing).__name__}, expected dict"
            )
        _err = _unknown_keys(
            raw_pricing, PRICING_KEYS, f"{provider}/{model_id} pricing"
        )
        if _err is not None:
            raise _err
        if "verified_at" in raw_pricing:
            _check_iso_date(
                raw_pricing["verified_at"], f"{provider}/{model_id} pricing"
            )
        # The full pricing block -- base rates, cache
        # write, tiers, rate_steps -- parses through
        # the one home (allowlist + verified_at above; the
        # rate/structure law lives in _parse_pricing_block).
        pricing = _parse_pricing_block(
            raw_pricing, f"{provider}/{model_id} pricing"
        )

    display_name = entry.get("display_name", model_id)
    # display_name feeds display surfaces; a non-str
    # would crash there. Refuse at load like tier.
    if not isinstance(display_name, str):
        raise ValueError(
            f"display_name for {provider}/{model_id} is "
            f"{type(display_name).__name__}, expected str"
        )
    tier = entry.get("tier", "")
    if not isinstance(tier, str):
        raise ValueError(
            f"tier for {provider}/{model_id} is "
            f"{type(tier).__name__}, expected str"
        )
    deprecated = entry.get("deprecated", False)
    if not isinstance(deprecated, bool):
        raise ValueError(
            f"deprecated for {provider}/{model_id} is "
            f"{type(deprecated).__name__}, expected bool"
        )

    behavioral: dict[str, bool | None] = {}
    for bkey in ("reasoning_model", "sampling_deprecated"):
        bval = entry.get(bkey)
        if bval is not None and not isinstance(bval, bool):
            raise ValueError(
                f"{bkey} for {provider}/{model_id} is "
                f"{type(bval).__name__}, expected bool"
            )
        behavioral[bkey] = bval
    rprof = entry.get("reasoning_profile")
    if rprof is not None and (not isinstance(rprof, str) or not rprof):
        raise ValueError(
            f"reasoning_profile for {provider}/{model_id} must be a "
            f"non-empty string"
        )
    if family_row:
        cplt = entry.get("complete", False)
        if not isinstance(cplt, bool):
            raise ValueError(
                f"complete for {provider}/{model_id} must be a bool"
            )

    return ModelInfo(
        id=model_id,
        provider=provider,
        family=_family_of(model_id),
        reasoning_model=behavioral["reasoning_model"],
        sampling_deprecated=behavioral["sampling_deprecated"],
        reasoning_profile=rprof,
        display_name=display_name,
        context_window=ctx,
        max_output_tokens=mot,
        default_max_tokens=dmt,
        capabilities=caps,
        pricing=pricing,
        tier=tier,
        deprecated=deprecated,
        source=SOURCE_BUNDLED_ROW,
        raw=entry,
    )


def _parse_defaults(
    raw: dict[str, Any], provider: str, *, required: bool = True
) -> dict[str, bool]:
    """Parse the REQUIRED top-level ``defaults`` block (schema 2): the explicit trust fallback for an unknown model id."""
    # Schema 2 capability ladder inputs.
    # `defaults` is REQUIRED: the trust fallback for an
    # unknown id is an explicit policy decision, not an
    # implicit code default (spec 050, "defaults").
    raw_defaults = raw.get("defaults")
    if raw_defaults is None and not required:
        # Consumer files: the trust fallback is the
        # bundle's; a consumer file need not declare its own block.
        return {}
    if not isinstance(raw_defaults, dict):
        raise ValueError(
            f"'defaults' is missing or not a dict for "
            f"{provider} (required in bundled files; "
            "a consumer file may omit it)"
        )
    defaults: dict[str, bool] = {}
    for k, v in raw_defaults.items():
        if isinstance(k, str) and k not in CAPABILITY_FIELDS:
            raise ValueError(
                f"defaults.{k!r} for {provider} is not a "
                f"known capability key (known: {sorted(CAPABILITY_FIELDS)})"
            )
        if not isinstance(k, str):
            # A non-string key never reaches the capability-key check
            # above: the message names the KEY's type, not the
            # value's.
            raise ValueError(
                f"defaults key {k!r} for {provider} "
                f"is {type(k).__name__}, expected str"
            )
        if not isinstance(v, bool):
            raise ValueError(
                f"defaults.{k!r} for {provider} "
                f"must be a bool"
            )
        defaults[k] = v
    return defaults


def _parse_families(raw: dict[str, Any], provider: str) -> list["ModelInfo"]:
    """Parse the optional ordered ``families`` list (schema 4, spec 050).

    Each row carries a ``prefix`` (required), any row field, and an optional
    ``complete`` bool (a complete row's capability set is exactly its
    ``capabilities``). File order is preserved; it breaks equal-prefix ties.
    Returned rows are ModelInfo objects with ``id`` = the prefix and the
    ``complete`` flag kept in ``raw``.
    """
    raw_rows = raw.get("families")
    if raw_rows is None:
        return []
    if not isinstance(raw_rows, list):
        raise ValueError(
            f"'families' is {type(raw_rows).__name__}, expected list for {provider}"
        )
    rows: list[ModelInfo] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError(
                f"families row is {type(row).__name__}, expected dict for {provider}"
            )
        p = row.get("prefix")
        if not isinstance(p, str) or not p:
            raise ValueError(
                f"families row missing a non-empty 'prefix' str for {provider}"
            )
        complete = row.get("complete", False)
        if not isinstance(complete, bool):
            raise ValueError(
                f"families row {p!r} 'complete' for {provider} must be a bool"
            )
        rows.append(_parse_model_entry(provider, p, row, family_row=True))
    return rows


def _parse_error_taxonomy(raw: dict[str, Any], provider: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """Parse the optional ``error_taxonomy`` block (spec 050/090). Returns ``(billing_codes, billing_phrases)`` (lowercased); empty on absence."""
    # `error_taxonomy` (optional, spec 050/090):
    # provider error knowledge consumed by the shared
    # billing-detection algorithm. `billing_codes` is an
    # exact-match allowlist of structured error identifiers
    # (lowercased at parse time for case-insensitive
    # matching); `billing_phrases` is a tight-phrase list
    # for the error-message field. Absent block or absent
    # field defaults to empty (fail-toward-retryable with
    # zero configuration). Malformed shape fails the whole
    # load atomically, same as every other section.
    billing_codes: frozenset[str] = frozenset()
    billing_phrases: tuple[str, ...] = ()
    raw_taxonomy = raw.get("error_taxonomy")
    if raw_taxonomy is not None:
        if not isinstance(raw_taxonomy, dict):
            raise ValueError(
                f"'error_taxonomy' is "
                f"{type(raw_taxonomy).__name__}, expected "
                f"dict for {provider}"
            )
        _err = _unknown_keys(
            raw_taxonomy,
            ERROR_TAXONOMY_KEYS,
            f"{provider} error_taxonomy",
        )
        if _err is not None:
            raise _err
        raw_codes = raw_taxonomy.get("billing_codes", [])
        if not isinstance(raw_codes, list) or not all(
            isinstance(c, str) and c.strip() for c in raw_codes
        ):
            raise ValueError(
                "error_taxonomy.billing_codes must be a "
                f"list of non-blank strings for {provider}"
            )
        # The boundary normalizes both sides: the probe lowercases and
        # strips (is_billing_signal), so the vocabulary must arrive
        # spaced-out clean or the exact match lies.
        billing_codes = frozenset(c.strip().lower() for c in raw_codes)
        raw_phrases = raw_taxonomy.get("billing_phrases", [])
        if not isinstance(raw_phrases, list) or not all(
            isinstance(p, str) and p.strip() for p in raw_phrases
        ):
            raise ValueError(
                "error_taxonomy.billing_phrases must be a "
                f"list of non-blank strings for {provider}"
            )
        # An empty phrase matches every message (``in`` is always
        # true): the strip runs before the non-blank gate above so a
        # padded blank can never ride through as a universal match.
        billing_phrases = tuple(p.strip().lower() for p in raw_phrases)
    return (billing_codes, billing_phrases)


_REASONING_BLOCK_KEYS = frozenset(
    {"effort_template", "budget_template", "budget_min", "default_profile", "profiles"}
)
_REASONING_PROFILE_KEYS = frozenset({"levels", "off", "on", "max", "budget"})


def _parse_reasoning(raw: dict[str, Any], provider: str) -> dict[str, Any] | None:
    """Parse the optional top-level ``reasoning`` block (spec 050/110):
    the provider's native request templates and the named profiles rows
    point at via ``reasoning_profile``. None on absence."""
    blk = raw.get("reasoning")
    if blk is None:
        return None
    where = f"{provider} reasoning"
    if not isinstance(blk, dict):
        raise ValueError(f"{where} is {type(blk).__name__}, expected dict")
    _err = _unknown_keys(blk, _REASONING_BLOCK_KEYS, where)
    if _err is not None:
        raise _err
    profiles = blk.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"{where}.profiles must be a non-empty dict")
    for name, prof in profiles.items():
        pw = f"{where}.profiles.{name}"
        if not isinstance(prof, dict):
            raise ValueError(f"{pw} must be a dict")
        _err = _unknown_keys(prof, _REASONING_PROFILE_KEYS, pw)
        if _err is not None:
            raise _err
        for lvl in ("off", "on", "max"):
            ent = prof.get(lvl)
            if (
                not isinstance(ent, dict)
                or not isinstance(ent.get("native"), dict)
                or not isinstance(ent.get("exact"), bool)
            ):
                raise ValueError(
                    f"{pw}.{lvl} needs a 'native' dict and a bool 'exact'")
        if "budget" in prof and not isinstance(prof["budget"], bool):
            # The budget face is an offer flag (the shipped rows carry
            # booleans); reasoning.py reads it truthily, so a stray
            # non-bool would silently declare budget_tokens offered.
            raise ValueError(f"{pw}.budget must be a boolean offer flag")
        lv = prof.get("levels", [])
        if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
            raise ValueError(f"{pw}.levels must be a list of strings")
    for key in ("effort_template", "budget_template"):
        if key in blk and not isinstance(blk[key], dict):
            raise ValueError(f"{where}.{key} must be a dict")
    bmin = blk.get("budget_min", 0)
    if not isinstance(bmin, int) or isinstance(bmin, bool) or bmin < 0:
        raise ValueError(f"{where}.budget_min must be a non-negative int")
    dflt = blk.get("default_profile")
    if dflt is not None and dflt not in profiles:
        raise ValueError(f"{where}.default_profile {dflt!r} names no profile")
    return blk


def _check_profile_refs(
    rows: Any,
    reasoning: dict[str, Any] | None,
    provider: str,
    extra_profile_names_fn: "Callable[[], frozenset[str]] | None" = None,
) -> None:
    """The load-time reasoning_profile reference guard (spec 050).

    Every row's ``reasoning_profile`` must name a profile declared by its
    file's reasoning block, or a SHIPPED profile the runtime face can
    supply (a consumer row may reference the shipped block without
    embedding it). Unknown names raise ``ValueError``.
    """
    names = set((reasoning or {}).get("profiles", {}))
    # The shipped-profile face (spec 050, consumer data), lazily: a
    # consumer row may reference a SHIPPED profile without embedding
    # the shipped block (the runtime seam reads the shipped block as
    # the fallback), so the shipped names validate alongside the
    # file's own. The supplier runs only when the data demands the
    # face: construction must stay untouched by the process-wide
    # singleton's file machinery (the lazy-load pins ride on it).
    # Bundled loads never pass the supplier: a bundled row always
    # validates against its own file's block.
    shipped_face_used = False
    for row in rows:
        p = row.reasoning_profile
        if p is None or p in names:
            continue
        if not shipped_face_used and extra_profile_names_fn is not None:
            shipped_face_used = True
            names |= set(extra_profile_names_fn() or ())
        if p not in names:
            raise ValueError(
                f"{provider}/{row.id} reasoning_profile {p!r} names no profile "
                f"in the file's reasoning block")


class _ParsedFile(NamedTuple):
    """``_parse_file``'s return contract, named: the seven loader
    inputs every caller unpacks in this order. ``error_taxonomy``
    is the ``(billing_codes, billing_phrases)`` pair."""

    parsed: dict[str, "ModelInfo"]
    defaults: dict[str, bool]
    family_rows: list["ModelInfo"]
    error_taxonomy: tuple[frozenset[str], tuple[str, ...]]
    fallthrough: "int | None"
    minimum_cap: "dict[str, int] | None"
    reasoning: "dict[str, Any] | None"


def _parse_file(
    raw: dict[str, Any],
    provider: str,
    *,
    consumer: bool = False,
    extra_profile_names_fn: "Callable[[], frozenset[str]] | None" = None,
) -> _ParsedFile:
    """Parse one whole ``{provider}_models.json`` document.

    Top-level shape check, strict top-level key allowlist, schema
    version guard, model-entry parse, and the four section parsers.
    Raises ``ValueError`` on any malformed section; the loader
    converts it to ``LLMKitConfigurationError`` (fail loud on a
    broken install, never a silent degraded cache).
    """
    if not isinstance(raw, dict):
        raise ValueError(
            f"expected JSON object at top level, "
            f"got {type(raw).__name__}"
        )
    _err = _unknown_keys(raw, TOP_LEVEL_KEYS, f"{provider}")
    if _err is not None:
        raise _err

    # Schema version guard: a missing or mismatched version is a
    # hard error so a stale or future install is visible. Strict
    # type check (int only -- same atomic discipline as the field
    # checks below): a version gate that coerces is where version
    # skew enters first.
    version = raw.get("schema_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != SCHEMA_VERSION
    ):
        raise ValueError(
            f"schema_version is {version!r}, "
            f"expected {SCHEMA_VERSION} "
            f"(this llmkit version expects the "
            f"new structured shape; see "
            f"src/llmkit/model_info.py for the schema)"
        )

    # The file's own provider field must AGREE with the expected
    # provider (the filename-derived one): it decides which
    # per-provider extra-key allowlist applies, so a mismatched
    # declaration silently changes what parses instead of failing
    # loud. A wrong declaration is a hard error, never a rebind.
    declared = raw.get("provider")
    if declared is not None and declared != provider:
        raise ValueError(
            f"bundled file declares provider {declared!r} but is "
            f"loaded as {provider!r}; a mismatch is a hard error "
            f"(the per-provider schema depends on the load key)"
        )
    models = raw.get("models")
    if not isinstance(models, dict):
        raise ValueError(
            f"'models' is {type(models).__name__}, "
            f"expected dict"
        )

    parsed: dict[str, ModelInfo] = {}
    for model_id, entry in models.items():
        # The entry name is load-bearing surface (it names the model in
        # every downstream refusal): a non-string or empty key is an
        # unusable identity, refused at the door. json object keys are
        # always str -- this is a belt for callers that bypass the
        # JSON reader.
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(
                f"{provider}: model entry name must be a non-empty "
                f"string, got {model_id!r}"
            )
        parsed[model_id] = _parse_model_entry(
            provider, model_id, entry,
        )
    defaults = _parse_defaults(raw, provider, required=not consumer)
    family_rows = _parse_families(raw, provider)
    billing_codes, billing_phrases = _parse_error_taxonomy(raw, provider)
    reasoning = _parse_reasoning(raw, provider)
    if extra_profile_names_fn is None:
        supplier = None
    else:
        # One shipped-names materialization per file: both guard calls
        # share the memo, so a file with misses in the rows AND the
        # family rows consults the shipped face exactly once.
        memo: list[frozenset[str]] = []

        def supplier() -> frozenset[str]:
            if not memo:
                memo.append(extra_profile_names_fn() or frozenset())
            return memo[0]
    _check_profile_refs(
        parsed.values(), reasoning, provider,
        extra_profile_names_fn=supplier,
    )
    _check_profile_refs(
        family_rows, reasoning, provider,
        extra_profile_names_fn=supplier,
    )
    fallthrough = raw.get("fallthrough_max_tokens")
    if fallthrough is not None and (
        not isinstance(fallthrough, int) or isinstance(fallthrough, bool) or fallthrough <= 0
    ):
        raise ValueError(
            f"fallthrough_max_tokens for {provider} is {fallthrough!r}, expected a positive int"
        )
    # The route-keyed minimum output floor: {wire-provider-key:
    # floor} mapping, optional per file. The wire choice is the
    # model string [spec 116], so the floor keys by
    # route: an aliased key (openai-responses) resolves to this
    # bundle provider and reads its OWN spelling -- a missing
    # spelling means no floor, and a floor never applies to a
    # route that did not declare one. Values are the same strict
    # positive ints (bool excluded) as fallthrough_max_tokens.
    minimum_cap = raw.get("minimum_output_cap")
    if minimum_cap is not None:
        if not isinstance(minimum_cap, dict):
            raise ValueError(
                f"minimum_output_cap for {provider} is "
                f"{minimum_cap!r}, expected a route-keyed object"
            )
        validated: dict[str, int] = {}
        for route, floor in minimum_cap.items():
            if not isinstance(route, str) or not route:
                raise ValueError(
                    f"minimum_output_cap for {provider} carries the "
                    f"invalid route key {route!r}, expected a non-empty string"
                )
            if (
                not isinstance(floor, int)
                or isinstance(floor, bool)
                or floor <= 0
            ):
                raise ValueError(
                    f"minimum_output_cap for {provider} route {route!r} "
                    f"is {floor!r}, expected a positive int"
                )
            validated[route] = floor
        minimum_cap = validated
    return _ParsedFile(
        parsed,
        defaults,
        family_rows,
        (billing_codes, billing_phrases),
        fallthrough,
        minimum_cap,
        reasoning,
    )