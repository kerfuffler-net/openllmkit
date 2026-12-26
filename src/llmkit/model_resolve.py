"""The resolution ladder (spec 050): ``resolve()`` composes the provider live API, the bundled
rows and the consumer rows into one provenance-stamped answer, and ``ConsumerModelData`` loads a
consumer's own model files in the same bundled schema. Built on the pure lookup in ``llmkit.model_info``.
``compose()`` is the ONE merge: field by field, the first rung that declares a field wins
(spec 050); capabilities included. ``resolve_outcome()`` is the outcome door (the row plus
the degrade flag); ``resolve()`` is the row door (the row or None).
"""

from __future__ import annotations

import copy
import httpx
import logging
import json
import dataclasses
import datetime
from pathlib import Path
from typing import Any, Callable

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitProviderError,
)
from llmkit.model_info_parse import ModelInfo, private_info_copy
from llmkit.model_info_parse import (
    CAPABILITY_FIELDS,
    SOURCE_BUNDLED_DEFAULTS,
    SOURCE_BUNDLED_EXACT,
    SOURCE_BUNDLED_FAMILY,
    SOURCE_CONSUMER_EXACT,
    SOURCE_CONSUMER_FAMILY,
    SOURCE_LIVE,
)
from llmkit.model_read import _parse_file
from llmkit.model_info import get_lookup
from llmkit.model_info_parse import ModelPricing, _prefix_matches

# Provenance faces no single rung supplies (spec 050): the OR-merged
# deprecated flag and the defaulted display name are merge decisions
# made here -- their field_sources entries name the face, not a rung.
SOURCE_MERGED = "merged"
SOURCE_DEFAULT = "default"


_log = logging.getLogger("llmkit.model_resolve")

# The typed transport/decode net the hook boundary degrades on: the
# provider/transport error family plus the wire faces. The
# configuration, request, and lifecycle faces and bug-shaped errors
# fall through the net and propagate (a misconfigured hook is not an
# outage; a hook bug is not a transport failure) -- the caching
# caller owns their ERROR face and its no-live-data composition. One
# home: the request path's face classification (client/metadata.py)
# reads the same tuple, so the two faces can never drift.
_TRANSPORT_DECODE_NET = (
    LLMKitProviderError, httpx.HTTPError, json.JSONDecodeError,
    UnicodeDecodeError, OSError,
)


# =====================================================================
# THE RESOLUTION LADDER (spec 050). One
# process for EVERY provider fact: model metadata, capabilities,
# pricing. THE LADDER, in order: provider live API (when supported)
# -> bundled exact -> consumer exact -> bundled family -> consumer
# family -> honest loud None. lookup() stays PURE (bundled JSON,
# exact-only, its consumers unchanged); resolve() is the composing
# seam -- a NAMED ladder, never a hidden fallback (the no-fallbacks
# law). Every result is provenance-stamped (ModelInfo.source); a
# live row also carries fetched_at.
# =====================================================================


class ConsumerModelData:
    """Consumer-provided model metadata (spec 050).

    The same bundled-file schema (versioned per ``SCHEMA_VERSION``), validated by
    the SAME strict loader (``_parse_file``: top-level allowlist,
    schema-version guard, model-entry parse) -- consumer data is
    "clean and right" by the same law the bundled data obeys, or
    the construction fails loud. Per-INSTANCE by design (unlike
    the process-wide bundled singleton): two clients can carry
    different consumer data; gap-fill only -- a consumer row NEVER
    overrides a bundled EXACT row (the ladder interleaves consumer
    EXACT ahead of bundled FAMILY but behind bundled EXACT).

    A missing, unreadable or malformed file raises
    :class:`LLMKitConfigurationError` at construction, naming the file
    (fail loud, never a silently-half-loaded table).

    Paths are read exactly as given (no confinement here): they are the
    consumer's own configuration. The client loader confines by default:
    an absolute path without ``ClientConfig.model_data_dir`` refuses
    typed (``confine_model_data=False`` opts out); ``model_data_dir``
    confines every path to one directory (symlinks and ``..`` followed).
    """

    def __init__(self, provider: str, *paths: "Path | str") -> None:
        if not paths:
            raise LLMKitConfigurationError(
                "ConsumerModelData requires at least one JSON path"
            )
        self._tables: list[dict[str, ModelInfo]] = []
        # Schema 4: consumer `families` rows, file order.
        self._family_rows: list[ModelInfo] = []
        # Schema 4: the files' own top-level ``reasoning`` blocks,
        # file order (the runtime stamp's source; empty = no file
        # declares one).
        self._reasoning_blocks: list[dict[str, Any]] = []
        for path in paths:
            try:
                raw = json.loads(Path(path).read_text(encoding="utf-8"))
                parsed, _d, family_rows, _t, _f, _m, _r = _parse_file(
                    raw, provider, consumer=True,
                    extra_profile_names_fn=lambda: _shipped_profile_names(provider))
            except (OSError, TypeError, ValueError, RecursionError,
                    LLMKitConfigurationError) as e:
                # RecursionError rides the same malformed-file face: a
                # pathological consumer file blows the recursion limit
                # inside json.loads -- the construction fails loud typed.
                raise LLMKitConfigurationError(
                    f"ConsumerModelData: cannot load {str(path)!r}: {e}"
                ) from e
            # Same strict parse as the bundled files: schema guard +
            # section parsers. The caps_prefixes rows
            # are KEPT (capability gap-fill; the bundle's defaults
            # block stays the one trust fallback, so consumer files
            # need not declare one).
            self._tables.append(parsed)
            self._family_rows.extend(family_rows)
            if _r is not None:
                self._reasoning_blocks.append(_r)

    def reasoning_block(self) -> dict[str, Any] | None:
        """The consumer files' ``reasoning`` blocks, merged in file
        order — later files win shared profile names and every other
        top-level key — a fresh dict sharing nothing with the
        instance, or None when no file declares one. Data door for
        ``llmkit.reasoning`` beside the shipped block (spec 050): the
        merged block shadows shipped profile names; the shipped
        block stays the fallback for what the files leave
        undeclared."""
        if not self._reasoning_blocks:
            return None
        merged: dict[str, Any] = {}
        for blk in self._reasoning_blocks:
            for key, value in blk.items():
                if key == "profiles":
                    profiles = merged.setdefault("profiles", {})
                    profiles.update(value)
                else:
                    merged[key] = value
        return copy.deepcopy(merged)

    @staticmethod
    def _private_copy(row: "ModelInfo", source: str) -> "ModelInfo":
        """A caller-owned copy of an internal table row.

        The copy shares nothing mutable with the internal table
        (the shared private-copy home in model_info_parse): the
        exact/family lookups RE-stamp the source on the copy they
        hand out."""
        return private_info_copy(row, source=source)

    def exact(self, model_id: str) -> ModelInfo | None:
        """The consumer tables' exact entry, source-stamped. File
        order is precedence: the first table holding the key wins."""
        for table in self._tables:
            row = table.get(model_id)
            if row is not None:
                return self._private_copy(row, SOURCE_CONSUMER_EXACT)
        return None

    def family(self, model_id: str) -> ModelInfo | None:
        """The consumer table's boundary-safe longest-prefix entry
        (the shared matcher law; exact keys never claim family).
        Longest prefix wins across ALL files; equal lengths keep
        the earlier file's claim (order is precedence)."""
        row = self._match_family(model_id)
        if row is None:
            return None
        return self._private_copy(row, SOURCE_CONSUMER_FAMILY)

    def _match_family(
        self, model_id: str, with_models: bool = True,
    ) -> ModelInfo | None:
        """Longest boundary-safe prefix entry across the consumer
        tables; equal lengths keep the model row (the bundled tie
        law). with_models=True (the scalar family face) also answers
        from an exact ``models`` row naming the id as one of its
        variants (a model key is also a family for its tagged and
        dated variants, the bundled law); with_models=False (the
        capability face) answers ``families`` rows only."""
        best_row: ModelInfo | None = None
        for row in self._family_rows:
            # Exact keys never claim family (the shared matcher
            # law): the exact rung answers for the id itself.
            if row.id != model_id and _prefix_matches(row.id, model_id) and (
                best_row is None or len(row.id) > len(best_row.id)
            ):
                best_row = row
        best_model: ModelInfo | None = None
        if with_models:
            for table in self._tables:
                for key, sibling in table.items():
                    if key != model_id and _prefix_matches(key, model_id) and (
                        best_model is None or len(key) > len(best_model.id)
                    ):
                        best_model = sibling
        if best_model is not None and (
            best_row is None or len(best_model.id) >= len(best_row.id)
        ):
            return best_model
        return best_row

    def exact_capabilities(self, model_id: str) -> dict[str, bool] | None:
        """The first consumer table's declared capability block for the
        exact id (file order), or None."""
        for table in self._tables:
            row = table.get(model_id)
            if row is not None and (row.raw or {}).get("capabilities") is not None:
                return dict(row.raw["capabilities"])
        return None

    def family_capabilities(self, model_id: str) -> tuple[dict[str, bool], bool] | None:
        """The longest matching consumer family row's capability block as
        ``(block, complete)``, or None."""
        row = self._match_family(model_id, with_models=False)
        if row is not None and (row.raw or {}).get("capabilities") is not None:
            return dict(row.raw["capabilities"]), bool(row.raw.get("complete"))
        return None


# Non-scalar ModelInfo fields the scalar merge loop skips: the
# provenance columns the ladder stamps itself after the merge, the
# mutable bags that merge whole from the rung rows' raw payload, and
# the capability-verdict carriers the merge reads directly.
_SCALAR_FIELDS_EXCLUDED = frozenset((
    "id", "provider", "capabilities", "deprecated", "source",
    "fetched_at", "field_sources", "api_caps", "api_caps_exhaustive",
    "consumer_reasoning_block", "raw",
))

# The scalar-merge contract, named in one editable place: exactly
# these ModelInfo fields participate in the first-declared-rung
# loop below. Curated rather than derived (fields minus excluded)
# because derivation checks only that the sets partition -- here
# the membership itself IS the contract a maintainer edits.
_SCALAR_FIELDS = (
    "family",
    "display_name",
    "context_window",
    "max_output_tokens",
    "default_max_tokens",
    "pricing",
    "tier",
    "reasoning_model",
    "sampling_deprecated",
    "reasoning_profile",
)

# Import-time fires (not asserts -- python -O keeps them): the
# curated scalar set and the exclusion set must partition the
# dataclass's fields in all three directions -- double-named,
# never-named, and a scalar name that is no ModelInfo field at
# all. The drift names itself here instead of silently falling
# out of the ladder's scalar merge (or failing later at the
# merge loop's getattr).
_partition_drift = [
    f"{name}: named by both the scalar set and the exclusion set"
    for name in _SCALAR_FIELDS
    if name in _SCALAR_FIELDS_EXCLUDED
] + [
    f"{name}: named by neither the scalar set nor the exclusion set"
    for name in (f.name for f in dataclasses.fields(ModelInfo))
    if name not in _SCALAR_FIELDS_EXCLUDED
    and name not in _SCALAR_FIELDS
] + [
    f"{name}: named by the scalar set but not a ModelInfo field"
    for name in _SCALAR_FIELDS
    if name not in (f.name for f in dataclasses.fields(ModelInfo))
]
if _partition_drift:
    # A code-consistency failure at import, not a user-config error:
    # the RuntimeError spelling keeps it off the LLMKitConfiguration
    # bucket -- a caller hitting this face did not misconfigure
    # anything; the shipped ModelInfo fields and the curated sets
    # drifted apart inside the library.
    raise RuntimeError(
        "ModelInfo field partition drifted: " + "; ".join(_partition_drift)
    )


def _declared(value: Any) -> bool:
    """Whether a rung value declares its scalar field (first-declared-wins).

    A pricing object declares itself only with its base rates present
    (``ModelPricing.complete``): an all-None shell must not shadow the real
    table's pricing and zero every cost read (``None`` rates do not bill).
    Any other value declares when it is not ``None`` and not the empty
    string.
    """
    if isinstance(value, ModelPricing):
        return value.complete
    return value is not None and value != ""


def compose(
    provider: str,
    model_id: str,
    live: ModelInfo | None = None,
    *,
    consumer: ConsumerModelData | None = None,
    now: Callable[[], Any] | None = None,
) -> ModelInfo | None:
    """The one merge (spec 050): field by field, the first rung that
    declares a field wins. Rungs: live row, bundled exact, consumer
    exact, bundled family, consumer family; capabilities then fall to the
    bundle's ``defaults``. A live row carries its capability verdict in
    the ``api_caps`` field (+ ``api_caps_exhaustive``): an exhaustive set
    replaces the capability ladder, otherwise it overlays it key by key.
    ``source`` names the highest rung that contributed; None when no rung
    knows the id."""
    # The ladder machinery face: the composing seam tolerates an
    # unknown provider key (the silent-elsewhere law is owned by the
    # caller layers -- the client metadata fallback and the resolver's
    # unknown-to-NotSupported conversion); the public get_lookup door
    # stays strict.
    lookup = get_lookup(provider, allow_unknown=True)
    rungs: list[tuple[str, ModelInfo]] = []
    if live is not None:
        rungs.append((SOURCE_LIVE, live))
    b_exact = lookup.exact_row(model_id)
    b_tag = None
    if b_exact is None and ":" in model_id:
        # Tagged ids ("qwen3.8:27b") name a variant of a bundled base row:
        # a claim about a SIBLING, so it is family-grade, never exact.
        b_tag = lookup.exact_row(model_id.split(":", 1)[0])
    if b_exact is not None:
        rungs.append((SOURCE_BUNDLED_EXACT, b_exact))
    c_exact = consumer.exact(model_id) if consumer is not None else None
    if c_exact is not None:
        rungs.append((SOURCE_CONSUMER_EXACT, c_exact))
    b_family = lookup.family_lookup(model_id)
    if b_family is not None:
        # The tagged-id family tier runs on the FAMILY-GRADE rungs: family_lookup's
        # boundary-safe longest-prefix match is the more specific
        # face for a tagged id; the base-key row below supplies
        # only the fields the family row leaves undeclared.
        rungs.append((SOURCE_BUNDLED_FAMILY, b_family))
    if b_tag is not None:
        rungs.append((SOURCE_BUNDLED_FAMILY, b_tag))
    c_family = consumer.family(model_id) if consumer is not None else None
    if c_family is not None:
        rungs.append((SOURCE_CONSUMER_FAMILY, c_family))
    if not rungs:
        return None

    fields: dict[str, Any] = {}
    field_sources: dict[str, str] = {}
    for name in _SCALAR_FIELDS:
        for _src, row in rungs:
            val = getattr(row, name)
            if _declared(val):
                fields[name] = val
                field_sources[name] = _src
                break
    # deprecated ORs across rungs (spec 050 merge rule 3): any rung
    # declaring true wins -- one family sibling marks the model.
    fields["deprecated"] = any(r.deprecated for _s, r in rungs)
    # The OR merge is its own provenance face (deprecated is excluded
    # from the scalar loop above): the entry names the face, not a
    # rung.
    field_sources["deprecated"] = SOURCE_MERGED
    if "display_name" not in field_sources:
        # No rung declared a display name: the request's own id
        # becomes it, and the provenance names that face --
        # otherwise a provenance audit reads the absent entry as
        # unset rather than defaulted.
        fields.setdefault("display_name", model_id)
        field_sources["display_name"] = SOURCE_DEFAULT

    api_caps = live.api_caps if live is not None else None
    exhaustive = live.api_caps_exhaustive if live is not None else False
    if live is not None and api_caps is not None and not isinstance(api_caps, dict):
        # A verdict that is not a dict never coerces into one, in
        # either mode: the overlay arm would merge a sequence of
        # key-pairs or crash bare, and a composed row must never
        # re-attach a malformed verdict.
        raise LLMKitConfigurationError(
            f"{live.provider or 'live'} model {model_id!r}: the "
            "api_caps verdict must be a dict; refusing to fall "
            "back to bundled caps"
        )
    if live is not None and api_caps is not None:
        # The bundled and caller tables validate their capability
        # blocks against the pinned vocabulary (caps words, bool
        # values); the live verdict rides the same gate -- an unknown
        # word or a non-bool value refuses typed instead of silently
        # merging into the composed row. Bad entries render via
        # repr(), so a hand-constructed row's non-str key refuses
        # typed like every other malformed entry.
        _bad = sorted(
            repr(k) for k, v in api_caps.items()
            if k not in CAPABILITY_FIELDS or not isinstance(v, bool)
        )
        if _bad:
            raise LLMKitConfigurationError(
                f"{live.provider or 'live'} model {model_id!r}: "
                f"api_caps carries invalid entries: {', '.join(_bad)}"
            )
    if live is not None and exhaustive and api_caps is None:
        # A translate declared completeness without carrying its
        # verdict (the provider-translation contract of specs
        # 040/050): a missing frame never coerces into one. The
        # bundled fallback would re-attach caps the live API may
        # have ruled out; the typed refusal keeps the gap
        # discoverable.
        raise LLMKitConfigurationError(
            f"{live.provider or 'live'} model {model_id!r}: an "
            "exhaustive capability declaration must carry its "
            "api_caps frame; refusing to fall back to bundled caps"
        )
    if exhaustive and api_caps is not None:
        # The server's verdict, EMPTY set included: exhaustive=True with
        # no caps declares the model HAS none -- a falsy {} falling
        # through to the bundled ladder would re-attach capabilities
        # the API explicitly ruled out.
        caps = dict(api_caps)
        field_sources["capabilities"] = SOURCE_LIVE
    else:
        defaults = lookup.defaults()
        caps = dict(defaults)
        cap_src = SOURCE_BUNDLED_DEFAULTS
        b_block = (b_exact.raw or {}).get("capabilities") if b_exact is not None else None
        c_block = consumer.exact_capabilities(model_id) if consumer is not None else None
        if b_block is not None:
            caps = {**defaults, **b_block}
            cap_src = SOURCE_BUNDLED_EXACT
        elif c_block is not None:
            caps = {**defaults, **c_block}
            cap_src = SOURCE_CONSUMER_EXACT
        else:
            fam = lookup.family_capabilities(model_id)
            fam_src = SOURCE_BUNDLED_FAMILY
            if fam is None and consumer is not None:
                fam = consumer.family_capabilities(model_id)
                fam_src = SOURCE_CONSUMER_FAMILY
            if fam is not None:
                # The family tier runs before the base-key tag row:
                # family_capabilities' longest-prefix match is the
                # more specific face for a tagged id.
                caps = dict(fam[0]) if fam[1] else {**defaults, **fam[0]}
                cap_src = fam_src
            else:
                # No family row carries the id's capability block:
                # the family-grade rungs this merge already assembled
                # may still carry one (a dated or tagged variant of a
                # bundled MODEL row -- the pinned family law) -- walk
                # them and take the first block declared.
                for _fs, f_row in rungs:
                    if _fs != SOURCE_BUNDLED_FAMILY:
                        continue
                    fam_caps = (f_row.raw or {}).get("capabilities")
                    if fam_caps is not None:
                        caps = {**defaults, **fam_caps}
                        cap_src = SOURCE_BUNDLED_FAMILY
                        break
        field_sources["capabilities"] = cap_src
        if api_caps:
            caps.update(api_caps)
            # The overlay provenance names the FACE (the merged row's
            # api_caps field stays None -- the verdict was consumed
            # by the merge, not carried through).
            field_sources["api_caps_overlay"] = SOURCE_LIVE

    raw: dict[str, Any] = {}
    for _src, row in reversed(rungs):
        raw.update(row.raw or {})
    raw.pop("api_caps", None)
    raw.pop("exhaustive", None)
    source = rungs[0][0]
    fetched_at = None
    if live is not None:
        fetched_at = live.fetched_at or (
            now() if now is not None
            else datetime.datetime.now(datetime.timezone.utc).isoformat())
    composed = ModelInfo(
        id=(live.id if live is not None and live.id else model_id),
        provider=provider, capabilities=caps,
        source=source, fetched_at=fetched_at, raw=raw,
        field_sources=field_sources, **fields,
    )
    # The consumer reasoning block rides the ANSWERED row (spec 050
    # consumer face): when a consumer rung heads this merge, or
    # supplied the merged reasoning_profile (an advertised profile
    # carries its own block, or resolve would refuse what the merge
    # itself declared), the composing ConsumerModelData's merged block
    # stamps the row so resolve_reasoning reads consumer-defined
    # profiles. Consumer rows are pure gap-fill otherwise: a
    # bundled-exact-dominated merge is a bundled answer (no stamp; the
    # bundled ladder law keeps its pinned face). Bundled-only answers
    # carry None, and the stamp never touches the bundled singleton's
    # cached rows (it lands on the composed row, before the one
    # private-copy home below).
    if consumer is not None and (
        source in (SOURCE_CONSUMER_EXACT, SOURCE_CONSUMER_FAMILY)
        or field_sources.get("reasoning_profile")
        in (SOURCE_CONSUMER_EXACT, SOURCE_CONSUMER_FAMILY)
    ):
        composed.consumer_reasoning_block = consumer.reasoning_block()
    # compose() hands its terminal to callers, so it passes through the ONE
    # private-copy home like every other row door: no nested value in
    # raw/capabilities/pricing/field_sources may stay shared with an
    # internal table row.
    return private_info_copy(composed)


@dataclasses.dataclass(frozen=True)
class ResolveOutcome:
    """The result of one :func:`resolve_outcome` call: the composed
    row and whether the live fetch degraded. The caching caller reads
    ``degraded`` to keep a degraded row out of the cache, so the next
    call retries the live fetch.
    """
    info: ModelInfo | None
    degraded: bool


def resolve_outcome(
    provider: str,
    model_id: str,
    *,
    fetch_hook: Any = None,
    consumer: ConsumerModelData | None = None,
    now: Callable[[], Any] | None = None,
) -> ResolveOutcome:
    """THE RESOLUTION LADDER (spec 050): fetch the live row through
    ``fetch_hook`` (the provider's ``fetch_model_info``; None = not on
    the server), then :func:`compose` the rungs field by field, and
    return the :class:`ResolveOutcome` (the row plus the degrade flag).

    The hook boundary degrades on the typed transport/decode net:
    the provider/transport error family (:class:`LLMKitProviderError`
    and its subclasses) plus the wire faces (httpx transport errors,
    JSON and unicode decode errors, bare OS transport). The degrade
    is marked on the returned
    outcome: the caching caller reads ``degraded`` to keep a
    degraded row out of the cache, so the next call retries the live
    fetch.

    Everything outside that net -- the configuration, request, and
    lifecycle faces, programming-shaped errors (TypeError,
    AttributeError, KeyError, a bare ValueError, RuntimeError), and
    any other bare exception -- propagates: a hook bug is not a
    transport failure, a misconfigured hook is not an outage, and
    degrading either hides it as stale metadata. The hook contract
    is typed errors for transport and decode, bare errors for bugs.

    A hook raising its own BaseException still propagates. The
    outcome's ``info`` is None only when no rung knows the id.
    """
    live: ModelInfo | None = None
    degraded = False
    if fetch_hook is not None:
        try:
            live = fetch_hook(model_id)
        except _TRANSPORT_DECODE_NET as e:
            # The degrading catch is the typed transport/decode net:
            # the library's own error family plus the wire faces. A
            # typed LLMKitError logs plain (library taxonomy); the
            # wire faces log their stack so the cause is findable.
            # Bug-shaped errors fall through the net and propagate
            # bare (a hook bug is not a transport failure).
            _log.warning(
                "live model-info fetch for %r failed (%s: %s); "
                "degrading to bundled/consumer JSON only",
                model_id, type(e).__name__, e,
                exc_info=not isinstance(e, LLMKitError),
            )
            degraded = True
            live = None
    info = compose(provider, model_id, live, consumer=consumer, now=now)
    return ResolveOutcome(info=info, degraded=degraded)


def resolve(
    provider: str,
    model_id: str,
    *,
    fetch_hook: Any = None,
    consumer: ConsumerModelData | None = None,
    now: Callable[[], Any] | None = None,
) -> ModelInfo | None:
    """The row door: compose the ladder and return the row (or None
    when no rung knows the id). The degrade flag rides
    :func:`resolve_outcome` for the caching caller that keeps a
    degraded row out of the cache."""
    return resolve_outcome(
        provider, model_id,
        fetch_hook=fetch_hook, consumer=consumer, now=now,
    ).info


def _shipped_profile_names(provider: str) -> frozenset[str]:
    """The shipped bundle's profile names for *provider* — the
    consumer load guard's second face (a consumer row may reference a
    shipped profile without embedding the shipped block; the runtime
    seam reads the shipped block as the fallback). Empty when the
    provider ships no reasoning block."""
    # Data-door machinery face: the shipped-profile seam serves the
    # consumer load guard and the reasoning resolver, both of which
    # tolerate an unknown provider by contract (no profiles).
    shipped = get_lookup(provider, allow_unknown=True).reasoning_block()
    profiles = (shipped or {}).get("profiles")
    return frozenset(profiles) if isinstance(profiles, dict) else frozenset()


def reasoning_block(provider: str) -> dict[str, Any] | None:
    """The provider bundle's ``reasoning`` block (templates + named profiles),
    a copy, or None. Data door for ``llmkit.reasoning`` (spec 050/110);
    an unknown provider key composes empty -- the resolver converts
    its no-block face to ``LLMKitNotSupportedError``."""
    return get_lookup(provider, allow_unknown=True).reasoning_block()
