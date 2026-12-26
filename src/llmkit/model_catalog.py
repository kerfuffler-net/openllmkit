"""The bundled-data era machinery for the model catalog.

One home in the reader chain (``model_info -> model_catalog ->
model_read -> model_info_parse``): the :class:`ModelInfoLookup` class, its
one-era :class:`_Loaded` record, the data-path confinement, the
load policy (absent/corrupt/refuse-degrade), and the
stub-declared no-bundle degrade probe.

``llmkit.model_info`` is the sealed public face: it re-exports
this module's names byte-stably and owns the per-provider
singleton doors (+ ``get_lookup`` and friends). The tests' read
patches (``llmkit.model_info.Path.read_text``) bind the
``pathlib.Path`` class object -- one object shared with this
module -- so a read fake fires on the era loader regardless of
which module imported ``Path``; the logger name stays
``"llmkit.model_info"`` (caplog pins attach to the name, not the
module).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitRequestError,
)
from llmkit.model_info_parse import (
    SOURCE_BUNDLED_FAMILY,
    ModelInfo,
    _prefix_matches,
    private_info_copy,
)
from llmkit.model_read import _parse_file

_log = logging.getLogger("llmkit.model_info")


# _family_candidates' sort-key priority hint: on a prefix-length
# tie a MODEL row answers before a FAMILY row (file order breaks
# the remaining ties).
FAMILY_ROW = 1
MODEL_ROW = 0


def _provider_declares_stub(provider: str) -> bool:
    """True iff the provider registry entry declares a no-bundle
    by-design state: capabilities.stub=True (registered-but-
    unimplemented providers) or capabilities.trusts_unknown_models
    (a provider that validates model names itself -- the test
    double).

    The registry is read lazily and defensively: model_info must not
    require the provider registry to load (import cycles, test
    harnesses that construct ModelInfoLookup directly), so ANY
    failure to resolve a declaration reads as "not a stub" (the
    strict side).
    """
    try:
        from llmkit.capabilities import capabilities_of
        from llmkit.providers import _populate_registry, PROVIDER_REGISTRY
    except (ImportError, AttributeError) as e:
        # Import cycles and constructed-in-test harnesses land here:
        # the designed face, quiet by design (debug keeps the trail).
        # A programming bug inside the imports themselves (a typo in
        # a symbol name) would also land here -- the two narrow
        # classes keep genuine bugs loud instead of confounded.
        _log.debug("provider registry unreadable (%s); stub probe stays strict for %r", e, provider)
        return False
    try:
        if not PROVIDER_REGISTRY:
            _populate_registry()
        cls = PROVIDER_REGISTRY.get(provider)
        if cls is None:
            # An unregistered key cannot be built by build_provider;
            # it exists only as a test/local double (or a not-yet-known
            # stub). The no-bundle expectation applies. A typo'd REAL
            # provider key is not the face this arm serves: build_provider
            # refuses it typed at the build door.
            return True
        caps = capabilities_of(cls)
        if caps is None:
            # capabilities_of returning None is not a "not a stub"
            # face -- the registry entry is broken, the same seam
            # the tuple arm below catches; treat it identically.
            # capabilities_of is externally callable: the None face
            # is reachable, this check is defense, not dead code.
            raise LLMKitError(
                f"capabilities_of({provider!r}) returned None"
            )
        return caps.stub or caps.trusts_unknown_models
    except Exception as e:
        # A REGISTERED provider whose declaration cannot be read
        # (broken capabilities_of, a populate that failed mid-loop):
        # the registry is broken, not absent. The strict False keeps
        # the absent-bundle fail-loud face, and the warn makes it
        # visible instead of confounded.
        _log.warning("stub declaration read failed for %r (%s); treating as implemented", provider, e)
        return False

_FLAG_NAMES = frozenset({"reasoning_model", "sampling_deprecated"})


@dataclasses.dataclass(frozen=True)
class _Loaded:
    """One loaded era of a provider's bundled model data.

    A reader binds the record once and reads one era's fields; a
    reload swaps the pointer, never the record's contents. The
    dict payloads are MappingProxyType-frozen at commit; every
    row hands out through the accessor-level private copies.
    """

    cache: Mapping[str, ModelInfo] = dataclasses.field(
        default_factory=lambda: MappingProxyType({}))
    family_rows: tuple[ModelInfo, ...] = ()
    defaults: Mapping[str, bool] = dataclasses.field(
        default_factory=lambda: MappingProxyType({}))
    error_taxonomy: tuple[frozenset[str], tuple[str, ...]] = (frozenset(), ())
    fallthrough_max_tokens: int | None = None
    minimum_output_cap: Mapping[str, int] | None = None
    reasoning: Mapping[str, Any] | None = None

class ModelInfoLookup:
    """Look up canonical model metadata for known model IDs.
    Each provider has a bundled JSON file at
    ``data/{provider}_models.json``. The file is loaded once on
    first access and cached in memory for the lifetime of the
        instance. An ABSENT file raises ``LLMKitConfigurationError``
    for a non-stub-declared provider and stays retryable for a
    stub-declared one (the next ``lookup()`` call re-attempts the
    load); a corrupt or schema-invalid file raises
    ``LLMKitConfigurationError`` (fail loud, never a silent degrade).

    The usage example lives at the sealed public face
    (``llmkit.model_info``), beside the singleton doors that
    hand back the process-wide instance.
    """

    def __init__(self, provider: str) -> None:
        # The constructor stays type-tolerant: the ladder's degrade
        # path builds lookups for test doubles and unresolvable
        # provider keys by design, and those faces answer through the
        # missing-file degrade ("bundled model data for X is
        # MISSING", warned once) -- a fatal constructor face would
        # break the honest-negative contract.
        self._provider = provider
        # ONE ERA AT A TIME: every derived table (the cache, family
        # rows, defaults, the billing taxonomy, the fallthrough cap,
        # the minimum output floor, the reasoning block) rides this
        # single immutable record; a reader binds it once and reads
        # one era's fields. The
        # _cache/_family_rows/... attribute names ride as read-only
        # properties over the pointer.
        self._loaded: _Loaded | None = None
        # A persistent load failure warns once, not once per lookup:
        # the last load-failure text is remembered here.
        self._load_warned: str | None = None
        self._lock = threading.Lock()

    # Read-only era properties: the _cache/_family_rows/... names
    # bind the one pointer (test faces and stragglers stay honest
    # against the CURRENT era; per-call readers bind it once).

    @property
    def _cache(self) -> Mapping[str, ModelInfo] | None:
        return self._loaded.cache if self._loaded else None

    @property
    def _family_rows(self) -> tuple[ModelInfo, ...] | None:
        return self._loaded.family_rows if self._loaded else None

    @property
    def _defaults(self) -> Mapping[str, bool] | None:
        return self._loaded.defaults if self._loaded else None

    @property
    def _error_taxonomy(self) -> tuple[frozenset[str], tuple[str, ...]] | None:
        return self._loaded.error_taxonomy if self._loaded else None

    @property
    def _fallthrough_max_tokens(self) -> int | None:
        return self._loaded.fallthrough_max_tokens if self._loaded else None

    @property
    def _minimum_output_cap(self) -> Mapping[str, int] | None:
        return (
            self._loaded.minimum_output_cap if self._loaded else None
        )

    @property
    def _reasoning(self) -> Mapping[str, Any] | None:
        return self._loaded.reasoning if self._loaded else None

    def _data_path(self) -> Path:
        """Path to the bundled JSON file for this provider.

        The provider key is interpolated into the filename. A malformed or
        malicious key (e.g. ``../../etc/x``) must not escape the data dir,
        so the joined result is validated to stay directly under
        ``data/`` AND to resolve to a file whose name equals the
        interpolated one (a key like ``openai/../anthropic`` would
        otherwise stay inside ``data/`` yet name another provider's
        bundle); any face raises :class:`LLMKitConfigurationError`
        (fail-closed) rather than reading the wrong or an arbitrary
        file.
        """
        if not self._provider:
            # An empty key interpolates to data/_models.json and
            # passes every containment check below: malformed-key,
            # fail loud like the traversal and cross-provider faces.
            # The key itself rides the message: a falsy non-string
            # (0, [], {}) reads the actual offending value, not a
            # literal empty string.
            raise LLMKitConfigurationError(
                f"invalid provider key {self._provider!r}: the provider "
                "key must name a bundle"
            )
        data_dir = Path(__file__).parent / "data"
        path = data_dir / f"{self._provider}_models.json"
        # Guard against path traversal and cross-provider reads in the
        # provider key: the resolved path must be a direct child of
        # data/, end in _models.json, AND carry the interpolated name --
        # an "openai/../anthropic" key would otherwise resolve to
        # another provider's bundle inside data/.
        try:
            resolved = path.resolve()
            data_dir_resolved = data_dir.resolve()
        except (OSError, ValueError) as e:
            raise LLMKitConfigurationError(
                f"invalid provider key {self._provider!r}: "
                f"cannot resolve data path ({e})"
            ) from e
        # A bundle FILE symlink resolves outside data/ (its parent becomes
        # the target's dir) -- the refusal is intended fail-closed
        # confinement of the bundled data root.
        if (
            resolved.parent != data_dir_resolved
            or resolved.name != f"{self._provider}_models.json"
        ):
            raise LLMKitConfigurationError(
                f"invalid provider key {self._provider!r}: escapes or "
                f"crosses the bundled data directory (the provider key "
                f"must be a plain bundle name)"
            )
        return resolved


    def _ensure_loaded(self) -> _Loaded:
        """Load the JSON file on first access, cache for reuse.

        Thread-safe: the fast path reads the era pointer ONCE into a
        local before the None check, so a concurrent :meth:`reload`
        (which swaps it under ``self._lock``) can never tear the check
        from the return -- a reader returns either the pre-reload
        record (fully published) or falls through to the locked load.
        An ABSENT file warns once and leaves the pointer ``None`` for
        a stub-declared provider (the next call retries) and raises
        ``LLMKitConfigurationError`` otherwise; a bundle that EXISTS
        but is corrupt always RAISES ``LLMKitConfigurationError``
        (a broken install fails loud, never silently degrades).

        The section parsing (schema check + sections) lives in
        :func:`llmkit.model_read._parse_file`; this method
        keeps the read (``Path.read_text`` -- tests monkeypatch
        ``llmkit.model_info.Path.read_text``) and the ATOMIC
        COMMIT: the whole era (cache, family rows, defaults, taxonomy,
        fallthrough, minimum output floor, reasoning) publishes in ONE
        pointer swap -- a
        reader binds either the previous record or the new one, never
        a torn mix of two eras.
        """
        loaded = self._loaded
        if loaded is not None:
            return loaded

        with self._lock:
            # Double-check after acquiring lock -- another thread
            # may have loaded while we waited (reads under the lock
            # cannot interleave with reload, which nulls under it).
            if self._loaded is not None:
                return self._loaded

            try:
                path = self._data_path()
                raw = json.loads(path.read_text(encoding="utf-8"))
                (
                    parsed,
                    defaults,
                    family_rows,
                    error_taxonomy,
                    fallthrough,
                    minimum_cap,
                    reasoning,
                ) = _parse_file(raw, self._provider)
                # Atomic commit: ONE pointer swap publishes the whole
                # era (cache, family rows, defaults, taxonomy,
                # fallthrough, minimum output floor, reasoning)
                # together -- a reader binds
                # either the previous record or this one, never a torn
                # mix of two eras. A malformed section fails the
                # entire load (empty cache, LLMKitConfigurationError,
                # no retry); the warn-and-retry face is the ABSENT-file
                # path alone (the next lookup call re-attempts the load).
                # The era freezes at commit: MappingProxyType views
                # make the cached payloads read-only process-wide; a
                # would-be in-place writer gets TypeError instead of
                # silently editing the shared era another consumer is
                # reading. Readers see no API change -- a view is a
                # Mapping; rows ride the accessor-level private
                # copies.
                loaded = _Loaded(
                    cache=MappingProxyType(parsed),
                    family_rows=tuple(family_rows),
                    defaults=MappingProxyType(defaults or {}),
                    error_taxonomy=error_taxonomy or (frozenset(), ()),
                    fallthrough_max_tokens=fallthrough,
                    minimum_output_cap=(
                        MappingProxyType(minimum_cap)
                        if minimum_cap is not None else None
                    ),
                    reasoning=(
                        MappingProxyType(reasoning)
                        if reasoning is not None else None
                    ),
                )
                self._load_warned = None
                self._loaded = loaded
                return loaded

            except FileNotFoundError as e:
                # An ABSENT bundled file is the by-design state ONLY
                # for stub-declared providers (capabilities.stub=True)
                # -- there it degrades with a warn-once per distinct
                # error and the next call retries. An implemented
                # provider with no bundle is a broken install and
                # fails loud here, the same side the corrupt-file
                # branch already raises: silent
                # capability/pricing/output-cap degrades are the
                # failure mode this split exists to prevent.
                if not _provider_declares_stub(self._provider):
                    raise LLMKitConfigurationError(
                        f"bundled model data for {self._provider} is "
                        f"MISSING ({path!r}); an implemented provider "
                        f"without its bundled data is a broken install "
                        f"(mock/stub providers are the only ones that "
                        f"legitimately run without a bundle)"
                    ) from e
                if self._load_warned != str(e):
                    self._load_warned = str(e)
                    _log.warning(
                        "could not load %s model info: %s "
                        "(will retry on next lookup; repeats of this "
                        "same failure are not logged again)",
                        self._provider,
                        e,
                    )
                # Stub: leave _cache as None so the next call retries.
            except (OSError, json.JSONDecodeError, ValueError, RecursionError) as e:
                # A bundle that EXISTS but is corrupt is a broken
                # install: fail loud. The silent degrade produced
                # silent capability/pricing/output-cap failures
                # downstream.
                raise LLMKitConfigurationError(
                    f"bundled model data for {self._provider} is "
                    f"broken and cannot load: {e}"
                ) from e
            return self._loaded or _Loaded()


    @staticmethod
    def _private_copy(info: ModelInfo) -> ModelInfo:
        # The cache is shared process-wide; every row handed to a
        # caller is a private copy (the shared home builds it).
        return private_info_copy(info)

    def lookup(self, model_id: str) -> ModelInfo | None:
        """Return the :class:`ModelInfo` for *model_id*, or ``None``.

        Only model IDs present in the bundled JSON are resolved.
        Unknown IDs return ``None`` -- the caller is responsible
        for any provider-specific API fallback.
        """
        snap = self._ensure_loaded()
        info = snap.cache.get(model_id)
        return None if info is None else self._private_copy(info)

    def family_lookup(self, model_id: str) -> ModelInfo | None:
        """Bundle-level family fallback for *model_id* (the
        resolution ladder, spec 050).

        Boundary-safe longest-prefix match over the bundled
        table's own keys -- the SAME matcher law pricing already
        follows (``_prefix_matches`` + ``PREFIX_BOUNDARY_CHARS``
        "-./:", the single location): a family key matches only
        when the id continues at a tag boundary, so ``qwen3.8``
        matches ``qwen3.8:27b-mtp-bf16`` but ``qwen3.8`` does NOT
        match ``qwen3.85-thing``. Longest matching key wins;
        exact ``lookup()`` answer is preferred by the ladder,
        never here.

        The returned row is a COPY carrying ``source="bundled-family"``
        and its ``id`` stays the FAMILY key (the row's identity is
        the bundled row; the caller knows the requested id). The
        cached row is never mutated -- it is shared process-wide
        via the singleton, and a provenance stamp from one query
        must not leak into another consumer's exact lookup.
        Returns ``None`` when no boundary-safe key matches --
        the ladder's honest-None step, never a guess.
        """
        snap = self._ensure_loaded()
        row = self._match_family(model_id, snap)
        if row is None:
            return None
        return private_info_copy(row, source=SOURCE_BUNDLED_FAMILY)

    def _match_family(
        self, model_id: str, snap: "_Loaded | None" = None,
    ) -> ModelInfo | None:
        """Longest boundary-safe prefix row of the ``families`` list;
        equal lengths keep the earlier row (file order). No merge."""
        cands = self._family_candidates(model_id, snap=snap)
        return cands[0] if cands else None

    def _family_candidates(
        self, model_id: str, snap: "_Loaded | None" = None,
        with_models: bool = True,
    ) -> list[ModelInfo]:
        """Every boundary-safe prefix match for *model_id*, longest
        first. Candidates are the ``families`` rows and the exact
        ``models`` rows (a model key is also a family for its tagged and
        dated variants); the id's own exact row is excluded (the exact
        rung answers for it). Equal lengths: model row before family row,
        then file order. Callers take the first candidate that declares
        the field they need -- no merge inside a row."""
        snap = snap or self._ensure_loaded()
        out: list[tuple[int, int, int, ModelInfo]] = []
        for i, row in enumerate(snap.family_rows):
            # A family row equal to the id answers here (prefix
            # equality is boundary-safe): the bundled families list
            # carries exact-id rows on purpose (gemini's data); the
            # EXACT MODEL row is the loop below's skip.
            if _prefix_matches(row.id, model_id):
                out.append((-len(row.id), FAMILY_ROW, i, row))
        for i, (key, row) in enumerate(snap.cache.items()):
            if with_models and key != model_id and _prefix_matches(key, model_id):
                out.append((-len(key), MODEL_ROW, i, row))
        out.sort(key=lambda t: t[:3])
        return [t[3] for t in out]

    def load_succeeded(self) -> bool:
        """True if a successful load has been committed to the cache.

        Public accessor for the load state. Callers that need to
        distinguish "loaded fine but the key is absent" from "load
        failed" use this instead of reaching into the private
        ``_cache`` (an encapsulation violation). Returns False both
        before any load attempt and after a failed load (in both cases
        the cache is ``None`` and the next access retries).
        """
        return self._cache is not None

    def lookup_context_window(self, model_id: str) -> int | None:
        """Convenience: just the context window, or ``None``.

        Same answer as ``lookup(model_id).context_window`` -- read off
        the cache directly (no private ModelInfo copy built for one
        immutable int). Consumers: ``providers/gemini/models.py`` and
        ``client_engine.py``.
        """
        # The scalar face reads the cache DIRECTLY -- a ModelInfo deep
        # copy (raw + pricing + capability fields) for one immutable
        # int read is dead work; _ensure_loaded keeps the same
        # load-and-guard face lookup() uses.
        snap = self._ensure_loaded()
        info = snap.cache.get(model_id)
        return info.context_window if info is not None else None

    def iter_models(self) -> Iterator[ModelInfo]:
        """Iterate over all known models for this provider.

        Yields :class:`ModelInfo` instances in the order they
        appear in the bundled JSON. Useful for ``/models`` and
        ``/caps`` CLI commands that need the full catalog.
        """
        snap = self._ensure_loaded()
        for info in snap.cache.values():
            yield self._private_copy(info)

    def flag(self, model_id: str, name: str) -> bool:
        """A behavioral row flag (``reasoning_model``,
        ``sampling_deprecated``) for an id: the exact row's value, else
        the matching families row's value (families rows ONLY -- an
        exact model key's flag never leaks onto its variants), else
        False (schema 4).

        ``name`` is allowlisted to the behavioral flags (the bool
        row switches): an arbitrary attribute name otherwise reads
        any ModelInfo field through getattr -- a typo or non-flag
        name silently reads the wrong thing instead of failing
        loud."""
        if name not in _FLAG_NAMES:
            raise LLMKitRequestError(
                f"flag(): unknown flag {name!r}; known behavioral "
                f"flags: {sorted(_FLAG_NAMES)}"
            )
        snap = self._ensure_loaded()
        info = snap.cache.get(model_id)
        if info is not None and getattr(info, name) is not None:
            return bool(getattr(info, name))
        for row in self._family_candidates(model_id, snap=snap, with_models=False):
            if getattr(row, name) is not None:
                return bool(getattr(row, name))
        return False

    def prefix_matches(self, prefix: str, model_id: str) -> bool:
        """Boundary-safe prefix match (PUBLIC).

        A ``prefix`` matches ``model_id`` when it is the full id or
        is followed by a separator ('-', '.', '/', ':') -- ``"o1"``
        must not match a future ``"o1-pro"``. The rule itself lives
        in :func:`llmkit.model_info_parse._prefix_matches` (single
        source, shared with the loader and pricing); this method is
        its public home so consumers restricted to public-root
        imports (the CLI layer) never need the underscore name.
        """
        return _prefix_matches(prefix, model_id)

    # ------------------------------------------------------------------
    # Capability inference ladder (schema 4)
    # ------------------------------------------------------------------

    def defaults(self) -> dict[str, bool]:
        """The file's ``defaults`` block (required in bundled files;
        a consumer file may omit it).

        The explicit trust fallback an unknown model id gets when
        neither an exact ``models`` entry nor a capability prefix row
        matches. Empty dict on load failure (the next call retries
        the load, same semantics as the model cache).
        """
        snap = self._ensure_loaded()
        return dict(snap.defaults)

    def exact_row(self, model_id: str) -> ModelInfo | None:
        """The bundled exact row as a private copy (no provenance stamp), or None."""
        snap = self._ensure_loaded()
        info = snap.cache.get(model_id)
        return None if info is None else self._private_copy(info)

    def family_capabilities(self, model_id: str) -> tuple[dict[str, bool], bool] | None:
        """The capability block of the first (longest) true family row that
        declares one, as ``(block, complete)``; None when no family row does.
        Model keys never answer here (only ``families`` rows carry the
        capability fallback)."""
        snap = self._ensure_loaded()
        for row in self._family_candidates(model_id, snap=snap, with_models=False):
            fcaps = (row.raw or {}).get("capabilities")
            if fcaps is not None:
                return dict(fcaps), bool((row.raw or {}).get("complete"))
        return None

    def capabilities_for(self, model_id: str) -> dict[str, bool]:
        """The capability ladder: exact row's capabilities block over
        ``defaults``; else the longest matching family row (``complete``
        = exactly its capabilities, else overlay on ``defaults``); else
        ``defaults``. Flags only as produced (no CAPABILITY_FIELDS fill)."""
        snap = self._ensure_loaded()
        defaults = snap.defaults
        info = snap.cache.get(model_id)
        if info is not None:
            raw_caps = (info.raw or {}).get("capabilities")
            if raw_caps is not None:
                return {**defaults, **raw_caps}
        for row in self._family_candidates(model_id, snap=snap, with_models=False):
            fcaps = (row.raw or {}).get("capabilities")
            if fcaps is not None:
                if (row.raw or {}).get("complete"):
                    return dict(fcaps)
                return {**defaults, **fcaps}
        return dict(defaults)

    def billing_codes(self) -> frozenset[str]:
        """The file's ``error_taxonomy.billing_codes``.

        Lowercased structured error identifiers that mean billing
        exhaustion for this provider; matched by equality in the
        shared billing-detection algorithm (spec 090). Empty frozenset
        when the file has no block or the load failed (retry semantics
        as :meth:`defaults`).
        """
        return self._ensure_loaded().error_taxonomy[0]

    def billing_phrases(self) -> tuple[str, ...]:
        """The file's ``error_taxonomy.billing_phrases``.

        Lowercased tight phrases matched as case-insensitive
        substrings of the provider's error-message field (never the
        raw body); see spec 090 for the raw-body ban. Empty tuple when
        the file has no block or the load failed.
        """
        return self._ensure_loaded().error_taxonomy[1]

    def reasoning_block(self) -> dict[str, Any] | None:
        """The file's ``reasoning`` block (templates + named profiles), a
        deep copy, or None when the file declares none or the load failed.

        The era payload is MappingProxyType-frozen, and both
        ``deepcopy`` (pickling) and ``json.dumps`` (a plain-dict
        walk) refuse a proxy -- the copy converts the frozen top
        level to a plain dict and rides the JSON round-trip (the
        block is JSON-sourced by construction: the loader parsed it
        from the bundle), yielding a fresh plain-dict tree that
        shares nothing with the era.
        """
        blk = self._ensure_loaded().reasoning
        return None if blk is None else json.loads(json.dumps(dict(blk)))
    def fallthrough_max_tokens(self) -> int | None:
        """The bundle's last-resort output cap (``fallthrough_max_tokens``), or None when
        the file has none or failed to load."""
        return self._ensure_loaded().fallthrough_max_tokens

    def minimum_output_cap(self) -> Mapping[str, int] | None:
        """The bundle's route-keyed minimum output floors
        (``minimum_output_cap``), or None when the file declares none
        or failed to load.

        Keys are wire-provider route spellings; values are positive
        int floors the convert seam lifts a below-floor ask up to
        (spec 116's route face). The accessor hands the whole route
        map -- the caller selects its own route spelling from it; the
        provider-key alias resolves one layer up, at the
        ``get_lookup`` door. The frozen era view hands out as a
        defensive Mapping copy.
        """
        row = self._ensure_loaded().minimum_output_cap
        return None if row is None else dict(row)

    def reload(self) -> None:
        """Swap the era pointer so the next ``lookup()`` reloads from disk."""
        with self._lock:
            self._loaded = None
            self._load_warned = None
