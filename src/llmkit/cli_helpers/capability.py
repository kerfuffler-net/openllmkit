"""Capability checking and model metadata helpers."""

from __future__ import annotations

import difflib
import logging
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from llmkit import LLMClient, ModelInfo

from llmkit import (
    AUDIO_GENERATION_CAPABILITY,
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    IMAGE_GENERATION_CAPABILITY,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
)
from llmkit.capabilities import capabilities_of

_log = logging.getLogger(__name__)
# The known capability names: an unknown key's typed refusal
# lists these instead of leaking a bare KeyError face.
_CAPABILITY_KEYS = frozenset(
    {
        AUDIO_GENERATION_CAPABILITY,
        COMPLETE_CAPABILITY,
        EMBED_CAPABILITY,
        IMAGE_GENERATION_CAPABILITY,
        TRANSCRIBE_CAPABILITY,
        SPEAK_CAPABILITY,
    }
)


# difflib.get_close_matches cutoff for the "did you mean ...?" suggestion.
_FUZZY_MATCH_CUTOFF = 0.6
# How many model ids the "Available: ..." error line lists before "... and N more".
_MAX_SUGGESTED_IDS = 10


# The caps-dict key spellings, single-sourced: the capability constants
# (constants.py) map to the keys the providers' row worlds carry; the
# grade scans ALL of a capability's keys (ModelInfo normalizes absent
# keys to False, so a row world may carry any subset of a capability's
# spellings). The display key rides its own one home beside the table:
# an input signal, never a graded door.
VISION_KEY = "vision"
_CAP_SPELLINGS = {
    AUDIO_GENERATION_CAPABILITY: ("audio_output",),
    COMPLETE_CAPABILITY: ("completion",),
    EMBED_CAPABILITY: ("embedding",),
    IMAGE_GENERATION_CAPABILITY: ("image_output",),
    TRANSCRIBE_CAPABILITY: ("transcription", "audio_transcribe"),
    SPEAK_CAPABILITY: ("audio_speak",),
}


def _grade(caps: dict[str, Any], keys: tuple[str, ...]) -> bool:
    """True when the caps row carries ANY of the capability's keys truthy.

    The keys of one capability are alternate row-world spellings,
    not an ordered gate: ModelInfo normalizes every caps dict it
    hands out (absent keys materialize False), so a later key's
    explicit False cannot contradict an earlier miss."""
    return any(caps.get(key) for key in keys)

# One row per checked capability: (the caps-dict key SET, the failure
# tag, the kind the alternative suggestion names) -- the key spellings
# ride _CAP_SPELLINGS, so a caps-key change lands exactly once.
_CAPABILITY_ROWS = {
    AUDIO_GENERATION_CAPABILITY: (
        _CAP_SPELLINGS[AUDIO_GENERATION_CAPABILITY],
        "not a music-generation model", AUDIO_GENERATION_CAPABILITY),
    COMPLETE_CAPABILITY: (
        _CAP_SPELLINGS[COMPLETE_CAPABILITY], "embed-only", "chat"),
    EMBED_CAPABILITY: (
        _CAP_SPELLINGS[EMBED_CAPABILITY], "chat-only", "embed"),
    IMAGE_GENERATION_CAPABILITY: (
        _CAP_SPELLINGS[IMAGE_GENERATION_CAPABILITY],
        "not an image-generation model", IMAGE_GENERATION_CAPABILITY),
    TRANSCRIBE_CAPABILITY: (
        _CAP_SPELLINGS[TRANSCRIBE_CAPABILITY],
        "not a transcription model", TRANSCRIBE_CAPABILITY),
    SPEAK_CAPABILITY: (
        _CAP_SPELLINGS[SPEAK_CAPABILITY],
        "not a synthesis model", SPEAK_CAPABILITY),
}


def chat_unsuitable_tag(caps: dict[str, Any] | None) -> str:
    """Return a short annotation tag for a model that can't be used
    for chat, based on what capability it DOES support. Empty
    string for chat-capable models.

    The caps-dict key spellings ride _CAP_SPELLINGS (one home; a
    spelling change lands exactly once); the tag faces are pinned
    byte-equal.
    """
    caps = caps or {}
    if _grade(caps, _CAP_SPELLINGS[COMPLETE_CAPABILITY]):
        return ""
    if _grade(caps, _CAP_SPELLINGS[EMBED_CAPABILITY]):
        return "  [embed-only]"
    if (_grade(caps, _CAP_SPELLINGS[TRANSCRIBE_CAPABILITY])
            or _grade(caps, _CAP_SPELLINGS[SPEAK_CAPABILITY])):
        return "  [audio]"
    if caps.get(VISION_KEY):
        return "  [image-only]"
    return "  [no-chat]"


def capabilities_lines(info: "ModelInfo") -> list[str]:
    """Return the capabilities block for a model as a list of lines."""
    from llmkit.models import render_capabilities
    return render_capabilities(info).splitlines()


# The capability pre-flight's degradation policies, one home: what
# happens when the model list cannot verify the capability.
_POLICIES = frozenset({"inherit", "on", "off"})


def _unverifiable(
    policy: str, capability: str, model_str: str, why: str,
) -> tuple[bool, str]:
    """The one can't-verify home for the capability pre-flight.

    Reachable only under ``on`` and ``inherit`` (``off``
    short-circuits before any listing I/O; the door validated the
    policy vocabulary before any call): the face is logged once,
    then ``policy`` decides -- ``on`` refuses (fail-closed: the
    verdict rides the return value, the caller prints its own
    refusal), ``inherit`` proceeds on trust with one stderr line
    (the gap stays visible at the default log level).
    """
    if policy == "on":
        _log.warning(
            "capability check cannot verify %r for %r (%s); "
            "refusing (fail-closed)",
            model_str, capability, why,
        )
        return False, (
            f"model {model_str!r} could not be verified for "
            f"{capability!r} ({why}); refusing "
            "(capability pre-flight is fail-closed)"
        )
    # ``inherit``: the only face left past the door's vocabulary
    # check -- visible skip, proceed on trust.
    _log.warning(
        "capability check fail-open: %s; skipping the check for %r",
        why, model_str,
    )
    print(
        f"llmkit: capability check skipped ({why}); "
        f"{model_str!r} unverified for {capability!r}",
        file=sys.stderr,
    )
    return True, ""


def _bundled_verdict(
    provider_key: str, model_id: str, capability: str, model_str: str,
) -> tuple[bool, str] | None:
    """The bundled-data verification rung for an announced absence.

    A provider that announces no live listing API carries its
    capability catalog in the bundled data; the exact bundled row
    grades the capability with the same law the live path uses.
    Returns ``None`` when the bundle holds no row for the model --
    nothing to verify from -- so the caller falls through to the
    policy verdict.
    """
    try:
        from llmkit.model_info import bundled_model_row
        row = bundled_model_row(provider_key, model_id)
    except (LLMKitError, OSError, ValueError, ImportError):
        # A bundle that cannot be read is not a verdict source; the
        # caller falls through to the policy verdict.
        return None
    if row is None:
        return None
    caps = row.capabilities
    if not isinstance(caps, dict):
        # A malformed bundled caps shape is not a verdict source
        # either: the caller falls through to the policy verdict
        # (the same posture the live path's malformed-row guard
        # takes -- a data regression never becomes a verdict).
        return None
    _want, _tag, _kind = _CAPABILITY_ROWS[capability]
    if _grade(caps, _want):
        return True, ""
    return False, (
        f"model {model_str!r} is {_tag} "
        f"(capability {capability!r} is False)"
    )


def check_model_capability(
    model_str: str,
    capability: str,
    client: "LLMClient",
    *,
    policy: str = "on",
) -> tuple[bool, str]:
    """Check that a model string is suitable for the given capability.

    Returns ``(ok, reason)``. ``ok=True`` means the model is fine
    (either it has the capability, the bundled catalog carries it,
    the listing could not run under the ``off`` opt-out, or the
    ``inherit`` fail-open proceeded on trust). ``ok=False``
    means the model is missing the capability, wasn't found in the
    provider's model list, or the check could not run and ``policy``
    refuses. ``reason`` is a short, user-facing string.

    ``policy`` decides what happens when the live listing cannot
    verify the capability (no list method, transport/auth errors,
    an announced unsupported listing, bad or empty listings):

    - ``on`` (default): fail-closed -- an unverifiable model refuses
      (the capability pre-flight's law).
    - ``off``: the caller opted out -- the capability name and the
      policy vocabulary still validate (caller-input refusals are
      not bypassable by the knob), no listing I/O runs, and the
      verdict is unverified trust.
    - ``inherit``: the explicit fail-open opt-out -- proceed on
      trust with one visible warning per skip, the legacy boundary
      callers ask for by name.

    A provider that announces no live listing API (a local engine
    like onnx) verifies from its bundled capability catalog before
    any policy verdict; the bundle holds the row, the verdict rides
    it. ``inherit`` keeps its legacy behavior and skips the rung:
    the fail-open opt-out never verifies, by name.

    Unknown models (not in the provider's list) fail fast
    with a "did you mean ...?" suggestion using ``difflib`` fuzzy
    matching, instead of silently passing through and failing at
    HTTP time with a confusing error.

    That face applies to PREFIXED model strings ("provider/model")
    only: a bare string names no provider, so there is no model
    list to compare against. Under the fail-closed default a bare
    string refuses (nothing can verify it); the ``inherit`` and
    ``off`` policies ride it by request. (parse_model refuses
    prefixless strings at the request boundary anyway.)
    """
    _refuse_bad_request(capability, policy)
    if "/" not in model_str:
        # A bare string names no provider (parse_model refuses it
        # upstream): the fail-closed policy refuses it; the explicit
        # fail-open opt-out (``inherit``) and the caller's opt-out
        # (``off``) ride it by request.
        if policy == "inherit" or policy == "off":
            return True, ""
        return False, (
            f"model {model_str!r} has no provider prefix; "
            "cannot verify (capability pre-flight is fail-closed)"
        )
    provider_key, _, model_id = model_str.partition("/")
    # The '/'-presence check above accepted it; a half-empty split
    # ('provider/', '/model') is a malformed model string: refuse
    # typed like every caller-input face instead of sending an empty
    # part into the listing call (parse_model owns the same
    # splitting rules at the request boundary).
    if not provider_key or not model_id:
        raise LLMKitRequestError(
            f"malformed model string {model_str!r}; expected "
            f"'provider/model'"
        )
    if policy == "off":
        # The caller opted out of the listing I/O: the verdict is
        # unverified trust, by request (the caller-input refusals
        # above already ran -- the knob cannot bypass them).
        return True, ""
    _want, _tag, _kind = _CAPABILITY_ROWS[capability]
    models = _fetch_listing(
        client, provider_key, model_id, model_str, policy, capability,
        _transport_exceptions(),
    )
    if isinstance(models, tuple):
        return models
    candidates = _collect_candidates(
        models, _want, model_id, provider_key, model_str,
        policy, capability,
    )
    if not isinstance(candidates, _CapsCandidates):
        return candidates
    if candidates.matched is None:
        return _unknown_model_verdict(
            model_str, provider_key, model_id, client,
            candidates.all_ids,
        )
    return _capable_verdict(
        candidates.matched, policy, capability, model_str,
        provider_key, candidates.alternative,
        _want, _tag, _kind,
    )


def _refuse_bad_request(capability: str, policy: str) -> None:
    """The caller-input refusal faces, in order: the policy
    vocabulary, then the capability key. Raises typed."""
    if policy not in _POLICIES:
        raise LLMKitRequestError(
            f"unknown policy {policy!r}; expected one of "
            f"{sorted(_POLICIES)}"
        )
    # The capability-key refusal is a caller-input face and runs
    # BEFORE any policy or model-string short-circuit: ``off`` and
    # bare model strings must not bypass input validation. The gate
    # reads the vocabulary home the message enumerates -- one home
    # for the accepted set (a rows-table edit can never desync it).
    if capability not in _CAPABILITY_KEYS:
        raise LLMKitRequestError(
            f"unknown capability {capability!r}; expected one of "
            f"{sorted(_CAPABILITY_KEYS)}"
        )


def _transport_exceptions() -> "tuple[type[BaseException], ...]":
    """The listing call's fail-open family, transport-shaped only.

    httpx is a hard dependency in practice, but the import must not
    be an unguarded crash site inside the capability check -- if the
    import ever fails (partial env, vendored build without httpx), the
    check degrades to the other transport/auth exception types instead
    of raising ImportError at the exact moment the caller is deciding
    whether to proceed."""
    try:
        import httpx as _httpx
        return (LLMKitProviderError, OSError, _httpx.HTTPError)
    except ImportError:
        return (LLMKitProviderError, OSError)


def _fetch_listing(
    client: "LLMClient",
    provider_key: str,
    model_id: str,
    model_str: str,
    policy: str,
    capability: str,
    transport_exc: "tuple[type[BaseException], ...]",
) -> "list[Any] | tuple[bool, str]":
    """The live-listing stage: the listing call plus its
    materialization. A can't-check face rides the returned verdict
    tuple (bundled verification first under a fail-closed policy);
    the materialized model list rides as the list.

    The fail-open boundary is transport/auth errors,
    NOT programming errors. The typed half is the PROVIDER-ERROR
    family (LLMKitProviderError + its auth/ratelimit/quota/stream
    subclasses -- every transport-layer httpx failure rides that
    family in its final wrap; a config or request error from the
    listing call is NOT transport and fails loud). AttributeError is
    deliberately absent from the transport faces: an AttributeError raised
    *inside* list_models_full (a renamed provider method, a broken
    attribute access) is a real bug and must surface, not silently
    pass every model through the check. Clients WITHOUT the method
    still fail open at the hasattr guard (a test double not in
    the registry); a broken method surfaces instead."""
    if not hasattr(client, "list_models_full"):
        return _unverifiable(
            policy, capability, model_str,
            "client has no list_models_full method",
        )
    try:
        models = client.list_models_full(provider=provider_key)
    except LLMKitNotSupportedError as e:
        # An ANNOUNCED ABSENCE, not a failure: a provider without a
        # capabilities API (onnx serves local model files;
        # list_models_full is unsupported BY DESIGN) says so typed.
        # Its capability catalog is the bundled data: under a
        # fail-closed policy the bundled row verifies the capability
        # before any verdict; a broken provider (TypeError, KeyError)
        # still surfaces. The dedicated arm leads the broad one so the
        # branch stays independent of the exception hierarchy.
        if policy != "inherit":
            verdict = _bundled_verdict(
                provider_key, model_id, capability, model_str)
            if verdict is not None:
                return verdict
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) is unsupported "
            f"({type(e).__name__}: {e})",
        )
    except transport_exc as e:
        # If list_models_full fails on transport/auth (network, DNS,
        # TLS, timeout, auth, rate-limit, provider 5xx), don't add a
        # capability check failure on top -- trust the caller to
        # discover the real problem. The fail-open covers
        # transport/auth failures only; programming errors
        # (TypeError/KeyError from a broken provider) surface instead
        # of silently passing every model.
        #
        # The fail-open is VISIBLE -- a warning on
        # every skip so a real provider regression (a shape change that
        # breaks list_models_full) shows up in CLI logs instead of
        # silently passing every model.
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) raised "
            f"{type(e).__name__}: {e}",
        )
    # Materialize to a list: list_models_full may return a single-use
    # iterator; the stage consumes it exactly once and the collector's
    # single pass rides the materialized list (never a live generator).
    # A non-iterable result (e.g. a broken provider returned
    # None) is the same "can't check" fail-open case.
    try:
        models = list(models)
    except LLMKitNotSupportedError as e:
        # An ANNOUNCED ABSENCE arriving lazily (a provider raising
        # mid-generator on consumption) says so typed: the same
        # announced-absence face as the call arm above -- bundled
        # verification first under a fail-closed policy, never a raw
        # escape at the function boundary.
        if policy != "inherit":
            verdict = _bundled_verdict(
                provider_key, model_id, capability, model_str)
            if verdict is not None:
                return verdict
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) is unsupported "
            f"mid-listing ({type(e).__name__}: {e})",
        )
    except transport_exc as e:
        # A lazy generator raises while it is CONSUMED, not when it is created, so the
        # transport/auth fail-open above must cover this materialization too (same visible warning).
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) failed while the "
            f"model list was being consumed ({type(e).__name__}: {e})",
        )
    except (TypeError, AttributeError) as e:
        # Visible fail-open -- a broken provider returning a
        # non-iterable model list is a regression, not a "can't
        # check" case the user should not know about.
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) returned a "
            f"non-iterable ({type(e).__name__}: {e})",
        )
    return models


class _CapsCandidates(NamedTuple):
    """The single-pass result: the matched row, the same-capability
    alternative's id, and every id in listing order."""

    matched: Any
    alternative: str | None
    all_ids: list[str]


def _collect_candidates(
    models: "list[Any]",
    _want: "tuple[str, ...]",
    model_id: str,
    provider_key: str,
    model_str: str,
    policy: str,
    capability: str,
) -> "_CapsCandidates | tuple[bool, str]":
    """One stage: the single pass over the materialized list
    (the matched row, the same-capability alternative, every id),
    with the broken-shape faces folded around it. A clean pass rides
    _CapsCandidates; a broken shape rides the verdict tuple."""
    # Single pass over the (already materialized) model list,
    # collecting (matched, alternative, all_ids) in one iteration.
    # The two reads that can fail carry their own faces, so a
    # non-.id failure never reports the .id cause: the id read owns
    # the "no .id" face; a truthy non-dict capabilities value owns
    # the malformed-shape face; the grade never raises past them.
    matched = None
    alternative = None
    all_ids: list[str] = []
    for m in models:
        try:
            _mid = m.id
        except (TypeError, AttributeError) as e:
            # Visible fail-open: a listing entry without ids is a
            # response-shape regression, named for what it is. The
            # catch is scoped to the two faces the read can raise:
            # anything else escapes loud (a real bug surfaces).
            return _unverifiable(
                policy, capability, model_str,
                f"a model entry from {provider_key!r} has no .id "
                f"({type(e).__name__}: {e})",
            )
        if matched is None and _mid == model_id:
            matched = m
        try:
            raw_caps = m.capabilities
        except (TypeError, AttributeError) as e:
            # Read-scoped like the id catch: anything beyond the two
            # faces this read can raise escapes loud.
            return _unverifiable(
                policy, capability, model_str,
                f"a model entry from {provider_key!r} has no readable "
                f"capabilities ({type(e).__name__}: {e})",
            )
        if raw_caps is not None and not isinstance(raw_caps, dict):
            # The RAW shape gates the coercion (falsy non-dicts
            # included: an empty list is a broken shape, not an
            # empty grade).
            return _unverifiable(
                policy, capability, model_str,
                f"a model entry from {provider_key!r} carries a "
                f"malformed capabilities shape "
                f"({type(raw_caps).__name__})",
            )
        _caps = raw_caps or {}
        if alternative is None and _grade(_caps, _want):
            alternative = _mid
        all_ids.append(_mid)
    if not all_ids:
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) returned an "
            "empty model list",
        )
    if not all(isinstance(mid, str) for mid in all_ids):
        # A non-string id would raise inside the fuzzy matcher later;
        # the broken shape degrades visibly here, with everything
        # else the listing returned.
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) returned a "
            "non-string model id",
        )
    return _CapsCandidates(
        matched=matched, alternative=alternative, all_ids=all_ids,
    )


def _unknown_model_verdict(
    model_str: str,
    provider_key: str,
    model_id: str,
    client: "LLMClient",
    all_ids: list[str],
) -> tuple[bool, str]:
    """The not-in-list face: the trusts_unknown_models carve-out
    (a ratified fail-closed exception, spec 099), else the "did you
    mean ...?" suggestion over the listing's ids."""
    # Model not in the provider's list: fail fast with a
    # suggestion instead of silently passing through.
    # EXCEPT for a provider that declares
    # trusts_unknown_models (the mock provider, spec 099): its
    # list is NOT authoritative -- arbitrary model names are
    # accepted by design, so an unknown name rides. That is a
    # ratified carve-out of the fail-closed law, not a leak.
    #
    # Uses the public client.get_provider() accessor. The bare
    # `except Exception: pass` shape is deliberately not used -- it
    # masks real bugs (e.g. a broken provider construction);
    # get_provider raises
    # LLMKitConfigurationError for an unknown provider
    # type or a malformed provider_config, and LLMKitLifecycleError on a
    # closing client; all are "can't check" cases here, not bugs -- the
    # fail-open applies.
    # The client has the accessor or it does not (the shape
    # _fetch_listing's hasattr guard anticipates -- a listing-only
    # test double): a missing accessor is the same "can't check"
    # face, prov=None. A real AttributeError raised INSIDE a real
    # get_provider (a broken provider construction) surfaces -- the
    # bare-catch shape is deliberately not used: it masks real
    # bugs.
    if hasattr(client, "get_provider"):
        try:
            prov = client.get_provider(provider_key)
        except LLMKitError:
            prov = None
    else:
        prov = None
    if prov is not None and capabilities_of(prov).trusts_unknown_models:
        return True, ""
    close = difflib.get_close_matches(
        model_id, all_ids, n=1, cutoff=_FUZZY_MATCH_CUTOFF
    )
    if close:
        return False, (
            f"model {model_str!r} not found in {provider_key}'s model list; "
            f"did you mean {provider_key}/{close[0]}?"
        )
    return False, (
        f"model {model_str!r} not found in {provider_key}'s model list. "
        f"Available: {', '.join(all_ids[:_MAX_SUGGESTED_IDS])}"
        + (f" ... and {len(all_ids) - _MAX_SUGGESTED_IDS} more"
           if len(all_ids) > _MAX_SUGGESTED_IDS else "")
    )


def _capable_verdict(
    matched: Any,
    policy: str,
    capability: str,
    model_str: str,
    provider_key: str,
    suggest: str | None,
    _want: "tuple[str, ...]",
    _tag: str,
    _kind: str,
) -> tuple[bool, str]:
    """The matched row's grade: malformed and absent capability
    faces are visibly unverifiable (the broken-shape posture); a
    graded False names the same-capability alternative when the
    listing carried one."""
    raw_caps = matched.capabilities
    if raw_caps is not None and not isinstance(raw_caps, dict):
        # A malformed live row's capabilities face is a provider-data
        # regression, not a verdict: visibly unverifiable (the same
        # face as every other broken response shape above). The RAW
        # attribute is read before any coercion: a falsy non-dict
        # ("", [], 0) must not ride the `or {}` fallthrough into a
        # silent empty grade.
        return _unverifiable(
            policy, capability, model_str,
            f"model {model_str!r} in {provider_key}'s list carries a "
            f"malformed capabilities shape ({type(raw_caps).__name__})",
        )
    if raw_caps is None:
        # A row with no capabilities dict at all is an unverifiable
        # face, not a definite no: the same posture as the malformed
        # shapes above (the model's world is simply silent here).
        return _unverifiable(
            policy, capability, model_str,
            f"model {model_str!r} announces no capabilities dict "
            f"(None); cannot verify",
        )
    caps = raw_caps
    # The capability row owns the capabilities-dict spelling SET:
    # reading the raw key here would silently invert the verdict the
    # day the constants stop spelling the dict keys (one home with
    # the alternative-scan above, which already grades _want).
    if _grade(caps, _want):
        return True, ""
    # The same-capability alternative was collected in the
    # single pass above (no separate scan).
    if suggest:
        return False, (
            f"model {model_str!r} is {_tag} "
            f"(capability {capability!r} is False); "
            f"use {provider_key}/{suggest} for {_kind}"
        )
    return False, (
        f"model {model_str!r} has {capability!r}: False; "
        f"no {_kind}-capable models in {provider_key}'s list"
    )