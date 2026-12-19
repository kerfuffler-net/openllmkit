"""Capability checking and model metadata helpers."""

from __future__ import annotations

import difflib
import logging
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmkit import LLMClient, ModelInfo

from llmkit import (
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
)
from llmkit.capabilities import capabilities_of

_log = logging.getLogger(__name__)
# The four known capability names: an unknown key's typed refusal
# lists these instead of leaking a bare KeyError face.
_CAPABILITY_KEYS = frozenset(
    {
        COMPLETE_CAPABILITY,
        EMBED_CAPABILITY,
        TRANSCRIBE_CAPABILITY,
        SPEAK_CAPABILITY,
    }
)


# difflib.get_close_matches cutoff for the "did you mean ...?" suggestion.
_FUZZY_MATCH_CUTOFF = 0.6
# How many model ids the "Available: ..." error line lists before "... and N more".
_MAX_SUGGESTED_IDS = 10


# The caps-dict key spellings, single-sourced: the capability constants
# (constants.py) map to the keys the providers' capability dicts
# actually carry. chat_unsuitable_tag and _CAPABILITY_ROWS both read
# this table, so a spelling change lands exactly once. TRANSCRIBE and
# SPEAK share the "audio" key: one caps flag carries both audio doors.
_CAP_SPELLINGS = {
    COMPLETE_CAPABILITY: "completion",
    EMBED_CAPABILITY: "embedding",
    TRANSCRIBE_CAPABILITY: "audio",
    SPEAK_CAPABILITY: "audio",
}

# One row per checked capability: (the caps-dict key, the failure tag,
# the kind the alternative suggestion names) -- the key spellings ride
# _CAP_SPELLINGS, so a caps-key change lands exactly once.
_CAPABILITY_ROWS = {
    COMPLETE_CAPABILITY: (
        _CAP_SPELLINGS[COMPLETE_CAPABILITY], "embed-only", "chat"),
    EMBED_CAPABILITY: (
        _CAP_SPELLINGS[EMBED_CAPABILITY], "chat-only", "embed"),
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
    if caps.get(_CAP_SPELLINGS[COMPLETE_CAPABILITY], False):
        return ""
    if caps.get(_CAP_SPELLINGS[EMBED_CAPABILITY]):
        return "  [embed-only]"
    if caps.get(_CAP_SPELLINGS[TRANSCRIBE_CAPABILITY]):
        # SPEAK_CAPABILITY rides the same key spelling: one caps flag
        # carries both audio doors.
        return "  [audio]"
    if caps.get("vision"):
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
    _log.warning(
        "capability check fail-open: %s; skipping the check for %r",
        why, model_str,
    )
    if policy == "on":
        return False, (
            f"model {model_str!r} could not be verified for "
            f"{capability!r} ({why}); refusing "
            "(capability pre-flight is fail-closed)"
        )
    # ``inherit``: the only face left past the door's vocabulary
    # check -- visible skip, proceed on trust.
    print(
        f"llmkit: capability check skipped ({why}); "
        f"{model_str!r} unverified for {capability!r}",
        file=sys.stderr,
    )
    return True, ""


def check_model_capability(
    model_str: str,
    capability: str,
    client: "LLMClient",
    *,
    policy: str = "inherit",
) -> tuple[bool, str]:
    """Check that a model string is suitable for the given capability.

    Returns ``(ok, reason)``. ``ok=True`` means the model is fine
    (either it has the capability, or the list API call failed under
    the ``inherit`` policy and we trust the caller). ``ok=False``
    means the model is missing the capability, wasn't found in the
    provider's model list, or the check could not run and ``policy``
    refuses. ``reason`` is a short, user-facing string.

    ``policy`` decides what happens when the model list cannot
    verify the capability (no list method, transport/auth errors,
    an announced unsupported listing, bad or empty listings):

    - ``inherit`` (default): proceed on trust -- the documented
      fail-open boundary, one visible warning per skip.
    - ``on``: fail-closed -- an unverifiable model refuses.
    - ``off``: the caller opted out -- the capability name and the
      policy vocabulary still validate (caller-input refusals are
      not bypassable by the knob), no listing I/O runs, and the
      verdict is unverified trust.

    Unknown models (not in the provider's list) fail fast
    with a "did you mean ...?" suggestion using ``difflib`` fuzzy
    matching, instead of silently passing through and failing at
    HTTP time with a confusing error.

    That face applies to PREFIXED model strings ("provider/model")
    only: a bare string names no provider, so there is no model
    list to compare against -- it rides the parse_model law (a
    prefixless string always raises LLMKitRequestError at parse
    time).
    """
    if policy not in _POLICIES:
        raise LLMKitRequestError(
            f"unknown policy {policy!r}; expected one of "
            f"{sorted(_POLICIES)}"
        )
    # The capability-key refusal is a caller-input face and runs
    # BEFORE any policy or model-string short-circuit: ``off`` and
    # bare model strings must not bypass input validation.
    _CAPABILITY_ROW = _CAPABILITY_ROWS.get(capability)
    if _CAPABILITY_ROW is None:
        raise LLMKitRequestError(
            f"unknown capability {capability!r}; expected one of "
            f"{sorted(_CAPABILITY_KEYS)}"
        )
    if policy == "off":
        # The caller opted out of the listing I/O: the verdict is
        # unverified trust, by request (input validation already ran).
        return True, ""
    if "/" not in model_str:
        # A bare string names no provider (parse_model refuses it
        # upstream): under the fail-closed policy the unverifiable
        # face refuses; under inherit it rides by request.
        if policy == "on":
            return False, (
                f"model {model_str!r} has no provider prefix; "
                "cannot verify (capability pre-flight is fail-closed)"
            )
        return True, ""
    provider_key, _, model_id = model_str.partition("/")
    # httpx is a hard dependency in practice, but the import must not
    # be an unguarded crash site inside the capability check -- if the
    # import ever fails (partial env, vendored build without httpx), the
    # check degrades to the other transport/auth exception types instead
    # of raising ImportError at the exact moment the caller is deciding
    # whether to proceed.
    try:
        import httpx as _httpx
        _transport_exc: tuple[type[BaseException], ...] = (
            LLMKitProviderError, OSError, _httpx.HTTPError
        )
    except ImportError:
        _transport_exc = (LLMKitProviderError, OSError)
    # The fail-open boundary is transport/auth errors,
    # NOT programming errors. The typed half is the PROVIDER-ERROR
    # family (LLMKitProviderError + its auth/ratelimit/quota/stream
    # subclasses -- every transport-layer httpx failure rides that
    # family in its final wrap; a config or request error from the
    # listing call is NOT transport and fails loud). AttributeError is
    # deliberately absent from _transport_exc: an AttributeError raised
    # *inside* list_models_full (a renamed provider method, a broken
    # attribute access) is a real bug and must surface, not silently
    # pass every model through the check. Clients WITHOUT the method
    # still fail open at the hasattr guard below (a test double not in
    # the registry); a broken method surfaces instead.
    # One row per checked capability: (the caps-dict key, the failure
    # tag, the kind the alternative suggestion names). Key spellings
    # ride _CAPABILITY_ROWS (module level, single-sourced). Unknown
    # capability keys refuse typed (LLMKitRequestError, the
    # caller-input home) BEFORE any provider I/O: a caller mistake,
    # never a fail-open case (the fail-open guards below govern
    # provider failures only).
    if not hasattr(client, "list_models_full"):
        return _unverifiable(
            policy, capability, model_str,
            "client has no list_models_full method",
        )
    try:
        models = client.list_models_full(provider=provider_key)
    except _transport_exc as e:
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
    except LLMKitNotSupportedError as e:
        # An ANNOUNCED ABSENCE, not a failure: a provider without a
        # capabilities API (onnx serves local model files;
        # list_models_full is unsupported BY DESIGN) says so typed.
        # The check degrades visibly -- the same skip face as every
        # other fail-open -- while a broken provider (TypeError,
        # KeyError) still surfaces.
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) is unsupported "
            f"({type(e).__name__}: {e})",
        )
    # Materialize to a list: list_models_full may return a single-use
    # iterator, and this function iterates the result more than once
    # (all_ids, then the for loop, then the suggestion loops). Consuming
    # a generator here would exhaust it, falsely reporting a valid model
    # as missing. A non-iterable result (e.g. a broken provider returned
    # None) is the same "can't check" fail-open case.
    try:
        models = list(models)
    except _transport_exc as e:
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
    # Single pass over the (already materialized) model
    # list, collecting (matched, alternative, all_ids) in one iteration.
    # The fail-open is preserved by
    # wrapping the pass in the same (TypeError, AttributeError) guard --
    # a missing .id is a response-shape regression and fails open with a
        # visible warning, never a crash. m.id is read before
    # m.capabilities so a broken entry raises on the .id read
    # here.
    _want, _tag, _kind = _CAPABILITY_ROW
    matched = None
    alternative = None
    all_ids: list[str] = []
    try:
        for m in models:
            _mid = m.id
            if matched is None and _mid == model_id:
                matched = m
            if alternative is None and (m.capabilities or {}).get(_want):
                alternative = _mid
            all_ids.append(_mid)
    except (TypeError, AttributeError) as e:
        # Visible fail-open -- an entry without a .id is a broken
        # response shape, i.e. a real regression; make it visible.
        return _unverifiable(
            policy, capability, model_str,
            f"a model entry from {provider_key!r} has no .id "
            f"({type(e).__name__}: {e})",
        )
    if not all_ids:
        return _unverifiable(
            policy, capability, model_str,
            f"list_models_full({provider_key!r}) returned an "
            "empty model list",
        )
    if matched is None:
        # Model not in the provider's list: fail fast with a
        # suggestion instead of silently passing through.
        # Check if the provider trusts unknown models (e.g. MockLLMProvider
        # used as a test double with arbitrary model names).
        #
        # Uses the public client.get_provider() accessor. The bare
        # `except Exception: pass` shape is deliberately not used -- it
        # masks real bugs (e.g. a broken provider construction);
        # get_provider raises
        # LLMKitConfigurationError for an unknown provider
        # type or a malformed provider_config, and LLMKitLifecycleError on a
        # closing client; all are "can't check" cases here, not bugs -- the
        # fail-open applies.
        try:
            prov = client.get_provider(provider_key)
        except LLMKitError:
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
    caps = raw_caps or {}
    # The capability row owns the capabilities-dict spelling: reading
    # the raw constant here would silently invert the verdict the day
    # the constants stop spelling the dict keys (one home with the
    # alternative-scan above, which already reads _want).
    if caps.get(_want, False):
        return True, ""
    # The same-capability alternative was collected in the
    # single pass above (no separate scan).
    suggest = alternative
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
