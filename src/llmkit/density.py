"""Density: universal token estimation (spec 108).

Estimates token counts for ANY provider/model, offline, in
milliseconds (about 2 ms for a 1.3K-character prompt) -- including providers that publish no tokenizer
(Anthropic). Token count is not a property of the text alone: the
same sample varies 16% median (up to 149%) across tokenizer families,
so estimation factorizes into (1) a universal complexity metric
predicting post-mechanical token density and (2) per-model density
scale rows fitted from captured ground truth.

Two layers, one ladder:

- **Mechanical pass** (deterministic, replicating tokenizer
  mechanics): run compression (long space/punct/newline runs collapse
  to dedicated mega-tokens), byte-fallback accounting (emoji/rare
  blocks cost ~2-3.5 tokens), digit chunking (long digit runs split
  to <=3-digit chunks). Arithmetic, not statistics -- bounds do NOT
  apply to this portion.
- **Density model** (continuous, soft-blend -- class signals are
  features, never a router; no cliffs): ridge fit predicting
  tokens-per-char of the post-mechanical remainder, scaled by the
  model's density row.

Surface (spec 108):

- ``estimate_tokens(text, model=None, density_scale=None) -> TokenEstimate`` -- universal;
  returns tokens, low, high, and an honesty confidence tier
  (``"model"`` | ``"universal"``). Unknown models are
  estimated AND flagged, never refused.
- ``provider.exact_tokens(text)`` -- the OPT-IN exact tier, defined
  only where a real mechanism exists (tiktoken locally, the
  Anthropic count_tokens endpoint, a loaded Ollama model, the vLLM
  server's /tokenize route);
  ``LLMKitNotSupportedError`` elsewhere.

``estimate_tokens`` is the universal estimator; for billing,
reported usage from real responses stays authoritative.

Calibration lives in ``data/token_families.json`` (fitted from a
493-sample privacy-audited corpus plus captured validation sets
from 8 models across 4 vendors; Anthropic ground truth verified
0.00% against their count_tokens endpoint).
"""

from __future__ import annotations

import json
import math
import re
import threading
import zlib
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from typing import Any, NamedTuple

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError

from llmkit.messages import TextBlock, ToolResultBlock, ToolUseBlock, validate_messages
from llmkit.model_info_parse import PREFIX_BOUNDARY_CHARS
from llmkit.types import Tool
from llmkit import learning as _learning

# Long digit runs compress to digit_chunk-sized tokens; precompiled once
# (the estimate hot path re-writes every mechanical pass).
_LONG_DIGIT_RUN = re.compile(r"\d{6,}")

__all__ = [
    "TokenEstimate",
    "estimate_tokens",
    "estimate_request",
    "bundled_scale",
    "learned_scale",
    "record_actual",
    "reload_families",
    "reset_learning",
    "seed_scale",
    "set_learning",
]

# ---------------------------------------------------------------------------
# Calibration data (loaded once)
# ---------------------------------------------------------------------------

_FAMILIES: dict[str, Any] | None = None
# One module lock beside the lazy load and the reload swap (the
# model_info._ensure_loaded law: a check-then-act on shared
# calibration data pays the file read once and never tears the
# swap; a reader sees the old or the new data whole).
_FAMILIES_LOCK = threading.Lock()


_CALIBRATION_VERSION = 1
_CALIBRATION_FEATURES: tuple[str, ...] = (
    "entropy", "zlib", "w2", "alpha", "ws", "dg", "nonascii",
    "cjk", "words_per_char", "ent2", "cjk2",
)


# The bundled file's exact key set: a file carrying anything past
# this fails loud at load (a typo'd or future key would otherwise be
# silently dropped).
_CALIBRATION_TOP_KEYS: frozenset[str] = frozenset(
    {"version", "features", "models", "universal", "bounds", "mechanical"}
)


def _validate_calibration(data: dict[str, Any]) -> None:
    """Validate the token_families.json calibration block: schema keys,
    then version, then shape. Raises ValueError; the file loader wraps
    it in LLMKitConfigurationError.

    The feature vector is POSITIONAL (the fitted coefficients
    index into it); a version or shape mismatch would silently
    produce wrong estimates. Load-time failure must be loud.
    """
    unknown = set(data) - _CALIBRATION_TOP_KEYS
    if unknown:
        raise ValueError(
            "token_families.json: unknown top-level keys: "
            f"{sorted(unknown)!r}; the load contract refuses any key "
            "outside its versioned schema"
        )
    version = data.get("version")
    if version != _CALIBRATION_VERSION:
        raise ValueError(
            f"token_families.json: unsupported calibration version {version!r} "
            f"(expected {_CALIBRATION_VERSION}); the density model and the "
            "data file must ship together"
        )
    got = data.get("features")
    if not isinstance(got, list) or tuple(got) != _CALIBRATION_FEATURES:
        raise ValueError(
            "token_families.json: calibration features mismatch; the coef "
            f"vectors index into the positional features {_CALIBRATION_FEATURES!r}"
        )
    expected = len(_CALIBRATION_FEATURES)

    def _num_vector(container: dict[str, Any], key: str, path: str) -> None:
        """A list of finite numbers with the feature arity (the
        positional zip in estimate_tokens would silently truncate a
        short vector; a zero sd divides by zero in normalization)."""
        vec = container.get(key)
        if not isinstance(vec, list) or len(vec) != expected:
            raise ValueError(
                f"token_families.json: {path}.{key} arity mismatch: must "
                f"be a list of {expected} numbers, got "
                f"{len(vec) if isinstance(vec, list) else vec!r}"
            )
        for i, v in enumerate(vec):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(
                    f"token_families.json: {path}.{key}[{i}] is not a "
                    f"finite number: {v!r}"
                )

    uni = data.get("universal")
    if not isinstance(uni, dict):
        raise ValueError(
            "token_families.json: universal block must be an object, "
            f"got {type(uni).__name__}"
        )
    _num_vector(uni, "coef", "universal")
    intercept = uni.get("intercept")
    if isinstance(intercept, bool) or not isinstance(intercept, (int, float)) or not math.isfinite(intercept):
        raise ValueError(
            f"token_families.json: universal.intercept is not a finite "
            f"number: {intercept!r}"
        )
    _num_vector(uni, "mu", "universal")
    _num_vector(uni, "sd", "universal")
    for v in uni["sd"]:
        if v <= 0:
            raise ValueError(
                f"token_families.json: universal.sd entries must be > 0 "
                f"(a zero sd divides by zero in feature normalization); "
                f"got {v!r}"
            )
    clip = uni.get("density_clip")
    if (
        not isinstance(clip, list)
        or len(clip) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in clip)
        or not 0 <= clip[0] < clip[1]
    ):
        raise ValueError(
            f"token_families.json: universal.density_clip must be an "
            f"ordered [low, high] pair of nonnegative finite numbers, "
            f"got {clip!r}"
        )
    # bounds: three class pairs, each an ordered finite low<high.
    bounds = data.get("bounds")
    if not isinstance(bounds, dict) or set(bounds.keys()) != {"western", "cjk", "emoji"}:
        raise ValueError(
            f"token_families.json: bounds must carry exactly the three "
            f"class keys western/cjk/emoji, got "
            f"{sorted(bounds) if isinstance(bounds, dict) else type(bounds).__name__}"
        )
    for cls, pair in bounds.items():
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pair)
            or not 0 <= pair[0] < pair[1]
        ):
            raise ValueError(
                f"token_families.json: bounds.{cls} must be an ordered "
                f"[low, high] pair of nonnegative finite numbers, "
                f"got {pair!r}"
            )
    # mechanical params: the six knobs _mechanical_pass reads
    # (MECH_KEYS at module scope is the one home for the tuple).
    mech = data.get("mechanical")
    if not isinstance(mech, dict):
        raise ValueError(
            f"token_families.json: mechanical block missing, got "
            f"{type(mech).__name__}"
        )
    for k in MECH_KEYS:
        v = mech.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(
                f"token_families.json: mechanical.{k} must be a positive "
                f"finite number, got {v!r}"
            )
    # per-model density scales: positive finite floats keyed by model id.
    models = data.get("models")
    if not isinstance(models, dict):
        raise ValueError(
            f"token_families.json: models block missing, got "
            f"{type(models).__name__}"
        )
    for mid, scale in models.items():
        # The dict form ({"scale": N}) validates its N exactly like
        # the plain form; other dict keys ride (the _row_match read
        # side reads "scale" and only "scale").
        if isinstance(scale, dict):
            inner = scale.get("scale", 1.0)
            if (isinstance(inner, bool) or not isinstance(inner, (int, float))
                    or not math.isfinite(inner) or inner <= 0):
                raise ValueError(
                    f"token_families.json: models[{mid!r}] dict-form "
                    f"density scale must be a positive finite number, "
                    f"got {inner!r}"
                )
            continue
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"token_families.json: models[{mid!r}] density scale "
                f"must be a positive finite number or a {{\"scale\": N}} "
                f"dict, got {scale!r}"
            )


def _read_and_validate_families() -> dict[str, Any]:
    """Read + validate the calibration file; typed face on failure.

    A missing calibration file is a broken install and a read or
    JSON failure is a broken data file: both raise
    :class:`LLMKitConfigurationError` so the documented
    LLMKitError catch-contract holds -- no FileNotFoundError or
    ValueError escapes this loader, and a non-object JSON root
    refuses typed before the schema reads. The original message is
    carried as the __cause__.
    """
    try:
        ref = resources.files("llmkit.data").joinpath("token_families.json")
    except ImportError as e:
        # The import failure is its own typed arm: a missing
        # llmkit.data package is the broken-install face and would
        # otherwise escape bare (ModuleNotFoundError rides
        # ImportError) outside the documented catch-contract.
        raise LLMKitConfigurationError(
            "llmkit.data is absent: the density calibration is a "
            "broken install"
        ) from e
    try:
        with ref.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError as e:
        raise LLMKitConfigurationError(
            "token_families.json is absent: the density calibration "
            "is a broken install"
        ) from e
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        # UnicodeDecodeError rides ValueError's arm: a UTF-8-invalid
        # data file must land in the typed contract, not escape bare.
        raise LLMKitConfigurationError(
            f"token_families.json failed to load: {e}"
        ) from e
    if not isinstance(data, dict):
        # A non-object JSON root refuses typed before the schema reads
        # -- a list or null root would die on .get() as a bare
        # AttributeError, outside the typed contract.
        raise LLMKitConfigurationError(
            "token_families.json: top-level JSON must be an object, "
            f"got {type(data).__name__}"
        )
    try:
        _validate_calibration(data)
    except ValueError as e:
        raise LLMKitConfigurationError(
            f"token_families.json failed validation: {e}"
        ) from e
    return data


def _load_families() -> dict[str, Any]:
    global _FAMILIES
    if _FAMILIES is None:
        # The module lock owns the load: the check-then-act is
        # guarded inside (the double-checked pattern -- two
        # first-callers pay the validation read once).
        with _FAMILIES_LOCK:
            if _FAMILIES is None:
                _FAMILIES = _read_and_validate_families()
    return _FAMILIES


def reload_families() -> None:
    """Re-read and re-validate the calibration file atomically.

    The long-running-process and test door (parity with
    ``ModelInfoLookup.reload``): the new file is read and validated
    BEFORE the swap, so a broken or missing file raises
    :class:`LLMKitConfigurationError` and the previously loaded
    calibration stays served. After a successful call the next
    estimate serves the new data.
    """
    global _FAMILIES
    # The swap rides the module lock beside the lazy load: a
    # concurrent reader sees the old or the new calibration whole
    # (the atomic-commit law ModelInfoLookup.reload serves).
    with _FAMILIES_LOCK:
        _FAMILIES = _read_and_validate_families()


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TokenEstimate:
    """A token estimate with honest uncertainty.

    ``tokens`` is the point estimate; ``low``/``high`` are the
    class-conditional bounds on the density-model portion (the
    mechanical portion is arithmetic and carries no uncertainty).
    ``confidence`` names the calibration tier:

            - ``"model"``: a per-model density row was applied (tightest
      bounds; measured validation error ships with the row), the
      caller supplied ``density_scale``, or the learned scale
      supplied one -- the tighter calibration wins the tier,
      whatever its source.
    - ``"universal"``: no calibration for this model -- the universal
      row was used and the bounds are the wide cross-model ones.
      Estimated AND flagged, never refused.
    """

    tokens: int
    low: int
    high: int
    confidence: str


# ---------------------------------------------------------------------------
# Layer 0 -- mechanical pass (deterministic)
# ---------------------------------------------------------------------------

# Codepoint-block accounting for the mechanical pass (one home; the
# bounds classifier in estimate_tokens re-reads the same ranges):
# - emoji blocks are byte-fallback territory (cost byte_cost each);
# - >= 0x1F000 rare symbols are byte-fallback/rare (cost rare_cost).
EMOJI_BYTE_FALLBACK_START = 0x1F300
EMOJI_MISC_START, EMOJI_MISC_END = 0x2600, 0x27BF
VARIATION_SELECTORS_START, VARIATION_SELECTORS_END = 0xFE00, 0xFE0F
RARE_SYMBOLS_START = 0x1F000
# CJK codepoint ranges (Han + kana): the density feature and the
# bounds classifier both read these.
CJK_HAN_START, CJK_HAN_END = 0x4E00, 0x9FFF


def _emoji_ratio(text: str) -> float:
    """Share of the text's codepoints in the emoji/rare-symbol
    blocks the bounds classifier reacts to (the 0x2600-0x27BF misc
    block + everything at or above 0x1F000). One home for the
    threshold read."""
    n = max(1, len(text))
    rare = sum(1 for c in text if ord(c) >= RARE_SYMBOLS_START)
    misc = sum(
        1 for c in text if EMOJI_MISC_START <= ord(c) <= EMOJI_MISC_END
    )
    return (rare + misc) / n
CJK_KANA_START, CJK_KANA_END = 0x3040, 0x30FF
# A single-char run of at least this many repeats is a "wall"
# (whitespace/punct/newline), collapsed to mega-tokens.
MIN_RUN_LENGTH = 8
# Zlib feature knobs: inputs shorter than this get the neutral ratio;
# level 6 is the fitted compression setting.
ZLIB_MIN_BYTES = 16
ZLIB_LEVEL = 6
ZLIB_NEUTRAL_RATIO = 0.6

# Short-text calibration: remainders under SHORT_REMAINDER_CHARS ride the
# cheap short rule at SHORT_TEXT_CHARS_PER_TOKEN chars/token (scaled by
# the row); the density regression is unstable on tiny inputs.
SHORT_REMAINDER_CHARS = 40
SHORT_TEXT_CHARS_PER_TOKEN = 4.0

# Bounds classification thresholds: the class pick is emoji-first
# (more decisive), then CJK; the universal tier is clamped to these
# honest wide factors regardless of class pick.
EMOJI_RATIO_THRESHOLD = 0.1
CJK_RATIO_THRESHOLD = 0.2
UNIVERSAL_BOUND_LOW, UNIVERSAL_BOUND_HIGH = 0.9, 1.3


# The mechanical-block knobs: one home mapping each key to the
# default _mechanical_pass reads when a family row omits it. The
# calibration validator enforces the same key set (a key drifting
# between validator and reader would silently accept a mispriced
# family); MECH_KEYS derives from the map so the validator's tuple
# cannot drift from it either.
MECH_DEFAULTS: dict[str, Any] = {
    "space_run_chunk": 128,
    "newline_run_chunk": 8,
    "punct_run_chunk": 3,
    "byte_fallback_cost": 3.5,
    "rare_symbol_cost": 2.0,
    "digit_chunk": 3,
}
MECH_KEYS: tuple[str, ...] = tuple(MECH_DEFAULTS)


def _mechanical_pass(text: str, params: dict[str, Any]) -> tuple[int, str]:
    """Apply the mechanical rules; returns (mech_tokens, remainder).

    Params come from the family row (chunk sizes / fallback costs vary
    per tokenizer family). Rules fire only on unambiguous signatures:
    a long single-char run, a char outside common vocabularies, a
    long digit run -- never on ordinary text.
    """
    p = {k: params.get(k, d) for k, d in MECH_DEFAULTS.items()}
    space_chunk = p["space_run_chunk"]
    nl_chunk = p["newline_run_chunk"]
    punct_chunk = p["punct_run_chunk"]
    byte_cost = p["byte_fallback_cost"]
    rare_cost = p["rare_symbol_cost"]
    digit_chunk = p["digit_chunk"]

    # 1. byte-fallback chars: strip and price first (they poison runs)
    mech = 0
    kept: list[str] = []
    for c in text:
        o = ord(c)
        if o >= EMOJI_BYTE_FALLBACK_START or (
            EMOJI_MISC_START <= o <= EMOJI_MISC_END
        ) or (VARIATION_SELECTORS_START <= o <= VARIATION_SELECTORS_END):
            mech += byte_cost
        elif o >= RARE_SYMBOLS_START:
            mech += rare_cost
        else:
            kept.append(c)
    text = "".join(kept)

    # 2. long single-char runs (whitespace / punctuation walls)
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        j = i
        while j < n and text[j] == c:
            j += 1
        run = j - i
        if run >= MIN_RUN_LENGTH and not c.isalnum():
            if c == " ":
                mech += max(1, math.ceil(run / space_chunk))
            elif c == "\n":
                mech += max(1, math.ceil(run / nl_chunk))
            else:
                mech += max(1, math.ceil(run / punct_chunk))
        else:
            out.append(text[i:j])
        i = j
    text = "".join(out)

    # 3. long digit runs: <=digit_chunk-digit chunks
    def _digit_repl(m: re.Match[str]) -> str:
        nonlocal mech
        mech += math.ceil(len(m.group(0)) / digit_chunk)
        return " "

    text = _LONG_DIGIT_RUN.sub(_digit_repl, text)

    return mech, text


# ---------------------------------------------------------------------------
# Layer 1 -- density features + model
# ---------------------------------------------------------------------------
# The feature vector is POSITIONAL (fitted coefficients in
# data/token_families.json index into it); the calibration data is
# positional too, so the names live nowhere.


def _features(text: str) -> list[float]:
    """The 11 positional complexity signals the calibration vector
    carries (spec 108's list: entropy, the zlib ratio, the w2
    word-bigram repeat, alpha, ws, digit, nonascii, cjk,
    words_per_char, entropy^2, cjk^2). The emoji fuse rides the
    mechanical pass (layer 0), not this vector; the mechanical pass
    runs first and strips its residue before this reads.
    """
    n = max(1, len(text))
    freq = Counter(text)
    e = -sum((v / n) * math.log2(v / n) for v in freq.values())
    b = text.encode("utf-8")
    z = len(zlib.compress(b, ZLIB_LEVEL)) / len(b) if len(b) > ZLIB_MIN_BYTES else ZLIB_NEUTRAL_RATIO
    words = text.split()
    w2 = 0.0
    if len(words) >= 4:
        grams = Counter(tuple(words[i:i + 2]) for i in range(len(words) - 1))
        w2 = sum(v for v in grams.values() if v > 1) / (len(words) - 1)
    # 3. one pass over the chars: the five class ratios fused
    # (each was its own full iteration over the hot-path text)
    # Float inits: the four ratio accumulators divide in place.
    alpha = ws = dg = nonascii = 0.0
    cjk_count = 0
    for c in text:
        o = ord(c)
        if c.isalpha():
            alpha += 1
        if c.isspace():
            ws += 1
        if c.isdigit():
            dg += 1
        if o > 127:
            nonascii += 1
        if CJK_HAN_START <= o <= CJK_HAN_END or CJK_KANA_START <= o <= CJK_KANA_END:
            cjk_count += 1
    alpha /= n
    ws /= n
    dg /= n
    nonascii /= n
    cjk = cjk_count / n
    wpc = len(words) / n
    return [e, z, w2, alpha, ws, dg, nonascii, cjk, wpc, e * e, cjk * cjk]


# ---------------------------------------------------------------------------
# Public estimate
# ---------------------------------------------------------------------------

def _short_rule(remainder: str, mech: int, scale: float) -> float:
    """Tiny remainders (under SHORT_REMAINDER_CHARS): density regression is
    unstable; SHORT_TEXT_CHARS_PER_TOKEN chars/token scaled by the row is
    the honest cheap answer."""
    return max(len(remainder) / SHORT_TEXT_CHARS_PER_TOKEN, 0.0) * scale + mech


def _normalize_model_id(model: str | None) -> str:
    """The ONE density-row scan key: lowercase, provider prefix
    stripped (``provider/id`` -> ``id``), ``:`` tags normalised to
    ``-`` (the shared normalisation both the row resolver and the
    learning key walk -- one law, so a model can never learn under
    a key its resolver would not match). A non-string truthy model
    id refuses typed here: every public helper converges on this
    one seam (the boundary guard's one home)."""
    if model is not None and not isinstance(model, str):
        raise LLMKitRequestError(
            f"model must be a string or None, got {type(model).__name__}"
        )
    return (model or "").split("/", 1)[-1].lower().replace(":", "-")


def _row_match(
    models: dict[str, float | dict[str, float]], model: str | None,
) -> tuple[str, float] | None:
    """The ONE density-row resolver, shared by bundled_scale and
    estimate_tokens (one matcher law, so a variant tag like
    ``qwen3.8:27b`` can never resolve differently between the two).

    The id is lowercased, its provider prefix is stripped, and ``:`` tags
    are normalised to ``-``. An exact key wins; otherwise the longest key
    that is a boundary-safe prefix (the shared PREFIX_BOUNDARY_CHARS law)
    wins, so ``qwen3.8:27b-mtp-bf16`` and ``claude-haiku-4-5-20251001``
    resolve to their family rows while ``gpt-50`` never matches ``gpt-5``.
    No row -> None (the caller falls back to the universal 1.0).
    """
    key = _normalize_model_id(model)
    if not key:
        return None
    best: str | None = None
    for known in models:
        k = known.lower()
        if key != k and not (
            key.startswith(k) and key[len(k)] in PREFIX_BOUNDARY_CHARS
        ):
            continue
        if best is None or len(k) > len(best.lower()):
            best = known
    if best is None:
        return None
    row = models[best]
    value = float(row) if not isinstance(row, dict) else float(row.get("scale", 1.0))
    return best.lower(), value


def _row_scale(
    models: dict[str, float | dict[str, float]], model: str | None,
) -> float | None:
    """The matched row's scale for *model*, or None (see :func:`_row_match`).

    A named pass-through over :func:`_row_match`."""
    hit = _row_match(models, model)
    return None if hit is None else hit[1]


class _LearnKey(NamedTuple):
    """``_learn_key``'s return contract, named: the learning key
    and the bundled scale it pairs with (None when no bundled
    row)."""

    key: str | None
    bundled: float | None


def _learn_key(model: str | None) -> _LearnKey:
    """(learning key, bundled scale) for *model*.

    A model with a bundled row learns under that ROW's key, so dated and variant ids share one
    scale (the same boundary-safe match as bundled_scale). A model with no row learns under its
    own normalised id and has no bundled prior.
    """
    key = _normalize_model_id(model)
    if not key:
        return _LearnKey(key=None, bundled=None)
    hit = _row_match(_load_families().get("models", {}), model)
    if hit is None:
        return _LearnKey(key=key, bundled=None)
    return _LearnKey(key=hit[0], bundled=hit[1])


def learned_scale(model: str | None) -> float | None:
    """The scale the in-memory learner currently applies for *model*, or None when it would not
    change the estimate (no pairs and no seed, learning off, or below the no-prior floor).

    Learning is RAM-only; see :mod:`llmkit.learning`.
    """
    key, bundled = _learn_key(model)
    return _learning.scale_for(key, bundled)


def record_actual(model: str | None, raw_estimate: object, actual_tokens: object) -> bool:
    """Feed one (raw estimate, actual input tokens) pair to the learner. Returns True if it counted.

    ``raw_estimate`` MUST be ``estimate_tokens(text).tokens`` with no model (universal scale 1.0):
    the ratio of actual to RAW estimate is the scale itself, with no feedback loop. Non-finite,
    non-positive, bool, tiny (framing-dominated) or model-less pairs are skipped (False).
    """
    key, _ = _learn_key(model)
    if key is None:
        # A model-less pair has no learner key to record under:
        # skipped, False, per the documented contract (no bare
        # crash from the learner on a None key).
        return False
    return _learning.record(key, raw_estimate, actual_tokens)


def seed_scale(model: str, scale: float, weight: float = _learning.PRIOR_WEIGHT) -> None:
    """Seed the learner's prior for *model* (replaces the bundled start); counts as ``weight``
    pseudo-pairs that fade as real pairs arrive. Bad values refuse typed
    (:class:`LLMKitRequestError`)."""
    key, _ = _learn_key(model)
    try:
        _learning.seed(key or "", scale, weight)
    except (TypeError, ValueError) as e:
        raise LLMKitRequestError(str(e)) from e


def reset_learning() -> None:
    """Drop every learned pair and seed (the off/on switch is untouched)."""
    _learning.reset()


def set_learning(enabled: bool) -> None:
    """Turn learning on or off PROCESS-WIDE (the learner's state is process-wide, not per client).
    Learning is OFF by default: call ``set_learning(True)`` once at startup to opt in. Off:
    estimate_tokens ignores the learner and pairs are not recorded (record_actual returns False);
    existing state is kept, so turning it on later starts from whatever was recorded while on."""
    _learning.set_enabled(enabled)


def bundled_scale(model: str | None) -> float:
    """The bundled density row's scale for *model*.

    Pure read; it does not consult the learner. Unknown models return
    the universal 1.0. In the intended learner path
    (``set_learning(True)`` + ``record_actual``) the bundled row acts
    as the learner's fading prior, so a caller only needs this when
    driving the estimate manually via ``density_scale``.
    """
    row = _row_scale(_load_families().get("models", {}), model)
    return 1.0 if row is None else row


def estimate_tokens(
    text: str,
    model: str | None = None,
    density_scale: float | None = None,
) -> TokenEstimate:
    """Estimate the token count of ``text`` for ``model`` -- offline,
    milliseconds (about 2 ms for a 1.3K-character prompt), any provider.

    Args:
        text: the input text (str, required).
        model: ``"provider/model-id"`` or a bare model id. Models with
            a captured density row get the ``"model"`` confidence tier
            and tight bounds; unknown models get the universal row and
            are HONESTLY flagged ``"universal"`` with wide bounds --
            an estimate beats no number for a context-window guard.
        density_scale: CALLER-SUPPLIED per-model scale override:
            when present, replaces the bundled row's
            scale (or the universal 1.0) and lifts confidence to
            the ``"model"`` tier. Precedence: this argument >
            learned scale (when learning is on) > the bundled JSON
            row > 1.0. Purpose: a consumer can realize an
            automatically adjusting token estimation -- feeding its
            own observed actual/estimated ratios back into the
            scale -- WITHOUT implementing the estimator internally
            (the calibration flywheel's first-class hook; the audit
            record's estimate/actual pairs are the feed). For the
            built-in learner, prefer ``set_learning(True)`` +
            ``record_actual`` -- the learner applies the same
            precedence automatically. Must be a positive, finite
            number.

    Returns:
        :class:`TokenEstimate` with the point estimate, bounds, and
        confidence tier. The bounds apply to the density-model portion
        only; the mechanical portion is arithmetic.
    """
    if not isinstance(text, str):
        raise LLMKitRequestError(f"estimate_tokens() expected str, got {type(text).__name__}")
    if model is not None and not isinstance(model, str):
        raise LLMKitRequestError(
            f"estimate_tokens() expected model as a str or None, "
            f"got {type(model).__name__}"
        )

    # Caller-supplied scale (precedence: argument > learned > row > 1.0) --
    # validated before the calibration load, so bad caller input fails
    # loud without paying the JSON read.
    caller_scale: float | None = None
    if density_scale is not None:
        if isinstance(density_scale, bool) or not isinstance(density_scale, (int, float)):
            raise LLMKitRequestError(
                f"density_scale must be a positive number, got "
                f"{type(density_scale).__name__}"
            )
        if not math.isfinite(float(density_scale)) or density_scale <= 0:
            raise LLMKitRequestError(
                f"density_scale must be a positive finite number, got "
                f"{density_scale!r}"
            )
        caller_scale = float(density_scale)

    fam = _load_families()
    uni = fam["universal"]

    # Resolve the FINAL confidence tier first: caller scale > learned
    # scale > bundled row > universal (the documented precedence).
    scale = 1.0
    confidence = "universal"
    row = _row_scale(fam.get("models", {}), model) if model else None
    if row is not None:
        scale = row
        confidence = "model"
    if caller_scale is None and model:
        learned = learned_scale(model)
        if learned is not None:
            scale = learned
            confidence = "model"
    if caller_scale is not None:
        # The caller's scale wins over the row and over the universal
        # default, and counts as model-tier calibration.
        scale = caller_scale
        confidence = "model"

    # The empty-text short-circuit sits AFTER the confidence
    # resolution: a caller who asked for a per-model estimate gets
    # an honest "model" tier even for empty input (the tier names
    # the PROVENANCE of the estimate, not its size; empty + caller
    # scale also reads "model").
    if not text:
        return TokenEstimate(0, 0, 0, confidence)

    params = fam["mechanical"]
    mech, rem = _mechanical_pass(text, params)

    # density-model portion
    if len(rem) < SHORT_REMAINDER_CHARS:
        point = _short_rule(rem, mech, scale)
    else:
        mu = uni["mu"]
        sd = uni["sd"]
        x = _features(rem)
        xn = [(v - m) / s for v, m, s in zip(x, mu, sd)]
        coef = uni["coef"]
        d = sum(c * v for c, v in zip(coef, xn)) + uni["intercept"]
        lo, hi = uni["density_clip"]
        d = min(max(d, lo), hi)
        point = d * len(rem) * scale + mech

    # bounds on the density portion: class-conditional from the
    # 8-model validation matrix
    est_rem = point - mech
    # The class-pick ratios share ONE denominator: the original
    # request text (the mechanical strip eats emoji bytes but keeps
    # every CJK char, so a remainder-only denominator over-counts
    # CJK on emoji-mixed text and flips the pick).
    n = max(1, len(text))
    cjk_ratio = sum(1 for c in text if CJK_HAN_START <= ord(c) <= CJK_HAN_END
                    or CJK_KANA_START <= ord(c) <= CJK_KANA_END) / n
    emoji_ratio = _emoji_ratio(text)
    if emoji_ratio > EMOJI_RATIO_THRESHOLD:
        blo, bhi = fam["bounds"]["emoji"]
    elif cjk_ratio > CJK_RATIO_THRESHOLD:
        blo, bhi = fam["bounds"]["cjk"]
    else:
        blo, bhi = fam["bounds"]["western"]
    # universal tier: the honest wide bounds regardless of class pick
    if confidence == "universal":
        blo, bhi = min(blo, UNIVERSAL_BOUND_LOW), max(bhi, UNIVERSAL_BOUND_HIGH)

    tokens = max(int(round(point)), 1)
    return TokenEstimate(
        tokens=tokens,
        low=min(max(int(round(mech + est_rem * blo)), 1), tokens),
        high=max(int(round(mech + est_rem * bhi)), tokens),
        confidence=confidence,
    )


def _request_text(messages: Any, tools: Any, format_schema: Any) -> str:
    """The text of a whole request: message roles, message text, tool-use
    calls (id, name, input), tool-result text with its tool_call_id, tool
    definitions and the response schema, serialized the same way every
    time. Images are skipped (the estimator cannot see them). Roles,
    call ids and tool_call_ids ride the estimate as a provider-neutral
    envelope: providers do tokenize role labels and identifiers on their
    wires, but the exact template differs per provider -- the envelope
    keeps the estimate near the wire's neighborhood, it is not a wire
    mirror."""
    if tools is not None and not isinstance(tools, list):
        # A single Tool or a raw string rides the loop below as a
        # bare TypeError at iteration; the door refuses the shape
        # typed (the canonical Tool constructor's own law).
        raise LLMKitRequestError(
            f"tools must be a list of Tool (or dicts), got "
            f"{type(tools).__name__}")

    def dump(obj: Any) -> str:
        # No default=str: a non-JSON-serializable value must refuse
        # typed (the estimate reads a wrong token count otherwise,
        # silently), never stringify into it. allow_nan=False keeps
        # the serialization gate the same shape every other JSON
        # door uses (the estimator must count a refuse, not the
        # literal 'NaN').
        try:
            return json.dumps(obj, ensure_ascii=False,
                              sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as e:
            raise LLMKitRequestError(
                f"request carries a non-JSON-serializable value: {e}") from e

    parts: list[str] = []
    for m in messages or []:
        # The role label rides the text: providers tokenize it on the
        # wire (the estimate mirrors the wire, never undercounts).
        role_name = getattr(m.role, "name", str(m.role))
        tag = role_name.upper() + ":"
        content = m.content
        if isinstance(content, str):
            parts.append(f"{tag} {content}")
            continue
        for b in content:
            if isinstance(b, TextBlock):
                parts.append(f"{tag} {b.text}")
            elif isinstance(b, ToolUseBlock):
                parts.append(f"{tag} tool-call {b.id} {b.name}")
                parts.append(dump(b.input))
                # provider_data rides to the provider with the call:
                # the estimator mirrors the wire, so it counts.
                if b.provider_data is not None:
                    parts.append(dump(b.provider_data))
            elif isinstance(b, ToolResultBlock):
                parts.append(f"{tag} tool-result {b.tool_call_id}")
                parts.append(b.content)
    for t in tools or []:
        if isinstance(t, dict):
            parts.append(dump(t))
        elif isinstance(t, Tool):
            _tool_body: dict[str, Any] = {
                "name": t.name, "description": t.description,
                "parameters": t.parameters,
            }
            # provider_options rides to Anthropic's tool definition:
            # the estimator mirrors the wire, so it counts.
            if t.provider_options is not None:
                _tool_body["provider_options"] = t.provider_options
            parts.append(dump(_tool_body))
        else:
            # estimate_request is the pre-flight cost estimator; a
            # wrong-shaped tool refuses with the typed error callers
            # already handle, not a bare AttributeError from a
            # speculative attribute read.
            raise LLMKitRequestError(
                f"estimate_request(tools): every tool must be a Tool or "
                f"a dict; got {type(t).__name__}"
            )
    if format_schema is not None:
        # A ResponseSchema's .schema is the dict body; a dict rides
        # as itself (getattr's default). Any other shape either
        # raises a bare TypeError in the serializer or serializes to
        # a silently wrong estimate; refuse typed before the dump.
        _schema_body = getattr(format_schema, "schema", format_schema)
        if not isinstance(_schema_body, dict):
            raise LLMKitRequestError(
                "estimate_request(format_schema): expected a "
                "ResponseSchema or a dict; got "
                f"{type(format_schema).__name__}"
            )
        parts.append(dump(_schema_body))
    return "\n".join(parts)


def estimate_request(
    messages: Any,
    *,
    tools: Any = None,
    format_schema: Any = None,
    model: str | None = None,
    density_scale: float | None = None,
) -> TokenEstimate:
    """Estimate the input tokens of a whole request (messages, tool definitions, response schema).

    The front door over :func:`estimate_tokens`: it serializes everything the provider will read
    (message text, tool-use input with its provider_data, tool-result text, tool
    definitions with their provider_options, the response schema) and estimates that text.
    Images are ignored. ``model`` and ``density_scale`` behave exactly as in
    :func:`estimate_tokens`. With no ``model`` the result is the RAW estimate (scale 1.0): the number
    to hand ``record_actual`` together with the provider's reported input tokens. The client engine
    feeds the learner with this same function, so a consumer's own pairs match the engine's.
    """
    # The boundary validates the message shape BEFORE serialization:
    # malformed inputs (None, a bare string, a generator, non-Message
    # entries) fail via validate_messages (the same typed per-call
    # gate the client methods already use), never as bare
    # AttributeError/TypeError from a raw walk.
    validate_messages(messages)
    return estimate_tokens(_request_text(messages, tools, format_schema), model, density_scale)
