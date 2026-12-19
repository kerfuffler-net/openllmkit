"""Shared JSON-schema helpers for structured-output enforcement.

Two pieces of logic that every provider with strict JSON-schema
mode needs:

1. :func:`inject_additional_properties_false` -- the
   structural-key walker that injects ``additionalProperties: false``
   on every object (OpenAI's strict-mode requirement). Shared by
   OpenAI and Anthropic so there is one implementation.

2. :func:`validate_schema_against_profile` -- a client-side
   fail-loud pre-flight validator for providers whose structured
   output engine accepts only a documented subset of JSON Schema.
   Anthropic's structured outputs (GA, ``output_config.format``)
   reject schemas with e.g. numeric constraints, string constraints,
   or ``additionalProperties`` set to anything but ``false`` with an
   HTTP 400 *after* the request is sent. The library contract is
   fail-loud-early: raise :class:`LLMKitRequestError` before
   any HTTP traffic, naming the offending key and the specific
   restriction.

Provider support lists are parameterized as
:class:`SchemaSupportProfile` values so the walker is written once;
each provider with a restricted dialect supplies its own profile.
Only Anthropic ships one today -- OpenAI's strict mode has its own
(older, different) restriction set and is not validated here
(that restriction set is documented in the OpenAI provider docs).
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from llmkit.errors import LLMKitRequestError

# Maximum schema nesting depth either walker will recurse into. Real
# schemas are single-digit deep; 100 is far above any sane schema and
# far below the interpreter recursion limit, so hitting it means the
# schema is pathologically deep or cyclic (a $ref cycle or a builder
# bug that nests the same node). Fail loud with a configuration error
# instead of a bare RecursionError.
_MAX_SCHEMA_DEPTH = 100

# JSON Schema structural keys whose values contain sub-schemas.
# The walker recurses into these; all other keys are treated as
# metadata and left untouched.
STRUCTURAL_KEYS = frozenset({
    # Object properties
    "properties",
    "patternProperties",
    "additionalProperties",
    "propertyNames",
    # Array
    "items",
    "additionalItems",
    "contains",
    "prefixItems",
    # Composition
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    # Conditionals
    "if",
    "then",
    "else",
    # Definitions (deprecated but still used)
    "definitions",
    "$defs",
    # Content (for media-type schemas)
    "contentSchema",
    # Draft-7 schema-valued dependency maps (the array-valued property
    # form carries no subschema: the name-map read skips non-dict
    # entries, so both faces ride one table).
    "dependencies",
    "dependentSchemas",
})

# ``properties`` / ``patternProperties`` / ``$defs`` / ``definitions``
# are name-to-subschema maps: each value is itself a subschema, not a
# structural key. The walker iterates their values explicitly.
_NAME_MAP_KEYS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions",
     "dependencies", "dependentSchemas"}
)

# The per-node behavior the shared walker runs: receives
# ``(node, path, depth)`` and returns the node to recurse from -- a
# transformed copy for the injector, the node itself for the validator.
# The depth gate lives in the shared walker (one path-bearing
# message); the actions carry no depth check of their own.
NodeAction = Callable[[dict[str, Any], str, int], dict[str, Any]]


def _walk_schema(
    node: dict[str, Any],
    path: str,
    *,
    action: NodeAction,
    _depth: int = 0,
) -> dict[str, Any]:
    """The spec 093 structural walk -- ONE home for the recursion both
    public walkers share (duplicates-convergence pass: pre-change,
    :func:`inject_additional_properties_false` and ``_validate_node``
    each hand-rolled the same walk).

    Visits the node, every name-map entry, and every structural
    sub-schema (the reach pinned by the spec 093 tests). Non-dict
    nodes are returned unchanged (the action never runs on them;
    valid JSON Schema allows booleans and type lists there).

    ``action`` runs on every dict node with ``(node, path, depth)``
    and returns the node to recurse from. Assignments into that node
    are identity-guarded (``walked is not sub``): a transform action
    (inject) writes its copies back, while a read-only action
    (validate) returns the node itself and the walker therefore never
    mutates the caller's schema.

    The depth gate lives HERE, in the one shared home: a walk deeper
    than :data:`_MAX_SCHEMA_DEPTH` (or a self-referential cycle)
    raises :class:`LLMKitRequestError` with the path-bearing
    message; the per-node actions carry no depth check of their own.
    """
    if not isinstance(node, dict):
        return node
    if _depth > _MAX_SCHEMA_DEPTH:
        raise LLMKitRequestError(
            f"format_schema at {path} exceeds the maximum nesting depth "
            f"({_MAX_SCHEMA_DEPTH}); the schema may be cyclic or "
            "pathologically deep."
        )
    out = action(node, path, _depth)
    for k, v in out.items():
        if k not in STRUCTURAL_KEYS:
            continue
        # properties / patternProperties / $defs / definitions are
        # name-to-subschema maps: each value is itself a subschema,
        # not a structural key. Walk the values, never the map.
        if k in _NAME_MAP_KEYS:
            if isinstance(v, dict):
                new_map: dict[str, Any] | None = None
                for name, sub in v.items():
                    if not isinstance(sub, dict):
                        continue
                    walked = _walk_schema(
                        sub, f"{path}.{k}.{name}",
                        action=action, _depth=_depth + 1,
                    )
                    if walked is not sub:
                        if new_map is None:
                            new_map = dict(v)
                        new_map[name] = walked
                if new_map is not None:
                    out[k] = new_map
            continue
        if isinstance(v, dict):
            walked = _walk_schema(
                v, f"{path}.{k}", action=action, _depth=_depth + 1,
            )
            if walked is not v:
                out[k] = walked
        elif isinstance(v, list):
            new_list: list[Any] | None = None
            for i, item in enumerate(v):
                if not isinstance(item, dict):
                    continue
                walked = _walk_schema(
                    item, f"{path}.{k}[{i}]",
                    action=action, _depth=_depth + 1,
                )
                if walked is not item:
                    if new_list is None:
                        new_list = list(v)
                    new_list[i] = walked
            if new_list is not None:
                out[k] = new_list
    return out


def _inject_additional_properties(
    node: dict[str, Any], _path: str, _depth: int,
) -> dict[str, Any]:
    """The injector's per-node action: the ``additionalProperties:
    false`` injection, on a copy (the caller's schema is never
    mutated). The depth gate rides the shared walker."""
    out = dict(node)
    # A type-array form (['object', 'null']) is an
    # object too -- OpenAI strict mode rejects it without
    # additionalProperties just like the plain 'object' form.
    _node_type = out.get("type")
    _is_object = (
        "properties" in out
        or _node_type == "object"
        or (isinstance(_node_type, list) and "object" in _node_type)
    )
    if _is_object and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


def inject_additional_properties_false(
    schema: dict[str, Any],
    *,
    _depth: int = 0,
) -> dict[str, Any]:
    """Walk a JSON Schema and set ``additionalProperties: false`` on
    every object that does not already state the key. OpenAI's
    strict JSON-schema mode requires this on every object; without
    it the API returns HTTP 400. The injection is idempotent and
    only mutates objects, leaving other types alone; an explicit
    ``additionalProperties`` already on a node -- ``true`` included
    -- is kept as written (the caller's schema contract is the
    caller's).

    An object is any schema whose ``type`` is ``object`` OR that
    carries a ``properties`` map -- in JSON Schema, ``properties``
    implies object type, and OpenAI's strict engine rejects a
    ``properties`` object missing ``additionalProperties: false``
    regardless of whether ``type`` is stated.

    Recursion is depth-bounded (:data:`_MAX_SCHEMA_DEPTH`); a schema
    deeper than that -- including a self-referential cycle -- raises
    :class:`LLMKitRequestError` instead of RecursionError.

    Only structural JSON Schema keys are recursed into (see
    :data:`STRUCTURAL_KEYS`). Metadata keys like ``default``,
    ``examples``, ``const``, and ``enum`` are left untouched so
    their values are not polluted with ``additionalProperties:
    false``.
    """
    # Deep-copy at the door: the walker mutates in place, and the
    # caller's schema dict is the caller's -- every caller keeps the
    # body it passed. The copy has no depth bound of its own: a body
    # that blows the interpreter's recursion budget inside the copy
    # reads the same typed door a validated body reads at the
    # walker's depth gate, never a bare RecursionError.
    try:
        schema = deepcopy(schema)
    except RecursionError as e:
        raise LLMKitRequestError(
            "schema deep-copy blew the recursion budget before the "
            "depth-bounded walk could run"
        ) from e
    return _walk_schema(
        schema, "$", action=_inject_additional_properties, _depth=_depth,
    )


# ---------------------------------------------------------------------------
# Fail-loud pre-flight validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchemaSupportProfile:
    """A provider's documented JSON Schema support subset.

    Parameters:
        banned: keyword -> human-readable reason it is rejected.
            The walker fails on the first occurrence with the reason.
        string_formats: allowed values for the ``format`` keyword.
            ``None`` means any value is allowed.
        min_items_values: allowed literal values for ``minItems``.
            ``None`` means any integer is allowed.
    """

    banned: Mapping[str, str]
    string_formats: frozenset[str] | None = None
    min_items_values: frozenset[int] | None = None

    def __post_init__(self) -> None:
        # The profile is frozen; its banned mapping is a
        # read-only view (a caller could otherwise widen or narrow the
        # process-wide ban list by mutating the shared profile).
        object.__setattr__(self, "banned", MappingProxyType(dict(self.banned)))


def _is_enum_value_allowed(value: Any) -> bool:
    """Anthropic enum/const rule: primitives and null only.

    ``bool`` is excluded even though it subclasses ``int``: a
    JSON ``true`` in an enum is a primitive to JSON, but Anthropic's
    documented list is "primitives and null" and its engine treats
    booleans inconsistently across model versions -- fail loud.
    """
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float))


# ``pattern`` restrictions that are mechanically detectable without a
# full regex parser: backreferences and the lookahead / lookbehind /
# word-boundary assertions Anthropic's engine rejects.
_FORBIDDEN_PATTERN_MARKERS: tuple[tuple[str, str], ...] = (
    (r"(?=", "lookahead assertion (?="),
    (r"(?!", "negative lookahead assertion (?!"),
    (r"(?<=", "lookbehind assertion (?<="),
    (r"(?<!", "negative lookbehind assertion (?<!"),
    (r"\b", "word-boundary assertion \\b"),
    (r"\B", "word-boundary assertion \\B"),
)

# Backreferences as they appear in an *unescaped* regex source string.
# The string-scan markers above cannot see these -- "(a)\\1" contains
# no literal marker -- so a marker-only scan misses real
# backreferences. This regex matches the numeric group forms \\1-\\99
# and the \\g<...> subroutine form (\\g<1>, \\g<name>: a subroutine call
# rides a full regex engine, which Anthropic's does not) while
# excluding character-class escapes that are not backreferences in
# practice (\\1 in an octal sense inside [...] is still rejected:
# failing loud on an ambiguous escape is the fail-loud contract).
# The Python named form (?P=name) and the ECMAScript forms \\k<name>,
# \\k'name', \\k{name} ride their own scan below: a named backreference
# is the same wire-unsupported feature spelled another way, and the
# wire 400 it produces defeats the pre-flight contract.
_BACKREF_RE = re.compile(r"\\(?:[1-9][0-9]?|g<[^>]*>)")
_BACKREF_NAMED_RE = re.compile(
    r"\(\?P=[^)\s]+\)|\\k<[^>\s]+>|\\k['{][^'}.]+['}]")


def _char_class_spans(pattern: str) -> list[tuple[int, int]]:
    """End-exclusive spans of every [ ... ] character class (the
    literal-member zone). A ``]`` in the first-member position
    (right after ``[`` or ``[^``) is a literal member per the regex
    class grammar; escapes work everywhere; a class with no closing
    ``]`` never terminates, so its tail is literal to the end.
    """
    spans: list[tuple[int, int]] = []
    i, n = 0, len(pattern)
    while i < n:
        if pattern[i] == "\\":
            i += 2
            continue
        if pattern[i] == "[":
            j = i + 1
            first = True
            while j < n:
                cj = pattern[j]
                if cj == "\\":
                    j += 2
                    first = False
                    continue
                if cj == "]" and not first:
                    break
                if cj != "^":
                    first = False
                j += 1
            spans.append((i, min(j, n)))
            i = j + 1
            continue
        i += 1
    return spans


def _validate_pattern(pattern: str, path: str) -> None:
    """Reject structured-output regex features Anthropic's engine does not
    support: backreferences (``_BACKREF_RE``), then lookaround markers
    (``_FORBIDDEN_PATTERN_MARKERS``) that can actually assert — a marker
    inside a character-class span or masked by an odd number of
    preceding backslashes cannot assert and stays legal, so the scan
    skips it."""
    # Class-member and escaped faces are literal, never assertions:
    # the same masking law applies to backreferences (a ``\\1`` after
    # an escape, or inside a class, is a literal backslash-digit pair).
    classes = _char_class_spans(pattern)

    def _masked(pos: int) -> bool:
        if any(lo <= pos < hi for lo, hi in classes):
            return True
        k = 0
        j = pos - 1
        while j >= 0 and pattern[j] == "\\":
            k += 1
            j -= 1
        return k % 2 == 1

    for scan in (_BACKREF_RE, _BACKREF_NAMED_RE):
        m = scan.search(pattern)
        while m:
            if not _masked(m.start(0)):
                raise LLMKitRequestError(
                    f"format_schema at {path}: 'pattern' uses a backreference "
                    f"({m.group(0)}); Anthropic's structured-output engine does "
                    "not support it."
                )
            m = scan.search(pattern, m.end())

    for marker, label in _FORBIDDEN_PATTERN_MARKERS:
        at = pattern.find(marker)
        while at != -1:
            if not _masked(at):
                raise LLMKitRequestError(
                    f"format_schema at {path}: 'pattern' uses a {label}; "
                    "Anthropic's structured-output engine does not support it."
                )
            at = pattern.find(marker, at + 1)


def validate_schema_against_profile(
    schema: Any,
    profile: SchemaSupportProfile,
) -> None:
    """Recursively validate ``schema`` against a provider's support
    profile, raising :class:`LLMKitRequestError` on the first
    unsupported feature.

    The walk visits the root, every name-map entry, and every
    structural sub-schema (same reach as the
    :func:`inject_additional_properties_false` walker).
    Non-dict schema positions (booleans, lists of types, etc.) are
    valid JSON Schema and are skipped. Recursion is depth-bounded
    (:data:`_MAX_SCHEMA_DEPTH`; the gate lives in the shared
    walker); a deeper-or-cyclic schema raises a request error
    instead of RecursionError.
    """
    path = "$"
    _validate_node(profile, schema, path, _depth=0)


def _validate_action(profile: SchemaSupportProfile) -> NodeAction:
    """The validator's per-node action: every fail-loud check
    (banned keywords, additionalProperties, minItems, enum/const,
    format, pattern, allOf+$ref). The depth gate rides the shared
    walker.
    Read-only: returns the node itself so the shared walker never
    writes anything back."""
    def action(node: dict[str, Any], path: str, depth: int) -> dict[str, Any]:
        # Banned keywords fail first -- the reason names the restriction.
        for key, reason in profile.banned.items():
            if key in node:
                raise LLMKitRequestError(
                    f"format_schema at {path}: '{key}' is not supported "
                    f"({reason})."
                )

        # additionalProperties: allowed only as literal false (the walker
        # injects the missing case, so a present non-false value is always
        # an explicit caller choice we must reject).
        if "additionalProperties" in node and node["additionalProperties"] is not False:
            raise LLMKitRequestError(
                f"format_schema at {path}: 'additionalProperties' must be "
                "false; the value must not be true or a schema."
            )

        # minItems: restricted literal set (Anthropic allows only 0 or 1).
        if profile.min_items_values is not None and "minItems" in node:
            v = node["minItems"]
            if not isinstance(v, int) or isinstance(v, bool) or v not in profile.min_items_values:
                raise LLMKitRequestError(
                    f"format_schema at {path}: 'minItems' must be one of "
                    f"{sorted(profile.min_items_values)}; got {v!r}."
                )

        # enum / const: primitive (or null) members only.
        for key in ("enum", "const"):
            if key in node:
                if key == "enum":
                    members = node["enum"]
                    if not isinstance(members, list):
                        raise LLMKitRequestError(
                            f"format_schema at {path}: 'enum' must be a list."
                        )
                    for i, member in enumerate(members):
                        if not _is_enum_value_allowed(member):
                            raise LLMKitRequestError(
                                f"format_schema at {path}: 'enum' member [{i}] "
                                f"({member!r}) must be a primitive or null; "
                                "objects and arrays are not supported."
                            )
                else:  # const
                    if not _is_enum_value_allowed(node["const"]):
                        raise LLMKitRequestError(
                            f"format_schema at {path}: 'const' "
                            f"({node['const']!r}) must be a primitive or null; "
                            "objects and arrays are not supported."
                        )

        # format: whitelist.
        if profile.string_formats is not None and "format" in node:
            fmt = node["format"]
            # A non-string format (an int, a list) would crash the
            # membership probe as a bare TypeError before any
            # message: the door refuses the shape typed first.
            if not isinstance(fmt, str) or fmt not in profile.string_formats:
                raise LLMKitRequestError(
                    f"format_schema at {path}: 'format' value {fmt!r} is not "
                    f"supported; allowed: {sorted(profile.string_formats)}."
                )

        # pattern: mechanical restriction scan.
        if "pattern" in node and isinstance(node["pattern"], str):
            _validate_pattern(node["pattern"], path)

        # allOf + $ref in the same branch: Anthropic's engine cannot
        # compile this combination.
        if "allOf" in node and isinstance(node["allOf"], list):
            for i, branch in enumerate(node["allOf"]):
                if isinstance(branch, dict) and "$ref" in branch:
                    raise LLMKitRequestError(
                        f"format_schema at {path}: allOf branch [{i}] contains "
                        "'$ref'; Anthropic does not support allOf combined "
                        "with $ref."
                    )
        return node
    return action


def _validate_node(
    profile: SchemaSupportProfile, node: Any, path: str, *, _depth: int = 0,
) -> None:
    if not isinstance(node, dict):
        return
    _walk_schema(
        node, path, action=_validate_action(profile), _depth=_depth,
    )


# ---------------------------------------------------------------------------
# Anthropic profile (structured outputs GA)
# ---------------------------------------------------------------------------

# https://docs.anthropic.com/docs/en/build-with-claude/structured-outputs
# ("JSON Schema limitations" section). Banned entries are
# the documented "not supported" set plus keywords absent from the
# documented "supported" list (fail-loud: when in doubt, reject).
ANTHROPIC_STRING_FORMATS = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "uri",
        "ipv4",
        "ipv6",
        "uuid",
    }
)

ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE = SchemaSupportProfile(
    banned={
        # Numeric constraints
        "maximum": "numeric constraints are not supported",
        "minimum": "numeric constraints are not supported",
        "exclusiveMaximum": "numeric constraints are not supported",
        "exclusiveMinimum": "numeric constraints are not supported",
        "multipleOf": "numeric constraints are not supported",
        # String length constraints
        "minLength": "string length constraints are not supported",
        "maxLength": "string length constraints are not supported",
        # Array constraints beyond minItems 0/1
        "maxItems": "array constraints are not supported beyond minItems 0 or 1",
        "uniqueItems": "array constraints are not supported beyond minItems 0 or 1",
        # Keyword absent from the documented supported list
        "oneOf": "oneOf is not supported (use anyOf)",
        # Object keywords absent from the documented supported list
        "patternProperties": "patternProperties is not supported",
        "propertyNames": "propertyNames is not supported",
        # Array keywords absent from the documented supported list
        "additionalItems": "additionalItems is not supported",
        "contains": "contains is not supported",
        "prefixItems": "prefixItems is not supported",
        # Conditionals absent from the documented supported list
        "not": "conditionals are not supported",
        "if": "conditionals are not supported",
        "then": "conditionals are not supported",
        "else": "conditionals are not supported",
    },
    string_formats=ANTHROPIC_STRING_FORMATS,
    min_items_values=frozenset({0, 1}),
)


def validate_anthropic_format_schema(schema: dict[str, Any]) -> None:
    """Fail-loud pre-flight for Anthropic's structured-output engine.

    Raises :class:`LLMKitRequestError` naming the offending
    key and the specific documented restriction, before any HTTP
    traffic. Call on the schema body of every
    ``output_config.format`` request.
    """
    validate_schema_against_profile(schema, ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE)
