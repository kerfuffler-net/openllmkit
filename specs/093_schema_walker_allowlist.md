# 093 -- OpenAI Schema Walker Allowlist

The schema walker is the public `inject_additional_properties_false()`
function in `llmkit.schema_utils` (shared OpenAI + Anthropic
machinery for the strict paths). It injects
`additionalProperties: false` on objects that lack it and
recurses only into JSON Schema **structural keys** (the
recursion target), leaving metadata keys (value carriers)
untouched.

## Why this matters

The walker is only called when `strict=True` is requested. In that
mode:

- **OpenAI** requires `additionalProperties: false` on every
  object. Without it, the API returns HTTP 400. This is a hard
  requirement — OpenAI's Structured Outputs only supports
  generating keys defined in the schema, and
  `additionalProperties: false` is the opt-in signal.
- **Anthropic** also requires it (spec 105): the GA
  structured-outputs path (`output_config.format`) rejects a schema
  without `additionalProperties: false` on every object. The shared
  walker is therefore used by both the OpenAI and Anthropic strict
  paths (single source of truth in `llmkit.schema_utils`).
- **Ollama** does not need this injection. The schema dict goes on
  the wire as Ollama's `format` field and the engine compiles it to
  a grammar directly.

The walker has a roommate in `llmkit.schema_utils`:
`validate_schema_against_profile` (with the `SchemaSupportProfile`
dataclass and the `ANTHROPIC_STRUCTURED_OUTPUTS_PROFILE`
constant) -- the fail-loud pre-flight of spec 105's Anthropic
structured-outputs path. The validator walks the SAME
`STRUCTURAL_KEYS` reach as the injector (one allowlist, one
recursion rule), so an unsupported feature is caught client-side
before any HTTP traffic. The injector is the first documented
consumer of the structural-key law; the profile validator is the
second.

The walker is shared OpenAI + Anthropic machinery in
`llmkit.schema_utils` (spec 105). It walks only an allowlist of
structural keys.

## Fix: walk only structural keys

Only recurse into JSON Schema structural keys that can contain
sub-schemas. Leave metadata keys untouched.

**Structural keys** (recurse into these):

```python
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
    
    # Dependencies (draft-7 / 2019-09 schema-valued dependency maps,
    # walked as name-to-subschema maps -- each value recursed)
    "dependencies",
    "dependentSchemas",
})
```

Every key NOT in the structural set is metadata and is simply
not recursed into (the shipped code keeps no separate metadata
key list).

The walker becomes a thin public wrapper over the shared
recursion:

```python
def inject_additional_properties_false(
    node: dict[str, Any], *, _depth: int = 0,
) -> dict[str, Any]:
    # thin wrapper: the recursion runs in the shared _walk_schema
    # (the shipped wrapper deep-copies at the door first; the
    # sketch omits that call -- the prose behavior is unchanged)
    return _walk_schema(
        node, "$", action=_inject_additional_properties, _depth=_depth,
    )

def _inject_additional_properties(
    node: dict[str, Any], _path: str, _depth: int,
) -> dict[str, Any]:
    """Per-node action: the ``additionalProperties: false``
    injection, on a copy (the caller's schema is never mutated).
    The depth bound rides the shared walker (the path-bearing
    message)."""
    out = dict(node)
    # `properties` implies object even when `type` is absent; a
    # type-array form (["object", "null"]) is an object too --
    # OpenAI strict mode rejects both without additionalProperties
    # regardless of the stated type.
    _node_type = out.get("type")
    _is_object = (
        "properties" in out
        or _node_type == "object"
        or (isinstance(_node_type, list) and "object" in _node_type)
    )
    if _is_object and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out
```
The recursion itself lives in ONE shared walk: `_walk_schema` runs
`action` on every dict node and recurses into every
`STRUCTURAL_KEYS` sub-schema -- name-map entries
(`properties`/`patternProperties`/`$defs`/`definitions`/
`dependencies`/`dependentSchemas`) per entry,
dict/list structural values per item, non-dict nodes returned
unchanged. The name-map special case matters because those fields
map arbitrary schema names to subschemas: walking the map as one
schema object would inject `additionalProperties: false` at the
wrong level. The walker's roommate rides the identical walk: the
structured-outputs validator (`_validate_action(profile)`) is a
second, read-only action over the same `_walk_schema` -- one
recursion home, two actions (inject copies, validate reads).

## Edge cases

### `not` and conditionals

`not`, `if`, `then`, `else` are all JSON Schema subschemas. They
can be dicts or arrays of dicts. The walker handles dicts. Arrays
of dicts are handled by the list comprehension.

### `$ref`

References are not dereferenced. The walker visits the ref key
but `$ref` is a string, not a dict, so it's skipped. A cyclic
`$ref` schema therefore cannot recurse forever either: the
depth bound (`_MAX_SCHEMA_DEPTH`, 100) turns a cyclic or
pathologically deep schema into a loud
`LLMKitRequestError` ("format_schema exceeds the maximum
nesting depth (100); the schema may be cyclic or pathologically
deep.") instead of a bare `RecursionError`.

### `patternProperties`

Keys in `patternProperties` are regex strings, values are
sub-schemas. The walker sees `patternProperties` as a structural
key and recurses into the dict, walking each pattern-to-schema
entry. Correct behavior.

### `allOf` / `anyOf` / `oneOf`

Arrays of subschemas. The walker's list branch calls the function
on each item. If the item is a dict, it gets the injection. If
the item is a string (e.g. a `$ref`), it's skipped. Correct.

## Testing

Tests for `inject_additional_properties_false()`:

1. `default` as a plain object — **no** `additionalProperties` injected
2. `examples` as a list of objects — **no** mutation
3. `const` as an object — **no** mutation
4. `enum` as a list of objects — **no** mutation
5. `properties` with nested objects — **still** gets `additionalProperties`
6. `items` with nested object — **still** gets `additionalProperties`
7. `allOf` with nested object — **still** gets `additionalProperties`
8. Top-level object WITHOUT `type: "object"` but WITH `properties` — DOES get `additionalProperties: false` (the rule: `properties` implies object type even when `type` is absent; OpenAI strict mode rejects a properties object missing `additionalProperties: false` regardless of the stated type)

## Severity

**Resolved** (historically P1). The
original mutation affected strict-mode schemas (the only code
path that called the function); the corrupted data was sent to
OpenAI, whose response behavior was undefined. The fix
(structural-key filtering) shipped and is localized (one
function, well-tested). This section records the severity at the
time of the finding; it does not describe a live defect.
