"""format_schema contract tests.

Two supported forms: ``ResponseSchema`` (full control -- strict
flag, provider-facing name) and a plain ``dict`` (the raw JSON
Schema body itself; non-strict, unnamed). The old
dict-with-magic-keys form (``strict``/``name`` extracted from the
dict) was removed: a dict now
passes through as-is.
"""

from __future__ import annotations

import json

import pytest

from llmkit.errors import LLMKitRequestError, LLMKitRequestTooLargeError
from llmkit.types import ResponseSchema, canonicalize_format_schema


def test_none_passes_through():
    assert canonicalize_format_schema(None) == (False, "", None)


def test_response_schema_full_control():
    rs = ResponseSchema(name="out", schema={"type": "object"}, strict=True)
    assert canonicalize_format_schema(rs) == (True, "out", {"type": "object"})


def test_dict_passes_unmangled_as_a_defensive_copy():
    body = {"type": "object", "properties": {"a": {"type": "string"}}}
    strict, name, schema_body = canonicalize_format_schema(body)
    assert strict is False
    assert name == ""
    # unmangled equal copy: provider wire injections never leak into
    # the caller's dict (the defensive-copy law)
    assert schema_body is not body
    assert schema_body == body


def test_dict_magic_keys_no_longer_extracted():
    """Top-level ``strict``/``name`` are ordinary JSON Schema keywords
    to the provider now -- they pass through as part of the body
    (the old form silently stripped them)."""
    body = {
        "strict": True,
        "name": "widget",
        "type": "object",
        "properties": {"strict": {"type": "boolean"}},
    }
    strict, name, schema_body = canonicalize_format_schema(body)
    assert strict is False
    assert name == ""
    assert schema_body == body


def test_dict_1mb_cap_enforced():
    big = {"type": "object", "properties": {"x": {"description": "y" * 1_100_000}}}
    with pytest.raises(LLMKitRequestTooLargeError, match="1 MB"):
        canonicalize_format_schema(big)


def test_response_schema_name_required_at_construction():
    """The nameless-strict guarantee moved to construction time:
    ResponseSchema rejects an empty name immediately (providers can
    never see a nameless strict schema; dicts are always
    non-strict)."""
    import pytest as _pytest

    with _pytest.raises(LLMKitRequestError, match="name is required"):
        ResponseSchema(name="", schema={"type": "object"}, strict=True)


def test_wrong_type_raises():
    with pytest.raises(LLMKitRequestError):
        canonicalize_format_schema(["not", "a", "schema"])


def test_cli_load_format_schema_wraps_strict(tmp_path):
    """The CLI always means strict enforcement: the file is a raw
    JSON Schema, wrapped in a ResponseSchema (name from the stem)."""
    from llmkit.cli_helpers.complete import load_format_schema

    f = tmp_path / "user_profile.json"
    f.write_text(json.dumps({"type": "object"}))
    rs, _err = load_format_schema(str(f))
    assert _err is None
    assert isinstance(rs, ResponseSchema)
    assert rs.strict is True
    assert rs.name == "user_profile"
    assert rs.schema == {"type": "object"}


def test_cli_load_format_schema_missing_file_returns_none():
    from llmkit.cli_helpers.complete import load_format_schema

    rs, err = load_format_schema("/nonexistent/nope.json")
    assert rs is None
    assert "cannot read format schema" in err


# -- shared spec 093 walker (now in llmkit.schema_utils) --------------


class TestSharedWalker:
    """The spec 093 structural-key walker moved to llmkit.schema_utils
    so OpenAI and Anthropic share one implementation.
    These mirror the original 093 guarantees from the new location."""

    def test_injects_on_every_object(self):
        from llmkit.schema_utils import inject_additional_properties_false as inj

        schema = {
            "type": "object",
            "properties": {"outer": {"type": "object", "properties": {"inner": {"type": "string"}}}},
        }
        result = inj(schema)
        assert result["additionalProperties"] is False
        assert result["properties"]["outer"]["additionalProperties"] is False

    def test_does_not_mutate_metadata_keys(self):
        from llmkit.schema_utils import inject_additional_properties_false as inj

        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "default": {"x": "hello"},
            "examples": [{"x": "a"}],
        }
        result = inj(schema)
        assert result["additionalProperties"] is False
        assert "additionalProperties" not in result["default"]
        for ex in result["examples"]:
            assert "additionalProperties" not in ex

    def test_non_dict_returns_unchanged(self):
        from llmkit.schema_utils import inject_additional_properties_false as inj

        assert inj("string") == "string"
        assert inj(42) == 42
        assert inj(None) is None

    def test_properties_imply_object_gets_injected(self):
        """A schema with `properties` but no `type` is an
        object in JSON Schema terms; OpenAI strict mode rejects it
        without `additionalProperties: false` regardless of `type`.
        Sub-nodes that are NOT objects (no type, no properties) stay
        clean."""
        from llmkit.schema_utils import inject_additional_properties_false as inj

        result = inj({"properties": {"a": {"type": "string"}}})
        assert result["additionalProperties"] is False
        # the string leaf is not an object -- it must NOT be polluted
        assert "additionalProperties" not in result["properties"]["a"]

    def test_nested_implied_object_gets_injected(self):
        from llmkit.schema_utils import inject_additional_properties_false as inj

        result = inj({"properties": {"b": {"properties": {"c": {"type": "integer"}}}}})
        assert result["additionalProperties"] is False
        assert result["properties"]["b"]["additionalProperties"] is False

    def test_cyclic_schema_raises_configuration_error(self):
        """a self-referential schema must fail loud with a
        configuration error, not a bare RecursionError."""
        import pytest
        from llmkit.schema_utils import inject_additional_properties_false as inj

        cyclic = {"type": "object", "properties": {}}
        cyclic["properties"]["self"] = cyclic
        with pytest.raises(LLMKitRequestError, match="nesting depth"):
            inj(cyclic)

    def test_deep_linear_schema_raises_configuration_error(self):
        """a pathologically deep (but acyclic) schema is
        bounded the same way."""
        import pytest
        from llmkit.schema_utils import inject_additional_properties_false as inj

        leaf = {"type": "string"}
        node = {"type": "object", "properties": {"leaf": leaf}}
        cur = node
        for _ in range(150):
            nxt = {"type": "object", "properties": {"leaf": leaf}}
            cur["properties"]["next"] = nxt
            cur = nxt
        with pytest.raises(LLMKitRequestError, match="nesting depth"):
            inj(node)


# -- spec 105 / D1: Anthropic fail-loud validator ---------------------


class TestAnthropicValidator:
    """validate_anthropic_format_schema rejects the documented
    unsupported JSON Schema features with a message naming the
    offending key (fail-loud before any HTTP traffic)."""

    def _validate(self, schema):
        from llmkit.schema_utils import validate_anthropic_format_schema

        validate_anthropic_format_schema(schema)

    def test_clean_schema_passes(self):
        self._validate({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name"],
            "additionalProperties": False,
        })

    def test_numeric_constraint_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="minimum"):
            self._validate({"type": "object", "properties": {"x": {"type": "number", "minimum": 0}}})

    def test_maxlength_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="maxLength"):
            self._validate({"type": "object", "properties": {"x": {"type": "string", "maxLength": 5}}})

    def test_additional_properties_true_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="additionalProperties"):
            self._validate({"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": True})

    def test_minitems_other_than_zero_one_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="minItems"):
            self._validate({"type": "object", "properties": {"x": {"type": "array", "minItems": 3}}})

    def test_minitems_zero_and_one_allowed(self):
        self._validate({"type": "object", "properties": {"a": {"type": "array", "minItems": 0}}})
        self._validate({"type": "object", "properties": {"b": {"type": "array", "minItems": 1}}})

    def test_one_of_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="oneOf"):
            self._validate({"type": "object", "properties": {"x": {"oneOf": [{"type": "string"}]}}})

    def test_unsupported_format_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="format"):
            self._validate({"type": "object", "properties": {"x": {"type": "string", "format": "regex"}}})

    def test_supported_format_allowed(self):
        self._validate({"type": "object", "properties": {"x": {"type": "string", "format": "email"}}})

    def test_complex_enum_member_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="enum"):
            self._validate({"type": "object", "properties": {"x": {"enum": [{"a": 1}]}}})

    def test_primitive_enum_allowed(self):
        self._validate({"type": "object", "properties": {"x": {"enum": ["a", "b", None, 1]}}})

    def test_all_of_with_ref_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="allOf"):
            self._validate({"type": "object", "allOf": [{"$ref": "#/$defs/x"}], "$defs": {"x": {"type": "object"}}})

    # -- backreference detection actually implemented ----
    # The marker scan must catch lookahead/lookbehind/\b AND
    # backreferences: "(a)\1" must not slip through. _BACKREF_RE
    # catches \1-\99 and \g<n> forms.

    def test_pattern_backreference_numeric_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="backreference"):
            self._validate({"type": "string", "pattern": r"(a)\1"})

    def test_pattern_backreference_g_form_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="backreference"):
            self._validate({"type": "string", "pattern": r"(a)\g<1>"})

    def test_pattern_two_digit_backref_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="backreference"):
            self._validate({"type": "string", "pattern": r"(a)(b)\12"})

    def test_pattern_clean_regex_allowed(self):
        self._validate({"type": "string", "pattern": r"^[a-z0-9]+$"})
        self._validate({"type": "string", "pattern": r"\d{3}"})

    def test_pattern_lookahead_still_rejected(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="lookahead"):
            self._validate({"type": "string", "pattern": r"(?=x)"})

    def test_pattern_class_and_escaped_faces_are_literals(self):
        """Class-member and escaped faces are literal, not assertions:
        lookaround/word-boundary tokens inside [ ... ] (or escaped
        anywhere) cannot assert, so they pass the scan."""
        self._validate({"type": "string", "pattern": r"[(?=]"})
        self._validate({"type": "string", "pattern": r"x[(?!]y"})
        self._validate({"type": "string", "pattern": r"[\\b]"})
        self._validate({"type": "string", "pattern": r"\\b"})

    def test_cyclic_schema_validator_raises_configuration_error(self):
        """the validator is depth-bounded too, not just the
        injection walker."""
        import pytest
        cyclic = {"type": "object", "properties": {}}
        cyclic["properties"]["self"] = cyclic
        with pytest.raises(LLMKitRequestError, match="nesting depth"):
            self._validate(cyclic)

    def test_nested_rejection_names_path(self):
        import pytest
        with pytest.raises(LLMKitRequestError, match="properties.x"):
            self._validate({"type": "object", "properties": {"x": {"type": "number", "maximum": 10}}})
