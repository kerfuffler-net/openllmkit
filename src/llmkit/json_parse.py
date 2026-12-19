"""parse_json: the one-call front door over the JSON salvage ladder (llmkit.json_repair).

For consumers with a uniform policy. It runs the whole ladder (strip fence, decode, salvage,
repair) plus one last salvage+repair retry from the first ``{`` (recorded as an extra
``salvage_object`` step), and returns the object with the steps it needed, so a repair is never
invisible. Failure raises
:class:`~llmkit.errors.LLMKitJsonError` (``.rungs``, ``.diagnosis``). Dict only: a top-level array or
scalar is an error. Consumers that own their own policy (strike counting, re-prompts) compose from the
granular functions in ``llmkit.json_repair`` instead.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from llmkit.errors import (
    LLMKitJsonError,
    LLMKitRequestError,
)
from llmkit.json_repair import (
    decode_first_object, diagnose_json, repair_json, salvage_object, strip_fence,
)

__all__ = ["ParsedJson", "parse_json"]


@dataclass(frozen=True)
class ParsedJson:
    """A parsed JSON object plus the ladder steps that were needed (empty when the text was clean)."""

    data: dict[str, Any]
    steps: tuple[str, ...] = ()


def parse_json(text: str, *, strict: bool = False) -> ParsedJson:
    """Parse model text into a JSON object, repairing it deterministically when needed.

    Steps recorded (in order): ``strip_fence`` (a markdown fence was removed), ``salvage_object``
    (leading prose was skipped), then any repair rungs by name (``comments``, ``single_quotes``, ``control_chars``,
    ``prop_quote``, ``inner_quote``, ``py_literals``, ``close_brackets``, ``trailing_comma``). When leading prose precedes the
    object, the composition door's own trailing-prose retry records
    ``salvage_object`` plus the re-fired rungs (one ladder, one home --
    repair_json owns the retry). Trailing junk after a complete object is
    tolerated silently.
    Raises :class:`LLMKitJsonError` when nothing deterministic works, or when the JSON is valid but
    not an object. A non-string input raises :class:`LLMKitRequestError`.

    ``strict=True`` runs no ladder: only a clean in-line JSON object
    passes (no fence stripped, no leading prose skipped, no repair
    rung fired) -- the door a caller picks when "adopt any JSON
    found in the text" is the wrong default. The decode door's own
    trailing-junk tolerance stays.
    """
    if not isinstance(text, str):
        raise LLMKitRequestError(
            f"parse_json() expected a JSON object string, got {type(text).__name__}"
        )

    if strict:
        try:
            parsed = decode_first_object(text)
        except (json.JSONDecodeError, RecursionError) as e:
            raise LLMKitJsonError(
                "strict parse refused: the text is not a clean in-line JSON object",
                ("strict",),
                "strict=True accepts only a clean in-line JSON object; a "
                "fenced, prose-led, or damaged document needs one of the "
                "ladder's rungs -- pass strict=False (a pathologically "
                "deep nest refuses both doors).",
            ) from e
        except ValueError:
            # The decode door's own face (valid JSON, not an object);
            # both doors keep the same refusal.
            raise LLMKitJsonError(
                "response is valid JSON but not an object",
                ("decode",),
                "The top-level JSON value must be an object (a dict), not an array or scalar.",
            ) from None
        return ParsedJson(parsed, ())

    steps: list[str] = []
    stripped = strip_fence(text)
    if stripped != text and text.lstrip().startswith("```"):
        steps.append("strip_fence")
    try:
        return ParsedJson(decode_first_object(stripped), tuple(steps))
    except json.JSONDecodeError as e:
        err: Exception = e
    except RecursionError as e:
        # A parse tree past the reader's recursion budget rides the
        # same typed door: salvage still gets its rung.
        err = e
    except ValueError:
        raise LLMKitJsonError(
            "response is valid JSON but not an object",
            ("decode",),
            "The top-level JSON value must be an object (a dict), not an array or scalar.",
        ) from None
    try:
        salvaged = salvage_object(stripped)
    except RecursionError as e:
        raise LLMKitJsonError(
            "response is too deeply nested to parse",
            ("salvage_object",),
            "The JSON nests past the parser's recursion budget.",
        ) from e
    if salvaged is not None:
        return ParsedJson(salvaged[0], tuple(steps) + ("salvage_object",))
    repaired = repair_json(stripped)
    if repaired is not None:
        return ParsedJson(repaired[0], tuple(steps) + tuple(repaired[1]))
    # Failure rungs name the ACTUAL steps attempted, in order (the
    # same names the success path records -- "salvage_object", the
    # named repair rungs): consumer diagnostics that match on rung
    # names stay true on the failure face too.
    raise LLMKitJsonError(
        "could not parse model text as a JSON object",
        tuple(steps) + ("decode", "salvage_object", "repair"),
        diagnose_json(stripped, err).strip(),
    ) from err
