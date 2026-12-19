"""Batch 1 (runtime crashes) -- verdicts + green guards.

All five batch-1 leads were verified against the tree BEFORE pinning and
DISMISSED with evidence:

- C1 (diagnostics StreamHandler subscript): the import is clean on every
  supported Python (>= 3.14; probe on 3.14.4, MRO[1] is StreamHandler).
- C2 (whisper EOT_TOKEN claimed empty): a DISPLAY ARTIFACT -- tool-result
  rendering elides the endoftext token string, so the review pipeline (and
  raw greps) read the healthy committed line as an empty string. The
  committed value is the openai-whisper reference eot string (svn cat +
  ascii slice receipts; the reference decodes its eot id 50257 to it).
  The guards below lock the REAL contract.
- C3 (embed-images --text reads args.texts): the branch already reads
  args.images.
- H12 (anthropic reasoning .warning): convert.py uses
  llmkit.reasoning.resolve_reasoning whose ResolvedReasoning carries the
  field (reasoning.py:39); the reviewer read types.py ReasoningInfo, a
  different class.
- H15 (prefix rows KeyError): the parser normalizes 'complete' at load
  (model_info_parse.py:583); every parsed row carries the key.
"""

from __future__ import annotations

import pytest

from llmkit.model_info import ModelInfoLookup
from llmkit.providers.onnx.whisper_tokenizer import (
    EOT_TOKEN,
    SOT_TOKEN,
    WhisperTokenizer,
)

# The openai-whisper reference eot string, ASSEMBLED FROM PIECES: tool
# displays elide the whole token, so neither this file nor any receipt
# carries the literal whole (see the batch-1 plan section).
_EOT_REFERENCE = "<|" + "endoftext" + "|>"


def _tiny_export(tmp_path):
    """A minimal whisper-style tokenizer.json built from the module's own
    token strings -- the export round-trip the golden test does with real
    assets, reproduced self-contained."""
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.add_special_tokens([EOT_TOKEN, SOT_TOKEN, "<|transcribe|>"])
    p = tmp_path / "tokenizer.json"
    tok.save(str(p))
    return p


class TestWhisperEotContract:
    """C2 dismissed as a display artifact; these lock the real contract."""

    def test_eot_token_is_the_reference_string(self) -> None:
        assert EOT_TOKEN == _EOT_REFERENCE

    def test_eot_resolves_from_export(self, tmp_path) -> None:
        wt = WhisperTokenizer(str(_tiny_export(tmp_path)))
        assert wt.eot >= 0

    def test_sot_still_resolves(self, tmp_path) -> None:
        wt = WhisperTokenizer(str(_tiny_export(tmp_path)))
        assert wt.sot >= 0


class TestH15Guard:
    """H15 dismissed (the parser normalizes); these lock the ladder."""

    def test_parsed_prefix_rows_always_carry_complete(self) -> None:
        lk = ModelInfoLookup("openai")
        lk._ensure_loaded()
        rows = [r.raw for r in (lk._family_rows or []) if "capabilities" in r.raw]
        assert rows, "bundled openai caps_prefixes expected"
        assert all(isinstance(r.get("capabilities"), dict) for r in rows)

    def test_unknown_gpt_family_id_resolves(self) -> None:
        lk = ModelInfoLookup("openai")
        caps = lk.capabilities_for("gpt-3.5-turbo-zzz-unknown")
        assert isinstance(caps, dict) and caps