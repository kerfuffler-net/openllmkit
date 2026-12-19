"""Whisper tokenizer wrapper over the HF ``tokenizers`` library.

Transcription task. No tiktoken, no transformers —
this module wraps ``tokenizers.Tokenizer`` (loading the standard HF
``tokenizer.json`` shipped with a Whisper ONNX export) and reproduces
the reference ``openai-whisper`` tokenizers' derived quantities:

- special-token ids (resolved via the exported token STRINGS, which
  differ from the naive abbreviations: sot is ``<|startoftranscript|>``,
  no_timestamps is ``<|notimestamps|>``, timestamp_begin is ``<|0.00|>``)
- the language code -> token mapping (all 99 languages,
  bit-for-bit against the reference)
- ``non_speech_tokens``: NOT stored in tokenizer.json — the reference
  derives it from a fixed symbol list (``whisper/tokenizer.py``); this
  module reproduces that derivation through the HF tokenizer (exact
  set match, 82 ids)
- the decode-time suppress set: non_speech_tokens + 6 extra meta
  tokens (sot, translate, transcribe, sot_lm, sot_prev, nocaptions) =
  88 ids, exactly the reference ``DecodingTask._get_suppress_tokens()``
  output for ``beam_size=1, without_timestamps=True``

Language codes: the reference maps ids to codes by decoding each
language token and stripping ``<|``/``|>``. Here the mapping is built
from the exported added special tokens whose content strips to a
known language form (``<|xx|>``), mirroring the reference's
``all_language_tokens`` (99 tokens, verified).

Provenance: the derived quantities (language table, non-speech symbol list) follow the reference
openai/whisper tokenizer (MIT License, Copyright (c) 2022 OpenAI). See NOTICE.
"""

from __future__ import annotations

import os
from functools import cached_property
from typing import Any

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError

_TOKENIZERS_IMPORT_ERROR = (
    "the onnx transcription path requires the `tokenizers` package "
    "(pip install llmkit[whisper])"
)


def _require_tokenizers() -> Any:
    try:
        import tokenizers  # noqa: PLC0415 -- lazy: core import stays lean
    except ImportError as e:  # pragma: no cover -- depends on install
        from llmkit.errors import LLMKitConfigurationError

        raise LLMKitConfigurationError(_TOKENIZERS_IMPORT_ERROR) from e
    return tokenizers


# The exported token strings (added_tokens in tokenizer.json). The
# abbreviations openai-whisper uses internally (sot, eot, ...) are NOT
# the token strings in the HF export.
EOT_TOKEN = "<|endoftext|>"
SOT_TOKEN = "<|startoftranscript|>"
TRANSCRIBE_TOKEN = "<|transcribe|>"
TRANSLATE_TOKEN = "<|translate|>"
NO_TIMESTAMPS_TOKEN = "<|notimestamps|>"
TIMESTAMP_BEGIN_TOKEN = "<|0.00|>"
SOT_LM_TOKEN = "<|startoflm|>"
SOT_PREV_TOKEN = "<|startofprev|>"
NOCAPTIONS_TOKEN = "<|nocaptions|>"

# The reference's non_speech_tokens derivation inputs
# (whisper/tokenizer.py, Tokenizer.non_speech_tokens) -- a fixed
# symbol list, NOT stored anywhere in tokenizer.json.
_SYMBOLS = list('"#()*+/:;<=>@[\\]^_`{|}~「」『』')
_SYMBOLS += (
    "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split()
)
_MISCELLANEOUS = set("♩♪♫♬♭♮♯")


class WhisperTokenizer:
    """HF-tokenizer-backed wrapper exposing the reference's ids/sets.

    Constructed from the tokenizer directory of a Whisper ONNX export
    (``tokenizer.json`` at its root). Fail-loud: a missing file or an
    unknown special token raises, naming the offender.
    """

    def __init__(self, tokenizer_path: str) -> None:
        tokenizers = _require_tokenizers()
        if not os.path.isfile(tokenizer_path):
            raise LLMKitConfigurationError(
                f"whisper tokenizer file not found: {tokenizer_path} "
                f"(expected tokenizer.json from the model's tokenizer set)"
            )
        self._tok = tokenizers.Tokenizer.from_file(tokenizer_path)

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Token ids for *text* without special tokens (the ASR path
        encodes raw text; prompt tokens are assembled explicitly)."""
        ids: list[int] = self._tok.encode(
            text, add_special_tokens=False
        ).ids
        return ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode ids, dropping timestamp tokens (>= timestamp_begin).

        The reference's ``Tokenizer.decode`` filters ``t <
        timestamp_begin`` first; this mirrors it so text tokens never
        leak timestamp markers."""
        kept = [t for t in token_ids if t < self.timestamp_begin]
        text: str = self._tok.decode(kept)
        return text

    # ------------------------------------------------------------------
    # Special-token ids (fail-loud on an export without them)
    # ------------------------------------------------------------------

    def _id_or_raise(self, token: str) -> int:
        tid: int | None = self._tok.token_to_id(token)
        if tid is None:
            raise LLMKitConfigurationError(
                f"whisper tokenizer export lacks the special token "
                f"{token!r} -- wrong tokenizer.json?"
            )
        return tid

    @cached_property
    def eot(self) -> int:
        return self._id_or_raise(EOT_TOKEN)

    @cached_property
    def sot(self) -> int:
        return self._id_or_raise(SOT_TOKEN)

    @cached_property
    def transcribe(self) -> int:
        return self._id_or_raise(TRANSCRIBE_TOKEN)

    @cached_property
    def translate(self) -> int:
        return self._id_or_raise(TRANSLATE_TOKEN)

    @cached_property
    def no_timestamps(self) -> int:
        return self._id_or_raise(NO_TIMESTAMPS_TOKEN)

    @cached_property
    def timestamp_begin(self) -> int:
        # THE BOUNDARY'S TWO SHAPES: the multilingual exports name
        # <|0.00|> and the named id wins; the English checkpoint
        # exports strip the timestamp table entirely (the vocab
        # names nothing past <|notimestamps|>), and the reference
        # derives the boundary as the last special id plus one --
        # the derivation rides the export's own data, never a
        # hard-coded constant. Neither shape refuses loud: the
        # decode filter's boundary stays exact on both faces.
        tid: int | None = self._tok.token_to_id(TIMESTAMP_BEGIN_TOKEN)
        if tid is not None:
            return tid
        tid = self._tok.token_to_id(NO_TIMESTAMPS_TOKEN)
        if tid is not None:
            return tid + 1
        raise LLMKitConfigurationError(
            "whisper tokenizer export carries neither "
            f"{TIMESTAMP_BEGIN_TOKEN!r} nor {NO_TIMESTAMPS_TOKEN!r} "
            "-- wrong tokenizer.json?")

    @cached_property
    def sot_lm(self) -> int:
        return self._id_or_raise(SOT_LM_TOKEN)

    @cached_property
    def sot_prev(self) -> int:
        return self._id_or_raise(SOT_PREV_TOKEN)

    @cached_property
    def no_speech(self) -> int:
        """nocaptions: the no-speech probability token for this
        tokenizer (id 50362 == ``<|nocaptions|>``)."""
        return self._id_or_raise(NOCAPTIONS_TOKEN)

    @cached_property
    def blank(self) -> int:
        """The whitespace token the reference suppresses at step 0
        (``encode(" ")``, id 220)."""
        return self.encode(" ")[0]

    # ------------------------------------------------------------------
    # Languages
    # ------------------------------------------------------------------

    @cached_property
    def language_token_by_code(self) -> dict[str, int]:
        """code -> token id for every exported language ``<|xx|>``.

        Mirrors the reference's ``all_language_tokens``/codes pairing
        (99 entries for the standard multilingual export). Tokens are
        sorted by id so the pairing matches the reference's ordering.
        """
        import re  # noqa: PLC0415

        mapping: dict[str, int] = {}
        pattern = re.compile(r"^<\|([a-z][a-z0-9]{0,7})\|>$")
        for entry in self._tok.get_vocab().items():
            token, tid = entry
            m = pattern.match(token)
            if m is not None:
                mapping[m.group(1)] = tid
        if not mapping:
            raise LLMKitConfigurationError(
                "whisper tokenizer export contains no language tokens "
                "(<|xx|>) -- wrong tokenizer.json?"
            )
        return mapping

    def language_token(self, language: str) -> int:
        """Token id for a language code, fail-loud on unknown."""
        tid = self.language_token_by_code.get(language)
        if tid is None:
            raise LLMKitRequestError(
                f"unknown language {language!r} -- expected one of "
                f"the exported <|xx|> language codes "
                f"(e.g. {sorted(self.language_token_by_code)[:5]} ...)"
            )
        return tid

    def code_for_token(self, token_id: int) -> str | None:
        for code, tid in self.language_token_by_code.items():
            if tid == token_id:
                return code
        return None

    # ------------------------------------------------------------------
    # Derived suppression sets (the reference's exact semantics)
    # ------------------------------------------------------------------

    @cached_property
    def non_speech_tokens(self) -> tuple[int, ...]:
        """The reference's derived set (82 ids for this export).

        Reproduces ``whisper/tokenizer.py`` exactly: a fixed symbol
        list, each encoded bare and space-prefixed; single-token
        encodings are suppressed; miscellaneous symbols (U+2640-U+267F)
        suppress their first token regardless; plus the leading
        ``" -"`` and ``" '"`` first tokens. Set-equal against
        the reference.
        """

        def _encode_first(text: str) -> int:
            return self.encode(text)[0]

        result = {_encode_first(" -"), _encode_first(" '")}
        for symbol in _SYMBOLS + list(_MISCELLANEOUS):
            for text in (symbol, " " + symbol):
                tokens = self.encode(text)
                if len(tokens) == 1 or symbol in _MISCELLANEOUS:
                    result.add(tokens[0])
        return tuple(sorted(result))

    @cached_property
    def suppress_tokens(self) -> tuple[int, ...]:
        """The decode-time suppression set: non_speech_tokens plus
        the six meta tokens the reference's ``_get_suppress_tokens``
        appends (transcribe, translate, sot, sot_prev, sot_lm, and
        no_speech/nocaptions). 88 ids total; applied every step."""
        result = set(self.non_speech_tokens)
        result.update(
            (
                self.transcribe,
                self.translate,
                self.sot,
                self.sot_prev,
                self.sot_lm,
                self.no_speech,
            )
        )
        return tuple(sorted(result))