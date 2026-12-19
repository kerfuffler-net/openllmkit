"""Vendored KV-cache manager for the Whisper merged-decoder ONNX loop.

Transcription task. ~150 lines, no transformers/torch.
Owns the per-step past key/value tensors of a single
:meth:`OnnxProvider.transcribe` call: state must not leak across
callers, so the manager is constructed per call (per chunk, since the
prompt changes) and discarded after.

Targets the standard optimum/transformers.js Whisper export's
``decoder_model_merged.onnx`` graph convention (asserted at manager
construction, so a non-conforming graph fails loud at the first
transcribe step):

- inputs: ``input_ids [B, L]``, ``encoder_hidden_states [B, S, D]``,
  ``use_cache_branch [1]`` (bool: False = prefill, True = decode
  step), and per layer ``past_key_values.{i}.{decoder,encoder}.{key,
  value}`` each ``[B, H, past_len, hd]``
- outputs: ``logits [B, L, V]`` and per layer
  ``present.{i}.{decoder,encoder}.{key,value}``

The manager is graph-agnostic about depth: it counts the
``past_key_values.N.*`` inputs the session declares and allocates
matching zero-length empty pasts (head count and head_dim are taken
from the declared input SHAPE; batch rides 1 -- the transcription
surface executes one request at a time).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from llmkit.errors import LLMKitConfigurationError

if TYPE_CHECKING:
    # Annotations only -- the runtime dep rides the [onnx] extra and
    # is imported lazily at the use sites (empty/feed_dict).
    import numpy as np

_PAST_RE = re.compile(
    r"^past_key_values\.(\d+)\.(decoder|encoder)\.(key|value)$"
)
_PRESENT_RE = re.compile(
    r"^present\.(\d+)\.(decoder|encoder)\.(key|value)$"
)


class WhisperKVCache:
    """Per-call KV-cache bookkeeping for one decoder session.

    Args:
        session: the ``onnxruntime.InferenceSession`` for
            ``decoder_model_merged.onnx`` (shapes are read from its
            declared input/output names and shapes -- nothing
            model-specific is hard-coded beyond the graph convention).
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        # layer index -> {"decoder": {"key": arr, "value": arr}, ...}
        self._past: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        # the session's declared past/present names, keyed for fast feed
        self._past_inputs: dict[tuple[int, str, str], str] = {}
        for inp in session.get_inputs():
            m = _PAST_RE.match(inp.name)
            if m is not None:
                self._past_inputs[(int(m.group(1)), m.group(2), m.group(3))] = inp.name
        self._present_outputs: dict[tuple[int, str, str], str] = {}
        for out in session.get_outputs():
            m = _PRESENT_RE.match(out.name)
            if m is not None:
                self._present_outputs[(int(m.group(1)), m.group(2), m.group(3))] = out.name
        if not self._past_inputs or not self._present_outputs:
            raise LLMKitConfigurationError(
                "whisper decoder graph does not follow the "
                "past_key_values.N.{decoder,encoder}.{key,value} / "
                "present.N.* convention; got inputs "
                f"{[i.name for i in session.get_inputs()]}"
            )
        required = ("input_ids", "encoder_hidden_states", "use_cache_branch")
        declared_in = {i.name for i in session.get_inputs()}
        missing = sorted(name for name in required if name not in declared_in)
        if missing:
            raise LLMKitConfigurationError(
                f"whisper decoder graph lacks required scalar input(s) "
                f"{missing}; declared: {sorted(declared_in)}")
        declared_out = {o.name for o in session.get_outputs()}
        if "logits" not in declared_out:
            raise LLMKitConfigurationError(
                f"whisper decoder graph lacks the 'logits' output; "
                f"declared: {sorted(declared_out)}")
        # head count / head_dim / batch taken from the DECLARED input
        # shapes ([batch, heads, past_len, head_dim]) -- not hard-coded.
        first = next(iter(self._past_inputs))
        inp = next(
            i for i in session.get_inputs()
            if i.name == self._past_inputs[first]
        )
        shape = list(inp.shape)  # e.g. ['batch_size', 6, 'past_len', 64]
        self._batch = 1
        try:
            self._n_heads = int(shape[1])
        except (TypeError, ValueError, IndexError):
            raise LLMKitConfigurationError(  # pragma: no cover -- export anomaly
                f"cannot read head count from decoder input shape {shape}"
            ) from None
        try:
            self._head_dim = int(shape[3])
        except (TypeError, ValueError, IndexError):
            raise LLMKitConfigurationError(
                f"cannot read head dim from decoder input shape {shape}"
            ) from None
        self._n_layers = 1 + max(i for (i, _, _) in self._past_inputs)

    # ------------------------------------------------------------------
    # Empty (prefill) pasts
    # ------------------------------------------------------------------

    def empty(self) -> None:
        """Reset to zero-length pasts (prefill state)."""
        import numpy as np  # lazy: the onnx extra owns this dep

        z: tuple[int, int, int, int] = (self._batch, self._n_heads, 0, self._head_dim)
        self._past = {
            layer: {
                part: {
                    slot: np.zeros(z, dtype=np.float32)
                    for slot in ("key", "value")
                }
                for part in ("decoder", "encoder")
            }
            for layer in range(self._n_layers)
        }

    # ------------------------------------------------------------------
    # Feed / update
    # ------------------------------------------------------------------

    def feed_dict(
        self, *, input_ids: np.ndarray, encoder_hidden_states: np.ndarray,
        use_cache_branch: bool,
    ) -> dict[str, Any]:
        """The full decoder feed for one step: the three scalar inputs
        plus every packed past tensor."""
        import numpy as np  # lazy: the onnx extra owns this dep

        feed: dict[str, Any] = {
            "input_ids": input_ids.astype(np.int64),
            "encoder_hidden_states": encoder_hidden_states,
            "use_cache_branch": np.array([use_cache_branch], dtype=np.bool_),
        }
        for (layer, part, slot), name in self._past_inputs.items():
            feed[name] = self._past[layer][part][slot]
        return feed

    def update_from_outputs(self, outputs: dict[str, np.ndarray]) -> None:
        """Adopt the session's ``present.*`` outputs as the new pasts.

        Graph contract: on
        the decode branch (``use_cache_branch=True``) the encoder
        ``present.N.encoder.*`` outputs are EMPTY placeholder tensors
        -- the encoder K/V is computed once at prefill and carried
        unchanged through the loop. Empty presents are therefore
        ignored (the cached prefill tensors are kept); non-empty
        presents are adopted. Feeding the empty placeholders back
        would corrupt the cache from the second step on.
        """
        for (layer, part, slot), name in self._present_outputs.items():
            arr = outputs[name]
            # A non-array output is convention drift, not an empty
            # tensor: adopting it as a placeholder would keep stale
            # cache state, so the typed refusal carries the same
            # ConfigurationError law the matching-past arm below does.
            try:
                _size = arr.size
            except AttributeError:
                raise LLMKitConfigurationError(  # pragma: no cover -- convention drift
                    f"present.{layer}.{part}.{slot} output is "
                    f"{type(arr).__name__}, not an array")
            if _size == 0:
                continue  # decode-branch placeholder: keep the cached past
            if slot not in self._past.get(layer, {}).get(part, {}):
                raise LLMKitConfigurationError(  # pragma: no cover -- convention drift
                    f"present.{layer}.{part}.{slot} with no matching past"
                )
            self._past[layer][part][slot] = arr