"""ONNX embedding I/O registries: the named image/text transforms and output postprocesses a model
entry in data/onnx_models.json selects (data selects, code implements), plus the shared output-index
and runtime-dimension checks and the onnxruntime session providers. Pure functions, no provider state.
"""

from __future__ import annotations

import threading

from typing import Any

from llmkit.errors import LLMKitConfigurationError


#: onnxruntime session providers for every session this package builds
#: (local CPU inference).
ORT_EXECUTION_PROVIDERS = ["CPUExecutionProvider"]


# ---------------------------------------------------------------------------
# I/O registries: data selects, code implements.
# A model entry names a transform/postprocess; the registry maps the
# name to the implementation. Unknown names fail the LOAD (named),
# not the first call. A genuinely new algorithm is a code edit
# (registry entry + tests) -- the expected, deliberate escape hatch.
# ---------------------------------------------------------------------------

TRANSFORMS: dict[str, Any] = {}
POSTPROCESSES: dict[str, PostprocessContract] = {}


class PostprocessContract:
    """One io-contract postprocess row: the function plus its
    tensor contract. Dispatch reads the row's ``consumes_masks``
    law -- never the row's name prefix."""

    def __init__(self, fn: Any, consumes_masks: bool) -> None:
        self.fn = fn
        self.consumes_masks = consumes_masks


def _want_name(want: type | tuple[type, ...]) -> str:
    if isinstance(want, tuple):
        return " or ".join(t.__name__ for t in want)
    return want.__name__


def _require_param(
    params: dict[str, Any], key: str, want: type | tuple[type, ...],
    transform: str, of: tuple[type, ...] | None = None,
) -> Any:
    """One io-param read face: a missing key or a wrong-typed value
    refuses with the typed data-contract error -- a malformed
    onnx_models.json entry is a configuration failure, never a bare
    KeyError/TypeError at call time. ``of`` adds an element-type gate
    for list params: every member carries one of the wanted element
    types, so bad recipe data refuses here instead of dying as a
    numpy conversion error downstream."""
    if key not in params:
        raise LLMKitConfigurationError(
            f"onnx {transform}: io param {key!r} missing")
    val = params[key]
    # bool is an int subclass: a JSON `true` must not silently act
    # as 1 -- bool is excluded from EVERY want (int or (int, float)
    # or any future union), not just the bare-int one.
    ok = isinstance(val, want) and not isinstance(val, bool)
    if not ok:
        raise LLMKitConfigurationError(
            f"onnx {transform}: io param {key!r} must be "
            f"{_want_name(want)}, got "
            f"{type(val).__name__}")
    if of is not None and isinstance(val, list):
        for member in val:
            # The scalar gate's law, one face more: bool is an int
            # subclass, so int in of alone excludes it -- a future
            # of=(int,) list param cannot admit a JSON true.
            member_ok = isinstance(member, of) and not (
                isinstance(member, bool) and int in of)
            if not member_ok:
                raise LLMKitConfigurationError(
                    f"onnx {transform}: io param {key!r} entries "
                    f"must be {_want_name(of)}, got "
                    f"{type(member).__name__}")
    return val


def _require_int_param(
    params: dict[str, Any], key: str, default: int, transform: str,
) -> int:
    """The optional io-param read face: absent keeps its default; a
    wrong-typed value (bool included -- bool is an int subclass)
    refuses with the typed data-contract error. A non-positive value
    refuses too (counts feed slice arithmetic)."""
    val = params.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise LLMKitConfigurationError(
            f"onnx {transform}: io param {key!r} must be int, "
            f"got {type(val).__name__}")
    if val < 1:
        # Counts are positive by contract: a zero or negative rides
        # into slice arithmetic (ids[:-5]) as a silent wrong answer.
        raise LLMKitConfigurationError(
            f"onnx {transform}: io param {key!r} must be a positive "
            f"int, got {val}")
    return val


def _require_rel_cfg(
    cfg: dict[str, Any], key: str, transform: str, model: str,
) -> str:
    """One task_config relative-path read face: a missing or empty
    key reads as "" (the missing-file gate downstream names it), and
    a non-string value refuses with the typed data-contract error --
    a malformed onnx_models.json entry is a configuration failure,
    never a bare TypeError inside _resolve_within's joinpath."""
    val = cfg.get(key)
    if val is None or val == "":
        return ""
    if not isinstance(val, str):
        raise LLMKitConfigurationError(
            f"onnx {transform} model {model!r}: task_config {key!r} "
            f"must be a string (relative to the model dir), got "
            f"{type(val).__name__}")
    return val


def _transform_image_resize_normalize(
    img_bytes: bytes, params: dict[str, Any], np: Any
) -> Any:
    """The v1 CLIP recipe (behavior unchanged): decode, optional
    center crop, resize, /255, (x-mean)/std, HWC -> CHW."""
    from io import BytesIO

    from PIL import Image  # lazy: only the onnx path needs it

    size = int(_require_param(
        params, "resize", int, "image_resize_normalize"))
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    if params.get("center_crop", True):
        side = min(w, h)
        img = img.crop(
            ((w - side) // 2, (h - side) // 2,
             (w + side) // 2, (h + side) // 2)
        )
    img = img.resize((size, size))
    arr = np.array(img).astype("float32") / 255.0
    mean = np.array(
        _require_param(
            params, "mean", list, "image_resize_normalize",
            of=(int, float)),
        dtype="float32")
    std = np.array(
        _require_param(
            params, "std", list, "image_resize_normalize",
            of=(int, float)),
        dtype="float32")
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)  # HWC -> CHW

TRANSFORMS["image_resize_normalize"] = _transform_image_resize_normalize


def _string_recipe_param(params: dict[str, Any], key: str) -> str:
    """A recipe param that must be a string: a wrong-typed value (a
    number, a list, a dict) refuses typed -- silent str() coercion
    would prepend quietly wrong prefix text to every embed."""
    from llmkit.errors import LLMKitConfigurationError
    v = params.get(key, "")
    if isinstance(v, str):
        return v
    raise LLMKitConfigurationError(
        f"onnx: recipe param {key!r} must be a string, got "
        f"{type(v).__name__}")


def resolve_input_prefix(params: dict[str, Any], input_type: str | None) -> str:
    """Text prefix for input_type: None -> special_token (today's behavior);
    query/document -> the model's declared query_prefix/document_prefix.
    An undeclared prefix refuses (never a silent bare embed)."""
    if input_type is None:
        return _string_recipe_param(params, "special_token")
    key = f"{input_type}_prefix"
    if key not in params:
        from llmkit.errors import LLMKitNotSupportedError
        raise LLMKitNotSupportedError(
            provider="onnx", capability=f"embed input_type={input_type}",
            hint=f"the model entry declares no {key}")
    return _string_recipe_param(params, key)


def _require_text_tensor_names(tensor: dict[str, Any], model: str) -> list[str]:
    """The text-embed io tensor contract: the plural ``names`` form with
    >= 2 entries (input ids, attention mask). A singular or short tensor
    block is broken bundle data and refuses typed, never a bare
    IndexError/KeyError at call time."""
    names = tensor.get("names")
    if not isinstance(names, list) or len(names) < 2:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: text embed io needs tensor.names with "
            f">= 2 entries (input ids, attention mask); got "
            f"{tensor.get('names')!r}")
    return names


_TEXT_FEED_ROLES = ("input_ids", "attention_mask", "token_type_ids")


def _require_text_feed_roles(names: list[str], model: str) -> list[str]:
    """The text-embed feed law: each contract ``names`` entry names
    its role (input_ids / attention_mask / token_type_ids). The
    feeds build BY NAME -- the list's order never encodes a role, so
    a reordered or role-renamed contract clears the role check and
    an unknown role refuses typed instead of silently feeding data
    to the wrong tensor."""
    if any(not isinstance(n, str) for n in names):
        raise LLMKitConfigurationError(
            f"onnx {model!r}: text embed tensor.names entries must be "
            f"strings (feed roles), got "
            f"{[type(n).__name__ for n in names if not isinstance(n, str)]}"
        )
    unknown = sorted(n for n in names if n not in _TEXT_FEED_ROLES)
    if unknown:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: text embed tensor.names entries must be "
            f"feed roles (input_ids / attention_mask / "
            f"token_type_ids); unknown: {unknown}"
        )
    if len(set(names)) != len(names):
        raise LLMKitConfigurationError(
            f"onnx {model!r}: text embed tensor.names repeats an entry "
            f"(contracts name each feed once)"
        )
    missing = sorted(
        r for r in _TEXT_FEED_ROLES
        if r in ("input_ids", "attention_mask") and r not in names
    )
    if missing:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: text embed tensor.names must name "
            f"input_ids and attention_mask; missing: {missing}"
        )
    return names


def _transform_bert_wordpiece(
    text: str, params: dict[str, Any], np: Any
) -> dict[str, Any]:
    """The text-embedding recipe (text modality):
    WordPiece-tokenize via the model's tokenizer.json, emit the
    BERT triple (input_ids, attention_mask, token_type_ids) as
    int64 rows, padded to the batch max. The special_token param
    (e.g. nomic's 'search_query: ') prefixes the text per the
    model's usage contract."""
    tok = _load_tokenizer(str(
        _require_param(params, "tokenizer_file", str, "bert_wordpiece")))
    max_len = _require_int_param(params, "max_length", 512, "bert_wordpiece")
    prefix = _string_recipe_param(params, "special_token")
    enc = tok.encode(prefix + str(text))
    ids = enc.ids[:max_len]
    return {"input_ids": ids,
            "attention_mask": enc.attention_mask[:max_len],
            "token_type_ids": enc.type_ids[:max_len]}


_TOKENIZER_CACHE: dict[str, Any] = {}
_TOKENIZER_LOCK = threading.Lock()


def clear_caches() -> None:
    """Empty the module's tokenizer cache.

    Process-global module state keyed by resolved path:
    entries re-load lazily on the next tokenizer load. A
    provider close() never clears it -- the cache is shared
    by every live instance and a teardown must not drop
    another instance's warm state.
    """
    _TOKENIZER_CACHE.clear()


def _load_tokenizer(path: str) -> Any:
    """One Tokenizer per resolved path.

    The embed path used to reload the tokenizer for every text
    in a batch -- ms-scale work repeated per row. Cached on the
    path the PROVIDER resolved (embed resolves against
    model_dir once per call; a changed file on disk mid-process
    is not re-read).
    """
    tok = _TOKENIZER_CACHE.get(path)
    if tok is None:
        # Two threads missing at once is the only race: the first-load
        # build serializes under the lock (a hit above is a plain
        # atomic dict read), so exactly one Tokenizer is built per
        # path.
        with _TOKENIZER_LOCK:
            # Re-check under the lock: a waiter's winner may already
            # have stored while this caller waited.
            tok = _TOKENIZER_CACHE.get(path)
            if tok is None:
                try:
                    from tokenizers import Tokenizer  # lazy: text path only

                    tok = Tokenizer.from_file(path)
                except Exception as e:
                    raise LLMKitConfigurationError(
                        f"onnx provider: tokenizer load failed for {path!r}: "
                        f"{type(e).__name__}: {e}") from e
                _TOKENIZER_CACHE[path] = tok
    return tok


TRANSFORMS["bert_wordpiece"] = _transform_bert_wordpiece


def _postprocess_raw(outputs: Any, np: Any) -> list[list[float]]:
    """Identity for non-embedding uses: rows as-is."""
    return [row.tolist() for row in outputs]


def _postprocess_unit_normalize(outputs: Any, np: Any) -> list[list[float]]:
    """The v1 behavior: unit-normalize each row so dot == cosine."""
    norms = np.linalg.norm(outputs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = outputs / norms
    return [row.tolist() for row in unit]


def _postprocess_masked_mean_pool_normalize(
    outputs: Any, np: Any, masks: Any = None
) -> list[list[float]]:
    """Token-level hidden states -> sentence vectors: masked mean
    pool over the sequence axis, then unit-normalize (dot ==
    cosine). The mask arrives from the transform (the model
    contract: pool only attended positions)."""
    if masks is not None:
        m = np.asarray(masks, dtype="float32")[:, :, None]
        pooled = (np.asarray(outputs) * m).sum(axis=1) /                  np.maximum(m.sum(axis=1), 1.0)
    else:
        pooled = np.asarray(outputs).mean(axis=1)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = pooled / norms
    return [row.tolist() for row in unit]


POSTPROCESSES["masked_mean_pool_normalize"] = PostprocessContract(
    _postprocess_masked_mean_pool_normalize, True)


POSTPROCESSES["raw"] = PostprocessContract(_postprocess_raw, False)
POSTPROCESSES["unit_normalize"] = PostprocessContract(
    _postprocess_unit_normalize, False)


def resolve_transform_row(
    name: Any, io: dict[str, Any], model: str, face: str
) -> Any:
    """The transform dispatch face: contract value -> registry row.

    The typed mirror of resolve_postprocess_row: an absent or unknown
    name refuses with the known set -- never the bare KeyError a dict
    index rides (the dispatch face matches the postprocess half's).
    """
    if not isinstance(name, str) or not name:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: io {face} transform must name a registry "
            f"row (known: {sorted(TRANSFORMS)})"
        )
    row = TRANSFORMS.get(name)
    if row is None:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: unknown io.{face}.transform {name!r} "
            f"(known: {sorted(TRANSFORMS)})"
        )
    return row


def resolve_postprocess_row(
    name: Any, io: dict[str, Any], model: str
) -> PostprocessContract:
    """The one dispatch face: contract value -> registry row. An
    absent or unknown name refuses typed with the known set -- never
    a bare dict KeyError -- and the dispatch law rides the returned
    row (``consumes_masks``), not the name."""
    if not isinstance(name, str) or not name:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: io {io.get('modality', '?')} output "
            f"postprocess must name a registry row "
            f"(known: {sorted(POSTPROCESSES)})"
        )
    row = POSTPROCESSES.get(name)
    if row is None:
        raise LLMKitConfigurationError(
            f"onnx {model!r}: unknown io.output.postprocess {name!r} "
            f"(known: {sorted(POSTPROCESSES)})"
        )
    return row


def resolve_out_index(sess: Any, select: Any) -> int:
    """The one ``io.output.select`` -> output-index resolution.

    An int select passes through (a 0-based output position); a name
    select resolves against the graph's output names. Shared by
    embed_images and embed (the resolution was duplicated verbatim).
    """
    if isinstance(select, int) and not isinstance(select, bool):
        # bool is an int subclass: a JSON `true` must not silently
        # select output 1 (True == 1). The name-resolution refusal
        # below is the face.
        return select
    try:
        return [o.name for o in sess.get_outputs()].index(select)
    except ValueError as e:
        # A name select pointing nowhere is a configuration mistake,
        # typed per the taxonomy: list.index's bare ValueError
        # surfaced straight to the caller.
        raise LLMKitConfigurationError(
            f"no output named {select!r} in the session's outputs"
        ) from e


def check_runtime_embedding_dim(
    model: str, outputs: Any, np: Any, dim: Any,
) -> None:
    """The one runtime ``embedding_dim`` check.

    The runtime half of the dim contract: a symbolic (dynamic) graph
    dim could not be checked at session build, so the concrete
    runtime last dim must agree with the declared embedding_dim from
    onnx_models.json's io contract. Shared by embed_images and embed;
    each caller passes the io.output row's declared dim.
    """
    if dim is not None and int(np.shape(outputs)[-1]) != int(dim):
        # Broken install (bundled io contract vs loaded graph disagree
        # at runtime).
        raise LLMKitConfigurationError(
            f"onnx provider: {model!r} outputs "
            f"{np.shape(outputs)[-1]} dims at runtime, but "
            f"onnx_models.json declares embedding_dim={dim!r}"
        )
