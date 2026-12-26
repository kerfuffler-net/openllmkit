"""The onnx provider's embedding face (image + text vectors), as a
mixin ``OnnxProvider`` composes.

Holds the io-contract/session machinery and the ``embed``/
``embed_images`` pair with its async twins. Reads the provider's
state (``_recipes``, ``_sessions``, ``_session_lock``, ``_model_dir``)
and the provider's ``_resolve_within`` confinement; the capability
row declares the ``input_type`` embed door.
"""

from __future__ import annotations

import asyncio

from pathlib import Path
from typing import Any, cast

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)
from llmkit.providers.onnx.embed_io import (
    ORT_EXECUTION_PROVIDERS,
    check_runtime_embedding_dim,
    resolve_input_prefix,
    resolve_out_index,
    resolve_postprocess_row,
    resolve_transform_row,
    _require_text_feed_roles,
    _require_text_tensor_names,
)
from llmkit.providers.onnx.provider_host import ProviderHost

# The io-contract dtype -> the ORT tensor-type spelling, one home.
_ORT_DTYPE_NAMES = {"float32": "float", "float64": "double"}

class OnnxEmbeddingApi(ProviderHost):

    def _io_contract_for(self, model: str) -> dict[str, Any]:
        """The model entry's ``io`` block.

        The transform/postprocess NAME validation runs at load
        time (_load_recipes); this method's job is retrieval + the
        fail-loud for an entry that lacks the names it would need
        at run time (non-embed entries legitimately omit them).
        """
        entry = self._recipes.get(model)
        io = (entry or {}).get("io")
        if not isinstance(io, dict):
            raise LLMKitConfigurationError(
                f"onnx provider: no io contract for model {model!r} "
                f"(expected an entry in onnx_models.json with an "
                f"'io' block)"
            )
        transform = (io.get("input") or {}).get("transform")
        if transform is None:
            raise LLMKitConfigurationError(
                f"onnx provider: {model!r} io contract names no "
                f"transform (the model cannot run without one)"
            )
        postprocess = (io.get("output") or {}).get("postprocess")
        if postprocess is None:
            raise LLMKitConfigurationError(
                f"onnx provider: {model!r} io contract names no "
                f"postprocess (the model cannot run without one)"
            )
        return io

    def _require_modality(self, model: str, io: dict[str, Any], want: str, method: str, other: str) -> None:
        """Refuse a method that does not match the model's declared input modality with a typed
        error, never a raw KeyError on a missing tensor key."""
        have = (io.get("input") or {}).get("modality")
        if have != want:
            raise LLMKitNotSupportedError(
                provider=self.provider_key,
                capability=f"{method} on a {have} model",
                hint=f"{model!r} takes {have} input; use {other}()",
            )

    # ------------------------------------------------------------------
    # Session lifecycle (lazy-load, one per model, locked)
    # ------------------------------------------------------------------

    def _session_for(self, model: str) -> Any:
        """Return the model's cached session, building it lazily.

        Single-flight: the first caller builds under the session
        lock while the rest re-check and ride the cache; the io
        tensor-contract validation runs while building (see
        ``_validate_tensor_contract``).
        """
        sess = self._sessions.get(model)
        if sess is not None:
            return sess
        with self._session_lock:
            sess = self._sessions.get(model)  # re-check under lock
            if sess is not None:
                return sess
            weights = self._resolve_within(f"{model}.onnx")
            if not weights.is_file():
                raise LLMKitConfigurationError(
                    f"onnx provider: model file not found: {weights} "
                    f"(model_dir={str(self._model_dir)!r})"
                )
            # The optional import rides INSIDE the try: a missing
            # onnxruntime install is a configuration face, not a bare
            # ImportError leaking to the caller (the taxonomy's
            # optional-dependency law; the whisper/piper loaders
            # wrap theirs the same way).
            try:
                import onnxruntime as ort  # lazy: core import stays lean
                sess = ort.InferenceSession(
                    str(weights), providers=ORT_EXECUTION_PROVIDERS
                )
            except ImportError as e:
                raise LLMKitConfigurationError(
                    f"onnx provider: onnxruntime is not installed "
                    f"(pip install onnxruntime; {model!r} needs it)"
                ) from e
            except Exception as e:
                # A session build crash is a broken install (bad or
                # corrupt weights), typed per the taxonomy.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} session build failed "
                    f"({type(e).__name__}): {e}"
                ) from e
            # Session-build validation of the io
            # contract against the REAL graph. The tensor name must
            # exist (a wrong name fails loud here, not silently);
            # static dims must agree with the declared shape
            # (symbolic dims -- ints, strings -- are checked at
            # runtime in embed_images). Non-embedding models
            # (transcription entries) have no io contract and skip
            # this block.
            io = (self._recipes.get(model) or {}).get("io")
            if isinstance(io, dict):
                self._validate_tensor_contract(model, sess, io)
            self._sessions[model] = sess
            return sess

    def _validate_tensor_contract(
        self, model: str, sess: Any, io: dict[str, Any]
    ) -> None:
        """The ``io.input.tensor`` contract vs the graph's declared
        input: name must match, declared static dims must agree.
        The ``io.output.select`` (name or index) must resolve; the
        optional declared ``embedding_dim`` must agree with the
        selected output's static last dim (dynamic -- checked at
        runtime)."""
        tensor = ((io.get("input") or {}).get("tensor")) or {}
        graph_in = sess.get_inputs()
        # TWO FEED SHAPES: v1 single 'name' (one
        # tensor) or the multi-feed 'names' (the BERT triple:
        # input_ids/attention_mask/token_type_ids). Either every
        # named input must exist; neither present fails loud.
        feed_names = []
        if tensor.get("name") is not None:
            feed_names = [tensor["name"]]
        elif tensor.get("names") is not None:
            feed_names = list(tensor["names"])
            # An explicitly-empty names list is a malformed contract
            # (no inputs to feed): fail loud here, typed, instead of
            # a downstream IndexError on the shape check.
            if not feed_names:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} io.input.tensor "
                    f"'names' is an empty list (no inputs to feed)"
                )
        else:
            raise LLMKitConfigurationError(
                f"onnx provider: {model!r} io.input.tensor lacks a "
                f"'name' or 'names' (the graph input(s) to feed)"
            )
        for name in feed_names:
            if name not in [i.name for i in graph_in]:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} io.input.tensor name "
                    f"{name!r} is not an input of the graph "
                    f"(graph inputs: {[i.name for i in graph_in]}) -- "
                    f"wrong .onnx file or stale io contract"
                )
        by_name = {i.name: i for i in graph_in}
        declared_dtype = tensor.get("dtype")
        if declared_dtype is not None:
            # The io contract's dtype is validated at session build,
            # per the spec: a wrong dtype would ride silently into
            # every call until the runtime fed garbage. Numpy names
            # map to the ORT tensor-type spelling; an unknown name
            # rides its own spelling.
            expected = "tensor(" + _ORT_DTYPE_NAMES.get(
                declared_dtype, declared_dtype) + ")"
            # The declared dtype carries to EVERY fed tensor (the
            # BERT triple rides int64 uniformly): each named feed is
            # checked, not just the first.
            for name in feed_names:
                actual_type = by_name[name].type
                if actual_type != expected:
                    raise LLMKitConfigurationError(
                        f"onnx provider: {model!r} io.input.tensor "
                        f"declares dtype {declared_dtype!r} but the "
                        f"graph input {name!r} carries "
                        f"{actual_type!r} -- wrong .onnx file or "
                        f"stale io contract"
                    )
        declared_shape = tensor.get("shape") or []
        if declared_shape:
            # The declared shape carries to EVERY fed tensor: each
            # named feed is checked, not just the first.
            for name in feed_names:
                actual = by_name[name].shape
                # Compare the STATIC dims only (skip dim 0 = batch
                # axis; symbolic actual dims are unconstrained strings)
                for pos, want in enumerate(declared_shape[1:], start=1):
                    if isinstance(want, bool):
                        # bool is an int subclass: a JSON true/false
                        # would ride the plain int check as a 1/0 dim
                        # -- malformed io contract, refuse typed.
                        raise LLMKitConfigurationError(
                            f"onnx provider: {model!r} "
                            f"io.input.tensor.shape dim {pos} is a "
                            f"JSON boolean; declare an integer dim")
                    if not isinstance(want, int):
                        continue  # symbolic declared dim: nothing to check
                    if pos >= len(actual):
                        raise LLMKitConfigurationError(
                            f"onnx provider: {model!r} "
                            f"io.input.tensor.shape {declared_shape} "
                            f"has more dims than the graph input "
                            f"{name!r} ({actual})"
                        )
                    got = actual[pos]
                    try:
                        got_int = int(got)
                    except (TypeError, ValueError):
                        continue  # symbolic graph dim: checked at runtime
                    if got_int != want:
                        raise LLMKitConfigurationError(
                            f"onnx provider: {model!r} "
                            f"io.input.tensor.shape declares "
                            f"dim {pos}={want}, but the graph input "
                            f"{name!r} declares {got_int} -- wrong "
                            f".onnx file or stale io contract"
                        )
        out = io.get("output") or {}
        select = out.get("select")
        graph_outs = sess.get_outputs()
        if isinstance(select, int) and not isinstance(select, bool):
            # bool is an int subclass: a JSON true/false would pass the
            # plain int check and index the graph as 0/1 -- the runtime
            # resolver already excludes it; the build guard refuses the
            # same face.
            if not 0 <= select < len(graph_outs):
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} io.output.select index "
                    f"{select} out of range (graph has "
                    f"{len(graph_outs)} outputs)"
                )
            out_meta = graph_outs[select]
        else:
            if select is None:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} io.output lacks "
                    f"'select' (output name or 0-based index; index "
                    f"0 is NOT assumed -- a graph may have several)"
                )
            named = [o for o in graph_outs if o.name == select]
            if not named:
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} io.output.select "
                    f"{select!r} is not an output of the graph "
                    f"(graph outputs: {[o.name for o in graph_outs]})"
                )
            out_meta = named[0]
        # optional embedding_dim: static last-dim check (dynamic ->
        # runtime, in embed_images)
        dim = out.get("embedding_dim")
        if isinstance(dim, bool):
            # bool is an int subclass: a JSON true/false would ride
            # the int() cast as 1/0 -- malformed io contract, typed.
            raise LLMKitConfigurationError(
                f"onnx provider: {model!r} weights output "
                f"embedding_dim is a JSON boolean; declare an integer dim")
        if dim is not None and not isinstance(dim, (int, float)):
            # A non-numeric dim (a string, a dict) would crash the
            # int() cast as a bare ValueError: malformed io contract,
            # refuse typed.
            raise LLMKitConfigurationError(
                f"onnx provider: {model!r} weights output "
                f"embedding_dim must be a number, got {type(dim).__name__}")
        if dim is not None and out_meta.shape:
            try:
                last_dim = int(out_meta.shape[-1])
            except (TypeError, ValueError):
                last_dim = None  # dynamic -- checked at runtime
            if last_dim is not None and last_dim != int(dim):
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} weights output "
                    f"{last_dim} dims, but onnx_models.json declares "
                    f"embedding_dim={dim!r} -- wrong .onnx file or "
                    f"stale io contract"
                )

    # ------------------------------------------------------------------
    # embed_images: the one capability
    # ------------------------------------------------------------------

    def embed_images(
        self, model: str, images: list[bytes]
    ) -> list[list[float]]:
        """Embed raw image bytes -> vectors per the io contract.

        The transform and postprocess are named by the model's
        ``io`` block (data); the graph input name comes from the
        validated tensor contract. Returns one vector per image,
        in order.

        An empty ``images`` list returns ``[]`` -- matching every
        other embed method in the codebase (``np.stack([])`` would
        otherwise raise before the session is even built).
        """
        # The door refuses a bare bytes/bytearray BEFORE every other
        # face: a bare bytes is ONE image, not a batch of them, and
        # an empty bytes must not ride the empty-list return.
        if isinstance(images, (bytes, bytearray)):
            raise LLMKitRequestError(
                "embed_images() takes a list of bytes objects; a bare "
                "bytes is one image, pass a list of them")
        if not images:
            return []
        # The elements type at the door, BEFORE the session/modality
        # lookups: caller-input validation precedes resource
        # acquisition, and the door answers without any install
        # state (the transform would raise bare TypeError inside
        # BytesIO, far from the boundary).
        for i, img_bytes in enumerate(images):
            if not isinstance(img_bytes, (bytes, bytearray)):
                raise LLMKitRequestError(
                    f"embed_images() images[{i}] must be bytes, got "
                    f"{type(img_bytes).__name__}")
        # The modality gate reads the contract BEFORE the session
        # build: the refusal's error class never depends on
        # filesystem or session state (an absent weights file
        # cannot change it).
        io = self._io_contract_for(model)
        self._require_modality(model, io, "image", "embed_images", "embed")
        sess = self._session_for(model)
        # The runtime boundary maps every non-LLMKitError escape
        # (numpy arithmetic, transform internals, ORT calls, the
        # named postprocess) into LLMKitError's bare base -- a
        # local-compute fault never rides the retry classifier;
        # typed faces re-raise untouched.
        try:
            import numpy as np  # lazy: only the onnx path needs it

            input_block = io["input"]
            tensor_block = input_block["tensor"]
            if tensor_block.get("names") is not None:
                # The image modality feeds a single tensor: the transform
                # produces one ndarray stream. A multi-feed contract (the
                # text side's 'names' shape) would leave no 'name' to
                # feed -- refuse typed instead of a bare KeyError.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} declares multi-feed "
                    f"io.input.tensor 'names'; embed_images feeds a single "
                    f"tensor -- use the text modality or fix the contract"
                )
            input_name = tensor_block["name"]
            transform = resolve_transform_row(
                input_block["transform"], io, model, "input")
            out_block = io["output"]
            pp_row = resolve_postprocess_row(
                out_block.get("postprocess"), io, model)
            if pp_row.consumes_masks:
                # An image batch carries no attention rows: the pooling
                # postprocess would have nothing to mask by -- the
                # contract's dispatch law rides the row, not the name.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} postprocess "
                    f"{out_block.get('postprocess')!r} consumes mask rows; "
                    "an image batch carries none -- use a mask-free "
                    "postprocess"
                )
            postprocess = pp_row.fn
            select = out_block["select"]
            out_index = resolve_out_index(sess, select)

            try:
                batch = np.stack(
                    [transform(img_bytes, input_block.get("params") or {}, np)
                     for img_bytes in images]
                ).astype("float32")
            except (OSError, ValueError) as e:
                # A malformed image rides UnidentifiedImageError (an
                # OSError subclass) out of PIL: typed at the boundary,
                # never a bare escape.
                raise LLMKitRequestError(
                    f"embed_images() failed to decode an image: {e}") from e

            outputs = sess.run(None, {input_name: batch})[out_index]
            # Runtime half of the embedding_dim check: dynamic output
            # dims (symbolic in the graph) could not be checked at
            # session build; the concrete runtime shape must agree.
            check_runtime_embedding_dim(
                model, outputs, np, out_block.get("embedding_dim"))
            return cast("list[list[float]]", postprocess(outputs, np))
        except LLMKitError:
            raise
        except Exception as e:
            raise LLMKitError(
                f"onnx provider: {model!r} runtime failure "
                f"({type(e).__name__}): {e}"
            ) from e

    # embed/aembed accept input_type ("query"/"document") -- declared
    # embed/aembed accept input_type ("query"/"document") -- the
    # capability declaration rides OnnxProvider (the composed class).
    def _resolve_tokenizer_file(self, tok_rel: str) -> Path:
        """Resolve a data-named tokenizer file against model_dir, confined.

        Resolution is model_dir-first and ``_resolve_within``-confined;
        absent files fail loud (no search) -- a same-named file in
        the working directory never shadows the real tokenizer."""
        resolved = self._resolve_within(tok_rel)
        if not resolved.is_file():
            raise LLMKitConfigurationError(
                f"onnx provider: {tok_rel!r} not found under "
                f"model_dir={str(self._model_dir)!r} -- fail-loud, "
                f"no search"
            )
        return resolved

    def embed(
        self, model: str, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        """Embed text strings -> vectors per the io contract (the
        text modality: local, deterministic, guaranteed
        -- no server dependency). Same doctrine as embed_images:
        transforms and postprocess named by data, tensor contract
        validated, empty list -> []."""
        # The door refuses a bare string BEFORE every other face: a
        # str iterates character by character and would silently
        # produce one embedding per character, and an EMPTY string
        # must not ride the empty-list return either (batch shape
        # is a list, not a string -- the discipline transcribe
        # uses).
        if isinstance(texts, str):
            raise LLMKitRequestError(
                "embed() takes a list of strings; pass a list "
                "(['hello']), not a bare string")
        if not texts:
            return []
        # The elements type at the door, BEFORE the session/contract
        # lookups: caller-input validation precedes resource
        # acquisition (the transform would str()-coerce a non-string
        # and mask the caller's bug).
        for i, t in enumerate(texts):
            if not isinstance(t, str):
                raise LLMKitRequestError(
                    f"embed() texts[{i}] must be a str, got "
                    f"{type(t).__name__}")
        # The modality gate reads the contract BEFORE the session
        # build: the refusal's error class never depends on
        # filesystem or session state (an absent weights file
        # cannot change it).
        io = self._io_contract_for(model)
        self._require_modality(model, io, "text", "embed", "embed_images")
        sess = self._session_for(model)
        # The runtime boundary maps every non-LLMKitError escape
        # (numpy arithmetic, transform internals, ORT calls, the
        # named postprocess) into LLMKitError's bare base -- a
        # local-compute fault never rides the retry classifier;
        # typed faces re-raise untouched.
        try:
            import numpy as np  # lazy: only the onnx path needs it

            input_block = io["input"]
            names = _require_text_feed_roles(
                _require_text_tensor_names(input_block["tensor"], model), model)
            transform = resolve_transform_row(
                input_block["transform"], io, model, "input")
            out_block = io["output"]
            pp_row = resolve_postprocess_row(
                out_block.get("postprocess"), io, model)
            postprocess = pp_row.fn
            select = out_block["select"]

            params = dict(input_block.get("params") or {})
            params["special_token"] = resolve_input_prefix(params, input_type)
            tok_rel = params.get("tokenizer_file", "")
            if tok_rel is not None and not isinstance(tok_rel, str):
                # A non-string recipe value is an io-param data-contract
                # face, typed beside the file resolver's law (a
                # str()-coercion would hand a bogus path to the
                # resolver instead of refusing).
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} params['tokenizer_file'] "
                    f"is {type(tok_rel).__name__}, not a string")
            tok_rel = tok_rel if isinstance(tok_rel, str) else ""
            if tok_rel:
                # model_dir-first and confined: a same-named
                # working-dir file must not shadow the real tokenizer
                # and bypass the confinement.
                params["tokenizer_file"] = str(
                    self._resolve_tokenizer_file(tok_rel)
                )
            rows = [transform(t, params, np)
                    for t in texts]
            longest = max(len(r["input_ids"]) for r in rows)
            # The pad target honors the contract's declared static
            # sequence dim when one is named: static-shaped graphs
            # reject short (and long) batches at runtime -- the build
            # check validates the dim, so the feed must ride it, and
            # a row the declared dim cannot carry refuses typed (the
            # transform's max_length disagrees with the contract --
            # nothing truncates behind the caller's back). Symbolic
            # declared dims and shapeless contracts keep the
            # batch-max face (any length rides).
            declared_shape = input_block["tensor"].get("shape") or []
            static_T = (
                declared_shape[1]
                if len(declared_shape) > 1
                and isinstance(declared_shape[1], int)
                and not isinstance(declared_shape[1], bool)
                else None
            )
            if static_T is not None:
                if longest > static_T:
                    raise LLMKitConfigurationError(
                        f"onnx provider: {model!r} "
                        f"io.input.tensor.shape declares a static "
                        f"sequence dim {static_T}, but a row encodes "
                        f"{longest} tokens (the transform's "
                        f"max_length disagrees with the declared dim)"
                        f" -- fix the contract or the transform params")
                T = static_T
            else:
                T = longest

            def pad(vals: list[int]) -> list[int]:
                return vals + [0] * (T - len(vals))

            # Feeds build BY ROLE KEY: each contract name IS its role
            # (validated); the list's order never wires an assignment.
            feeds = {
                "input_ids": np.array([pad(r["input_ids"]) for r in rows],
                                      dtype="int64"),
                "attention_mask": np.array(
                    [pad(r["attention_mask"]) for r in rows],
                    dtype="int64"),
            }
            if "token_type_ids" in names:
                feeds["token_type_ids"] = np.array(
                    [pad(r["token_type_ids"]) for r in rows],
                    dtype="int64")
            out_index = resolve_out_index(sess, select)

            outputs = sess.run(None, feeds)[out_index]
            check_runtime_embedding_dim(
                model, outputs, np, out_block.get("embedding_dim"))
            if not pp_row.consumes_masks and np.ndim(outputs) == 3:
                # A mask-free postprocess over a token-level (3-d) output
                # would normalize per token and return per-token rows --
                # refuse; per-token pooling rides a consumes_masks row.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} postprocess "
                    f"{out_block.get('postprocess')!r} leaves "
                    f"{np.ndim(outputs)}-d token-level outputs unmasked "
                    "-- pool in-graph or name a consumes_masks postprocess"
                )
            if pp_row.consumes_masks and np.ndim(outputs) == 2:
                # The symmetric face: a mask-consuming postprocess over
                # an already-pooled (2-d) output has no token axis to
                # mask -- refuse typed beside the mask-free gate above.
                raise LLMKitConfigurationError(
                    f"onnx provider: {model!r} postprocess "
                    f"{out_block.get('postprocess')!r} consumes mask "
                    f"rows but the output is {np.ndim(outputs)}-d "
                    "(already pooled in-graph) -- name a mask-free "
                    "postprocess")
            result: list[list[float]]
            if pp_row.consumes_masks:
                # padded like the input tensors: a ragged mask list cannot become an array
                result = postprocess(
                    outputs, np, [pad(r["attention_mask"]) for r in rows])
            else:
                result = postprocess(outputs, np)
            return result
        except LLMKitError:
            raise
        except Exception as e:
            raise LLMKitError(
                f"onnx provider: {model!r} runtime failure "
                f"({type(e).__name__}): {e}"
            ) from e

    async def aembed(
        self, model: str, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        """Async surface: deterministic local call, no retry
        (honest semantics); the sync embed is exact. Per-item work
        is ms-scale and seconds-scale only at large batch sizes --
        hop to a worker thread so the event loop keeps serving
        other tasks (the same profile law as the transcription
        and synthesis halves)."""
        return await asyncio.to_thread(
            self.embed, model, texts, input_type=input_type
        )

    async def aembed_images(
        self, model: str, images: list[bytes]
    ) -> list[list[float]]:
        """Async surface: image embedding is ms-scale per item
        (seconds at large batches) -- hop to a worker thread so
        the event loop keeps serving other tasks (the same
        profile law as the transcription and synthesis
        halves)."""
        return await asyncio.to_thread(self.embed_images, model, images)