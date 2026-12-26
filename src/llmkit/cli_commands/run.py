"""One-shot subcommands that call the model or an estimator: transcribe, estimate, complete, embed, embed-images.
"""

from __future__ import annotations

from typing import Any
import json
import os
import sys
import time

from llmkit import (
    COMPLETE_CAPABILITY,
    EMBED_CAPABILITY,
    SPEAK_CAPABILITY,
    TRANSCRIBE_CAPABILITY,
    TextBlock,
    estimate_tokens,
)
from llmkit.cli_helpers.audio import read_audio_file
from llmkit.cli_helpers.cli_call import (
    EXIT_INTERNAL_ERROR, EXIT_OK, EXIT_USAGE_ERROR, cli_handle_error_debug,
)
from llmkit.cli_helpers.complete import (
    build_complete_messages,
    load_complete_images,
    load_complete_system,
    run_complete_non_stream,
    run_complete_stream,
)
from llmkit.cli_helpers.images import read_image_file
from llmkit.cli_helpers.model_parsing import guard_sampling_params
from llmkit.cli_helpers.output import render_vectors_table
from llmkit import cli_client
from llmkit.cli_options import (
    CompleteOptions,
    EmbedImagesOptions,
    EmbedOptions,
    EstimateOptions,
    SpeakOptions,
    TranscribeOptions,
)


def cmd_transcribe(opts: TranscribeOptions) -> int:
    """Local ONNX audio transcription from the CLI.

    Reads each AUDIO path as bytes, calls client.transcribe (no
    retries -- deterministic local calls), prints the text.
    Model resolution mirrors embed-images: --transcribe-model flag /
    LLMKIT_TRANSCRIBE_MODEL env; fail-closed error otherwise (there
    is no default transcription model).
    """
    if not opts.audio:
        print("Error: AUDIO argument is required", file=sys.stderr)
        return EXIT_USAGE_ERROR

    model = cli_client.resolve_model(opts.config, capability="transcribe")
    # falsy, not just None: an explicitly-empty --transcribe-model or
    # LLMKIT_TRANSCRIBE_MODEL ("") is "no value" -- the flag-or-env law
    # resolves it to None -- and the check refuses any empty-shaped
    # result.
    if not model:
        print(
            "Error: transcribe requires a model "
            "(e.g. --transcribe-model onnx/whisper-tiny or "
            "LLMKIT_TRANSCRIBE_MODEL); there is no default "
            "transcription model.",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    # Read files after the cheap model check: a missing path is a usage
    # error, fail before any client construction, and a forgotten model
    # refuses before the reads run. Same fail-early shape (and the same
    # shared read-all-inputs helper) as embed-images.
    audio = cli_client.read_all_inputs(opts.audio, read_audio_file)
    if audio is None:
        return EXIT_USAGE_ERROR

    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    try:
        ok = cli_client.require_capability(model, TRANSCRIBE_CAPABILITY, client)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    if not ok:
        return EXIT_USAGE_ERROR
    try:
        results = client.transcribe(
            audio, model=model, language=opts.language
        )
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

    # The CLI always passes a LIST (nargs="+"), so the client returns
    # a list of TranscriptionResult. The signature is a union (bytes-in
    # yields a single result), so narrow explicitly -- no cast.
    if not isinstance(results, list):
        results = [results]
    if len(results) != len(opts.audio):
        # A count mismatch is a usage error, not a silent pairing:
        # zip() would truncate and drop tail files -- every file in
        # the batch must land exactly once.
        print(
            f"Error: {len(opts.audio)} audio file(s) but the model "
            f"returned {len(results)} result(s) -- refusing to pair "
            f"by truncation",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR
    for path_str, r in zip(opts.audio, results):
        if opts.json:
            json.dump({"file": path_str, "text": r.text,
                       "language": r.language,
                       "duration": r.duration,
                       "note": r.note},
                      sys.stdout, indent=1)
            print()
        else:
            print(f"{path_str}: {r.text}")
            if r.note:
                print(f"  note: {r.note}", file=sys.stderr)
    return EXIT_OK


def cmd_speak(opts: SpeakOptions) -> int:
    """Local ONNX speech synthesis from the CLI.

    Calls client.speak (no retries -- deterministic local calls) and
    writes the WAV file. Model resolution mirrors transcribe:
    --tts-model flag / LLMKIT_SPEAK_MODEL env; fail-closed error
    otherwise (there is no default synthesis model).
    """
    if not opts.text or not opts.text.strip():
        print("Error: TEXT argument is required", file=sys.stderr)
        return EXIT_USAGE_ERROR

    model = cli_client.resolve_model(opts.config, capability="speak")
    # falsy, not just None: an explicitly-empty --tts-model or
    # LLMKIT_SPEAK_MODEL ("") is "no value" (the fail-closed
    # falsy-fill convention).
    if not model:
        print(
            "Error: speak requires a model (e.g. --tts-model onnx/ryan "
            "or LLMKIT_SPEAK_MODEL); there is no default synthesis "
            "model.",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    try:
        ok = cli_client.require_capability(model, SPEAK_CAPABILITY, client)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    if not ok:
        return EXIT_USAGE_ERROR
    try:
        r = client.speak(
            opts.text, model=model, speed=opts.speed,
            volume=opts.volume,
            sentence_pause_s=opts.sentence_pause_s,
            comma_pause_s=opts.comma_pause_s,
            voice=opts.voice,
        )
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    # The list face is the forward-compatible contract: no shipped
    # provider builds a list today, but the CLI writes one file and
    # must not silently drop segments (the transcribe face refuses a
    # mismatch loud; the speak face reads the same law).
    if isinstance(r, list):
        if not r:
            print(
                "Error: the synthesis model returned no voice segments.",
                file=sys.stderr,
            )
            return EXIT_USAGE_ERROR
        if len(r) > 1:
            print(
                f"Error: the synthesis model returned {len(r)} voice "
                "segments; this CLI writes one -- call the library "
                "(client.speak) and handle the list explicitly.",
                file=sys.stderr,
            )
            return EXIT_USAGE_ERROR
        r = r[0]
    stem = str(model).split("/")[-1] or "voice"
    # An explicit --out expands ~ like every other CLI file path.
    out = os.path.expanduser(opts.out) if opts.out else f"speak-{stem}.wav"
    try:
        with open(out, "wb") as f:
            f.write(r.audio)
    except OSError as e:
        print(f"Error: cannot write {out!r}: {e}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if opts.json:
        json.dump({"out": out, "duration": r.duration,
                   "sample_rate": r.sample_rate}, sys.stdout, indent=1)
        print()
    else:
        # The synthesis contract carries floats; a malformed payload
        # still formats honestly instead of dying mid-print.
        _dur = (f"{r.duration:.1f}s" if isinstance(r.duration, (int, float))
                else "?")
        _rate = (f"{r.sample_rate} Hz"
                 if isinstance(r.sample_rate, (int, float)) else "?")
        print(f"{out}: {_dur} speech, {_rate}")
    return EXIT_OK


def cmd_estimate(opts: EstimateOptions) -> int:
    """Estimate token count for a prompt (offline, any model).

    Default: the universal density estimator. --exact switches to the
    opt-in provider tier (local tiktoken / Anthropic round-trip /
    loaded Ollama model), which needs a configured provider client.
    """
    # --- gather the text: argument, --file, or stdin ---
    text = None
    if opts.file is not None:
        # The estimate --file face rides the capped reader like every
        # other CLI text read (a hostile file cannot grow this
        # process, however large the filesystem face is).
        from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES, read_capped_file

        data, err = read_capped_file(
            opts.file,
            DEFAULT_MAX_TEXT_BYTES,
            cannot_read=lambda p, e: f"Error: cannot read {p!r}: {e}",
            over_cap=lambda p, cap: (
                f"Error: cannot read {p!r}: exceeds the {cap} byte cap"),
        )
        if data is None:
            # The helper's contract: (None, err) with the reason in err.
            assert err is not None
            print(err, file=sys.stderr)
            return EXIT_USAGE_ERROR
        try:
            # The text face reads universal newlines: CRLF and bare CR
            # arrive identical to LF in the decoded text; the bytes
            # themselves stay capped raw.
            text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as e:
            # UnicodeDecodeError is a ValueError, not an OSError: a
            # binary --file is a caller mistake (clean UsageError
            # face), not a crash.
            print(f"Error: cannot read {opts.file!r}: {e}", file=sys.stderr)
            return EXIT_USAGE_ERROR
    elif opts.prompt is not None:
        text = opts.prompt
    else:
        from llmkit.cli_helpers.capped_read import DEFAULT_MAX_TEXT_BYTES

        try:
            text = sys.stdin.read(DEFAULT_MAX_TEXT_BYTES + 1)
            # The byte-count verify runs on the read result: a
            # multi-byte pipe can hold more characters than bytes,
            # so the bound is honest only in bytes.
        except (OSError, UnicodeDecodeError) as e:
            # UnicodeDecodeError is a ValueError, not an OSError: piped
            # binary bytes are a caller mistake (same clean UsageError
            # face as --file), not a crash.
            print(f"Error: cannot read stdin: {e}", file=sys.stderr)
            return EXIT_USAGE_ERROR
        if len(text.encode("utf-8")) > DEFAULT_MAX_TEXT_BYTES:
            # The pipe face rides the same byte cap as --file: the
            # bounded read (cap + 1 characters) bounds the memory like
            # the capped reader bounds a file, and a prompt over the
            # cap is a caller mistake (UsageError), not a crash.
            print(
                f"Error: stdin input exceeds the "
                f"{DEFAULT_MAX_TEXT_BYTES} byte cap",
                file=sys.stderr,
            )
            return EXIT_USAGE_ERROR

    if not text:
        print("Error: empty input (pass PROMPT, --file, or stdin)", file=sys.stderr)
        return EXIT_USAGE_ERROR

    # --- estimate (offline) or exact (provider tier) ---
    try:
        if opts.exact:
            # The shared provider resolution (no "mock" default here:
            # --exact errors when no provider is configured).
            provider = cli_client.resolve_provider(opts.config)
            # falsy, not None: an explicitly-empty LLMKIT_PROVIDER is
            # "no value" (fail-closed falsy-fill convention)
            if not provider:
                print(
                    "Error: --exact needs a provider with a real counting "
                    "mechanism. Set LLMKIT_PROVIDER (e.g. openai, anthropic, "
                    "ollama, vllm) or pass --provider; the default offline "
                    "estimate needs no provider.",
                    file=sys.stderr,
                )
                return EXIT_USAGE_ERROR
            # --exact needs a model: exact counting is tokenizer-specific.
            # The default model axis resolves the flag OR LLMKIT_MODEL
            # (flag-or-env law; the same face every other consumer rides) --
            # an empty value is no value, never an empty model string.
            model = cli_client.resolve_model(opts.config, capability="estimate")
            if not model:
                print(
                    "Error: --exact needs a model: exact counting is "
                    "tokenizer-specific. Set default_model or pass --model "
                    "(or set LLMKIT_MODEL); the default offline estimate "
                    "needs no model.",
                    file=sys.stderr,
                )
                return EXIT_USAGE_ERROR
            client = cli_client.build_client_tracked(opts.config)
            prov = client.get_provider(provider)
            n = prov.exact_tokens(text, model=model)
            if opts.json:
                json.dump({"tokens": n, "exact": True},
                          sys.stdout, indent=1)
                print()
            else:
                print(f"{n} tokens (exact, {provider})")
            return EXIT_OK

        est = estimate_tokens(
            text,
            model=cli_client.resolve_model(opts.config, capability="estimate"),
        )
        if opts.json:
            json.dump({"tokens": est.tokens, "low": est.low,
                       "high": est.high, "confidence": est.confidence},
                      sys.stdout, indent=1)
            print()
        else:
            # one human line; the confidence tier rides along so an
            # estimate is never mistaken for a count
            note = "" if est.confidence == "model" else (
                f"  [{est.confidence} calibration: unknown model]")
            print(f"{est.tokens} tokens (est. range {est.low}-{est.high})"
                  f"{note}")
        return EXIT_OK
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)


def cmd_complete(opts: CompleteOptions) -> int:
    """One-shot completion: resolve the model (capability ``complete``,
    refusing any empty-shaped resolution), load images/system/format-schema,
    build the messages, guard sampling params, then run the stream or
    non-stream path — every failure face (usage guards, builder,
    capability check, the call itself) returns its categorised exit code
    through the shared handlers instead of raising."""
    if not opts.prompt:
        print("Error: PROMPT argument is required", file=sys.stderr)
        return EXIT_USAGE_ERROR

    model = cli_client.resolve_model(opts.config, capability="complete")
    # falsy, not just None: an explicitly-empty --model or LLMKIT_MODEL
    # ("") is "no value" -- the flag-or-env law resolves it to None --
    # and the check refuses any empty-shaped result.
    if not model:
        print(
            "Error: --model is required (or set LLMKIT_MODEL env var)",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    image_blocks, image_error = load_complete_images(opts)
    if image_error is not None:
        print(image_error, file=sys.stderr)
        return EXIT_USAGE_ERROR

    system_result, system_error = load_complete_system(opts)
    if system_error is not None:
        print(system_error, file=sys.stderr)
        return EXIT_USAGE_ERROR
    assert system_result is not None
    system, format_schema = system_result

    content: list[Any] = [TextBlock(opts.prompt), *image_blocks]
    messages = build_complete_messages(system, content)

    options: dict[str, Any] = {}
    if opts.temperature is not None:
        options["temperature"] = opts.temperature
    if opts.max_tokens is not None:
        options["max_tokens"] = opts.max_tokens

    try:
        guard_sampling_params(options, model)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    try:
        ok = cli_client.require_capability(model, COMPLETE_CAPABILITY, client)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    if not ok:
        return EXIT_USAGE_ERROR
    t0 = time.time()
    if opts.stream:
        return run_complete_stream(
            client, opts, messages, model, options, format_schema, t0
        )
    return run_complete_non_stream(
        client, opts, messages, model, options, format_schema, t0
    )


def cmd_embed(opts: EmbedOptions) -> int:
    """Embed one or more TEXT arguments with an explicitly chosen model —
    fail-closed on a missing/empty resolution (the model prefix is the
    routing authority; the mock stays reachable via ``--model
    mock/compass``), capability-check it embed-capable, then print either
    the vectors table (``--text``) or the full JSON."""
    if not opts.texts:
        print("Error: at least one TEXT argument is required", file=sys.stderr)
        return EXIT_USAGE_ERROR

    model = cli_client.resolve_model(opts.config, capability="embed")
    # falsy, not just None: an explicitly-empty --embed-model or
    # LLMKIT_EMBED_MODEL ("") is "no value" -- the flag-or-env law
    # resolves it to None -- and the check refuses any empty-shaped
    # result.
    if not model:
        # Fail closed: an explicit model is required -- the model
        # prefix is the routing authority, and the mock stays
        # reachable via --model mock/compass.
        print(
            "Error: --model is required "
            "(or set LLMKIT_EMBED_MODEL); e.g. openai/text-embedding-3-small "
            "or mock/compass",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    # Capability check: reject chat-only models for embed.
    try:
        ok = cli_client.require_capability(model, EMBED_CAPABILITY, client)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    if not ok:
        return EXIT_USAGE_ERROR
    try:
        vectors = client.embed(opts.texts, model=model)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

    if len(vectors) != len(opts.texts):
        # A count mismatch is a usage error, not a silent pairing:
        # zip() would truncate; every input must land exactly once.
        print(
            f"Error: {len(opts.texts)} text(s) but the model returned "
            f"{len(vectors)} vector(s) -- refusing to pair by truncation",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    if opts.text:
        print(render_vectors_table(opts.texts, vectors))
    else:
        return _print_vectors_json(vectors)
    return EXIT_OK


def _print_vectors_json(vectors: Any) -> int:
    """Print vectors as indented JSON (the embed faces' default).

    A vector element that is not JSON-native is an internal error at
    the print face, never a raw interpreter traceback.
    """
    try:
        print(json.dumps(vectors, indent=2))
    except (TypeError, ValueError) as e:
        print(f"Error: cannot serialize vectors: {e}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR
    return EXIT_OK


def cmd_embed_images(opts: EmbedImagesOptions) -> int:
    """Local ONNX image embeddings from the CLI.

    Reads each IMAGE path as bytes, calls client.embed_images
    (no retries -- deterministic local calls), prints vectors.
    Model resolution mirrors embed: the --model flag / the
    LLMKIT_EMBED_MODEL env (one flag, one env -- there is no
    separate --embed-model or --provider flag on the embed
    commands), fail-closed otherwise.
    """
    model = cli_client.resolve_model(opts.config, capability="embed")
    # falsy, not just None: an explicitly-empty --embed-model or
    # LLMKIT_EMBED_MODEL ("") is "no value" -- the flag-or-env law
    # resolves it to None -- and the check refuses any empty-shaped
    # result.
    if not model:
        print(
            "Error: embed-images requires a model "
            "(e.g. --model onnx/clip-vit-b32-vision or "
            "LLMKIT_EMBED_MODEL); there is no default image "
            "embedding model.",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    # Read files after the cheap model check: a missing path is a
    # usage error, fail before any client construction. Read through
    # read_image_file() so the 20 MB MAX_IMAGE_BYTES cap applies here
    # too. The
    # read-each-file loop is the shared cli_client.read_all_inputs helper
    # (transcribe runs the same shape with the audio reader).
    images = cli_client.read_all_inputs(opts.images, read_image_file)
    if images is None:
        return EXIT_USAGE_ERROR

    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    try:
        ok = cli_client.require_capability(model, EMBED_CAPABILITY, client)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    if not ok:
        return EXIT_USAGE_ERROR
    try:
        vectors = client.embed_images(images, model=model)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

    if len(vectors) != len(images):
        # A count mismatch is a usage error, not a silent pairing:
        # zip() would truncate; every input must land exactly once.
        print(
            f"Error: {len(images)} image(s) but the model returned "
            f"{len(vectors)} vector(s) -- refusing to pair by truncation",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    if opts.text:
        print(render_vectors_table(opts.images, vectors))
    else:
        return _print_vectors_json(vectors)
    return EXIT_OK
