"""Argparse setup for the llmkit CLI.

Separates CLI structure (argparse) from CLI logic (subcommand
handlers).

What lives here:
- ``build_parser()`` -- the top-level argparse.ArgumentParser with
  all subcommands and their flags.
- ``add_provider_flags()`` -- the shared per-provider flags
  (--model, --ollama-base-url, --anthropic-base-url, etc.) added
  to each subcommand that needs provider config.

What does NOT live here:
- Subcommand handlers (``_cmd_complete``, ``_cmd_chat``, etc.) --
  they orchestrate helpers and return exit codes.
- Output formatting -- in ``cli_helpers/output.py``.
- Provider config resolution -- in cli.py.
"""

from __future__ import annotations

import argparse

from llmkit import LLMKIT_EMBED_MODEL, LLMKIT_MODEL

# One row per provider-override flag: (args dest, CLI flag, provider
# key, config key, help). This table is the single source of truth for
# the provider flags -- ``add_provider_flags`` (below) defines the
# argparse flags from it and ``cli._provider_configs_from_args``
# resolves provider_configs from it, so adding a provider is a
# one-row edit here. No api-key rows on purpose: CLI flags leak
# credentials through shell history and process listings -- use the
# env-var path (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY)
# instead.
PROVIDER_FLAGS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "ollama_base_url", "--ollama-base-url", "ollama", "base_url",
        "Ollama base URL. Overrides OLLAMA_BASE_URL for this invocation; the provider "
        "also reads OLLAMA_BASE_URL from the environment if this "
        "flag is unset. Default: http://localhost:11434.",
    ),
    (
        "anthropic_base_url", "--anthropic-base-url", "anthropic",
        "base_url",
        "Anthropic API base URL. Overrides ANTHROPIC_BASE_URL for this invocation; the "
        "provider also reads ANTHROPIC_BASE_URL from the environment "
        "if this flag is unset. Default: https://api.anthropic.com.",
    ),
    (
        "openai_base_url", "--openai-base-url", "openai", "base_url",
        "OpenAI API base URL. Overrides OPENAI_BASE_URL for this invocation; the provider "
        "also reads OPENAI_BASE_URL from the environment if this "
        "flag is unset. Default: https://api.openai.com.",
    ),
    (
        "openai_organization", "--openai-organization", "openai",
        "organization",
        "OpenAI organization ID. Sets the OpenAI-Organization "
        "request header. No env-var equivalent.",
    ),
    (
        "gemini_base_url", "--gemini-base-url", "gemini", "base_url",
        "Gemini API base URL. Overrides GEMINI_BASE_URL for this invocation; the provider "
        "also reads GEMINI_BASE_URL from the environment if this "
        "flag is unset. Default: "
        "https://generativelanguage.googleapis.com.",
    ),
    (
        "vllm_base_url", "--vllm-base-url", "vllm", "base_url",
        "vLLM server base URL (OpenAI-compatible wire, spec 112). "
        "Overrides VLLM_BASE_URL for this invocation; the provider also reads VLLM_BASE_URL "
        "from the environment if this flag is unset. NO default: "
        "vLLM has no canonical endpoint (e.g. http://host:8001).",
    ),
)


def add_provider_flags(
    parser: argparse.ArgumentParser,
    *,
    model_dest: str = "model",
    model_env: str = LLMKIT_MODEL,
    include_model: bool = True,
) -> None:
    """Add the per-subcommand provider/model flags.

    These are shared across the client-building subcommands
    (chat, complete, embed, embed-images, models, estimate, bench),
    so the parser tree defines them once. Each provider gets a small set of
    overrides that take precedence over the matching env var; the
    flag names mirror the env-var names.

    The ``--model`` flag maps to a parser attribute (default
    ``"model"``). The ``embed`` subcommand passes
    ``model_dest="embed_model"`` so its model flag doesn't
    collide with chat/complete/models' ``--model`` dest, even
    though the flag name is the same on the CLI surface.

    ``include_model=False`` adds ONLY the env-var-backed provider
    config (base URLs etc.) -- for subcommands that build a client
    but take no model: ``models`` (discovering model ids; a
    provider/model string is meaningless there). Shared flags
    belong on a subcommand exactly when it can use them; env-var
    config is never removed, only semantically meaningless flags.
    """
    if include_model:
        parser.add_argument(
            "--model", dest=model_dest, default=None,
            help="provider/model string. Overrides %(env)s for this invocation; also reads "
                 "%(env)s from the environment if this flag is unset. "
                 "Examples: ollama/llava, anthropic/claude-sonnet-4-20250514, "
                 "openai/gpt-4o." % {"env": model_env},
        )
    # The provider-override flags come from the PROVIDER_FLAGS table:
    # one row per flag, defined once, shared with the config
    # resolution in cli.py (the table is the source of truth --
    # adding a provider is a one-row edit there).
    for _dest, _flag, _prov, _key, _help in PROVIDER_FLAGS:
        parser.add_argument(_flag, dest=_dest, default=None, help=_help)
    parser.add_argument(
        "--stream-timeout", type=float, default=None,
        help="Per-event stream read timeout in seconds: the "
             "maximum gap between two consecutive stream events before "
             "the stream is declared stalled (LLMKitStreamTimeoutError). "
             "Default: 900 (a safety net sized above legitimate "
             "tool-use pauses); applies to --stream mode only.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for the llmkit CLI."""
    parser = argparse.ArgumentParser(
        prog="llmkit",
        description="Thin, provider-agnostic CLI over the llmkit library.",
    )
    parser.add_argument(
        "--log-level", default="error",
        choices=["debug", "info", "warning", "error"],
        help="Log level for llmkit's internal logging. Default: error. "
        "Must precede the subcommand (top-level flag: "
        "llmkit --log-level info complete ...).",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print full Python tracebacks on error. Default: off. "
        "Must precede the subcommand (top-level flag: "
        "llmkit --debug complete ...).",
    )
    parser.add_argument(
        "-V", "--version", action="store_true",
        help="Print llmkit version and exit.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # version
    sub.add_parser(
        "version", help="Print llmkit version and exit.",
    )

    # providers
    sub.add_parser(
        "providers", help="List registered providers (impl + stubs).",
    )

    # models
    p_models = sub.add_parser(
        "models", help="List models available on a provider.",
    )
    p_models.add_argument(
        "provider", nargs="?", default=None,
        help="Provider to list from. Default: $LLMKIT_PROVIDER or 'mock'.",
    )
    # No --model: this command DISCOVERS model ids; a provider/model
    # string is meaningless here. The env-var-backed provider config
    # (base URLs) stays: the provider may be configured via env vars
    # and the flags are explicit overrides.
    add_provider_flags(p_models, include_model=False)

    # complete
    p_complete = sub.add_parser(
        "complete", help="Run a single completion and print the result.",
    )
    p_complete.add_argument(
        "prompt", help="The user message. Required.",
    )
    p_complete.add_argument(
        "images", nargs="*",
        help="Optional image paths (max 4).",
    )
    p_complete.add_argument("--system", default=None, help="System message text.")
    p_complete.add_argument(
        "--system-file", default=None,
        help="Read system message from a file.",
    )
    p_complete.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature. Default: not sent (the model picks its own "
             "default; required for Ollama 0.x reproducibility, deprecated on "
             "Anthropic 4.7+/5.x -- the CLI will refuse to send it on those models).",
    )
    p_complete.add_argument(
        "--max-tokens", type=int, default=None,
        help="Max output tokens. Default: provider default (1024 for Anthropic).",
    )
    p_complete.add_argument(
        "--format-schema", default=None,
        help="Path to a JSON Schema. Passed as format_schema. "
             "Ollama honors it; Anthropic folds it into the system "
             "prompt (non-strict) or raises (strict).",
    )
    p_complete.add_argument(
        "--seed", type=int, default=None,
        help="Sampling seed for reproducibility (provider support varies; "
             "Ollama honors it, OpenAI best-effort). Default: not sent.",
    )
    p_complete.add_argument(
        "--retries", type=int, default=None,
        help="Retry count for this call (overrides the client default of 3). "
             "Trans/transient failures (5xx, rate limits) are retried with "
             "exponential backoff; auth/config errors are not.",
    )
    p_complete.add_argument("--show-usage", action="store_true",
                            help="Print input/output token counts after the response.")
    p_complete.add_argument("--show-timing", action="store_true",
                            help="Print wall-clock seconds for the response.")
    p_complete.add_argument("--json", action="store_true",
                            help="Print the full ChatResponse as JSON.")
    p_complete.add_argument(
        "--stream", action="store_true",
        help="Stream the response to stdout as it arrives. Each chunk is "
             "printed without a trailing newline; the final chunk is "
             "followed by a newline. Use --show-usage/--show-timing to "
             "see post-call metadata (these are emitted to stderr).",
    )
    add_provider_flags(p_complete)

    # embed
    p_embed = sub.add_parser(
        "embed", help="Embed one or more texts and print vectors.",
    )
    p_embed.add_argument(
        "texts", nargs="+",
        help="One or more text strings. At least one required.",
    )
    add_provider_flags(p_embed, model_dest="embed_model", model_env=LLMKIT_EMBED_MODEL)
    p_embed.add_argument(
        "--text", action="store_true",
        help="Print as a compact human-readable table (default: JSON).",
    )
    p_embed.add_argument(
        "--json", action="store_true",
        help="Explicit synonym for the default JSON output. "
             "Listed for clarity; not required.",
    )

    # embed-images: local ONNX image embeddings.
    p_embed_images = sub.add_parser(
        "embed-images",
        help="Embed one or more image files via the local onnx "
             "provider and print unit-normalized vectors.",
    )
    p_embed_images.add_argument(
        "images", nargs="+",
        help="One or more image file paths (PNG/JPEG/...). "
             "At least one required.",
    )
    add_provider_flags(p_embed_images, model_dest="embed_model", model_env=LLMKIT_EMBED_MODEL)
    p_embed_images.add_argument(
        "--text", action="store_true",
        help="Print as a compact human-readable table (default: JSON).",
    )
    p_embed_images.add_argument(
        "--json", action="store_true",
        help="Explicit synonym for the default JSON output.",
    )

    # chat
    p_chat = sub.add_parser(
        "chat", help="Start an interactive multi-turn REPL.",
    )
    p_chat.add_argument("--system", default=None, help="System message text.")
    p_chat.add_argument(
        "--system-file", default=None,
        help="Read system message from a file.",
    )
    p_chat.add_argument(
        "--image", action="append", default=[],
        help="Queue an image for the first user turn. Repeatable.",
    )
    p_chat.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature. Default: not sent. Anthropic 4.7+/5.x "
             "models reject this parameter; the CLI pre-flight will refuse "
             "to send it on those models.",
    )
    p_chat.add_argument(
        "--max-tokens", type=int, default=None,
        help="Max output tokens. Default: provider default.",
    )
    p_chat.add_argument(
        "--format-schema", default=None,
        help="Path to a JSON Schema applied to every model reply. "
             "Ollama honors it; Anthropic folds it into the system "
             "prompt (non-strict) or raises (strict).",
    )
    p_chat.add_argument(
        "--retries", type=int, default=None,
        help="Retry count for each REPL turn (overrides the client "
             "default of 3). Same semantics as complete --retries.",
    )
    p_chat.add_argument("--show-usage", action="store_true",
                       help="Print token counts after each response.")
    p_chat.add_argument("--show-timing", action="store_true",
                       help="Print wall-clock after each response.")
    p_chat.add_argument(
        "--stream", action="store_true",
        help="Start the REPL with streaming on. The /stream on|off slash "
             "command toggles for the next call.",
    )
    add_provider_flags(p_chat)

    # estimate
    p_est = sub.add_parser(
        "estimate",
        help="Estimate token count for a prompt (any model, offline).",
    )
    p_est.add_argument(
        "prompt", nargs="?", default=None,
        help="Prompt text to estimate. Default: read stdin.",
    )
    p_est.add_argument(
        "--file", default=None,
        help="Read the text from a file instead of the argument.",
    )
    # --model with ESTIMATE-context help: it names the estimation
    # TARGET (bare id or provider/model), not a client default.
    p_est.add_argument(
        "--model", dest="model", default=None,
        help="Model to estimate for: 'provider/model' or a bare model "
             "id (e.g. claude-opus-5). Known models get a calibrated "
             "row and tight bounds; unknown models are estimated and "
             "flagged 'universal'. With --exact, this also names the "
             "model passed to the provider's counting mechanism.",
    )
    p_est.add_argument(
        "--provider", default=None,
        help="Provider whose counting mechanism --exact uses "
             "(default: LLMKIT_PROVIDER).",
    )
    p_est.add_argument(
        "--exact", action="store_true",
        help="Opt-in exact tier: call the provider's real counting "
        "mechanism (local tiktoken for OpenAI; an API round-trip for "
        "Anthropic; a loaded model for Ollama). LLMKitNotSupportedError "
        "where no mechanism exists.",
    )
    p_est.add_argument(
        "--json", action="store_true",
        help="Print the full TokenEstimate (tokens, low, high, "
        "confidence) as JSON.",
    )
    # Provider config (base URLs etc.) for the --exact tier only;
    # the default estimate path is fully offline. Env vars honored.
    add_provider_flags(p_est, include_model=False)

    # transcribe
    p_tr = sub.add_parser(
        "transcribe",
        help="Transcribe audio files to text (local ONNX whisper).",
    )
    p_tr.add_argument(
        "audio", nargs="+",
        help="Audio file path(s) to transcribe. Repeatable for batches.",
    )
    p_tr.add_argument(
        "--transcribe-model", dest="transcribe_model", default=None,
        help="onnx/<model-id> with a transcription entry in "
        "onnx_models.json (e.g. onnx/whisper-tiny). Sets "
        "LLMKIT_TRANSCRIBE_MODEL; also read from the env if unset.",
    )
    p_tr.add_argument(
        "--language", default=None,
        help="Force the transcription language (ISO code, e.g. 'en'); "
        "default: auto-detect.",
    )
    p_tr.add_argument(
        "--json", action="store_true",
        help="Print {file, text, language, duration} JSON per file.",
    )
    # No shared provider flags: transcription is a LOCAL ONNX route --
    # no chat client, no provider, no env config to override.
    # (--model/base-URL flags here were pure noise.)

    # speak: the audio-out mirror of transcribe (the TEXT argument is
    # the text; a rendered voice note is a deliberate act, never an
    # accidental pipe). Same local-only face: no provider flags.
    p_sp = sub.add_parser(
        "speak",
        help="Synthesize speech to an audio file (local ONNX).",
    )
    p_sp.add_argument("text", help="Text to speak.")
    p_sp.add_argument(
        "--tts-model", dest="speak_model", default=None,
        help="onnx/<model-id> with a synthesis entry in "
        "onnx_models.json (e.g. onnx/ryan). Sets "
        "LLMKIT_SPEAK_MODEL; also read from the env if unset.",
    )
    p_sp.add_argument(
        "--speed", type=float, default=None,
        help="Pace multiplier (1.0 = native pace; < 1.0 faster, "
        "> 1.0 slower).",
    )
    p_sp.add_argument(
        "--volume", type=float, default=None,
        help="Loudness multiplier (1.0 = native).",
    )
    p_sp.add_argument(
        "--voice", default=None,
        help="Voice name for providers with a selectable voice face "
        "(e.g. Kore on the gemini TTS models); the local onnx "
        "engine reads the voice from the model id and refuses "
        "a --voice value typed.",
    )
    p_sp.add_argument(
        "--sentence-pause", dest="sentence_pause_s", type=float,
        default=None,
        help="Silence in seconds inserted between sentences.",
    )
    p_sp.add_argument(
        "--comma-pause", dest="comma_pause_s", type=float,
        default=None,
        help="Silence in seconds inserted at clause boundaries "
             "(comma, semicolon, colon).",
    )
    p_sp.add_argument(
        "--out", default=None,
        help="Output path for the WAV file (default: speak-<stem>.wav).",
    )
    p_sp.add_argument(
        "--json", action="store_true",
        help="Print {out, duration, sample_rate} JSON.",
    )

    # bench: the multi-model performance harness.
    from llmkit.cli_bench import add_bench_parser
    add_bench_parser(sub, add_provider_flags)

    return parser