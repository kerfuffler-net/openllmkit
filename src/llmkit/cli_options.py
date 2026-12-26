"""Typed per-command options for the llmkit CLI.

The parser layer's conversion home: ``options_for`` takes the
argparse Namespace ``cli.main`` produced and returns the typed
options object for that subcommand. Namespace never crosses this
boundary -- the handlers, helpers, and the client builder below
it take plain dataclasses, and the ``getattr(args, ..., None)``
fallbacks that hid missing config are gone: a dataclass field
either exists or the constructor refuses.

Why dataclasses and not the Namespace: a partial Namespace built
by hand (tests, embedders) silently AttributeError'd -- or
worse, a ``getattr`` fallback turned a missing flag into None
and hid the miss. A frozen dataclass makes the field set the
contract: constructing one without a field is a TypeError, and
reading one is typed.

``ProviderOptions`` carries every flag/env axis the client
builder resolves (the three model strings, the provider
override, the base-URL flags, ``--stream-timeout``); each
subcommand's options embed it as ``config``. Commands without
options (``version``, ``providers``) convert to ``None`` -- they
read nothing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Union


@dataclass(frozen=True)
class ProviderOptions:
    """The provider/model resolution axes + provider-override flags.

    Field names are the argparse dests (one per row in
    ``cli_parser.PROVIDER_FLAGS`` plus the model axes) so the
    conversion in ``options_for`` is a mechanical copy; the
    flag-or-env resolution lives in ``cli_client``.
    """

    model: str | None = None
    embed_model: str | None = None
    transcribe_model: str | None = None
    speak_model: str | None = None
    provider: str | None = None
    ollama_base_url: str | None = None
    anthropic_base_url: str | None = None
    openai_base_url: str | None = None
    openai_organization: str | None = None
    gemini_base_url: str | None = None
    vllm_base_url: str | None = None
    stream_timeout: float | None = None


@dataclass(frozen=True)
class CompleteOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    prompt: str = ""
    images: list[str] = field(default_factory=list)
    system: str | None = None
    system_file: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    format_schema: str | None = None
    seed: int | None = None
    retries: int | None = None
    stream: bool = False
    show_usage: bool = False
    show_timing: bool = False
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class ChatOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    system: str | None = None
    system_file: str | None = None
    image: list[str] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int | None = None
    format_schema: str | None = None
    retries: int | None = None
    stream: bool = False
    show_usage: bool = False
    show_timing: bool = False
    debug: bool = False


@dataclass(frozen=True)
class EmbedOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    texts: list[str] = field(default_factory=list)
    text: bool = False
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class EmbedImagesOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    images: list[str] = field(default_factory=list)
    text: bool = False
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class EstimateOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    prompt: str | None = None
    file: str | None = None
    exact: bool = False
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class TranscribeOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    audio: list[str] = field(default_factory=list)
    language: str | None = None
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class SpeakOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    text: str = ""
    speed: float | None = None
    volume: float | None = None
    sentence_pause_s: float | None = None
    comma_pause_s: float | None = None
    voice: str | None = None
    out: str | None = None
    json: bool = False
    debug: bool = False


@dataclass(frozen=True)
class ModelsOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    debug: bool = False


@dataclass(frozen=True)
class BenchOptions:
    config: ProviderOptions = field(default_factory=ProviderOptions)
    models: list[str] = field(default_factory=list)
    runs: int = 5
    stream: bool = False
    parallel: int = 1
    prompt: str | None = None
    prompt_file: str | None = None
    prompt_dir: str | None = None
    json: bool = False
    no_warmup: bool = False
    seed: int | None = None
    # The global --debug flag plumbs
    # into bench like every other subcommand (full tracebacks on
    # unexpected errors, per cli_handle_error_debug's policy); it was
    # previously dropped in options_for, so bench alone ignored it.
    debug: bool = False


# The typed options union: the command -> options row's return
# face. Adding a subcommand stays a one-shot registration (its
# parser row, its branch here, its cli.py handler row); the
# conversion entry point returns one of these rows, never
# ``object``.
CliOptions = Union[
    CompleteOptions,
    ChatOptions,
    EmbedOptions,
    EmbedImagesOptions,
    EstimateOptions,
    TranscribeOptions,
    SpeakOptions,
    ModelsOptions,
    BenchOptions,
]


def _config(args: argparse.Namespace) -> ProviderOptions:
    """The provider axes from the parsed namespace (the boundary read).

    ``getattr`` with a None default is legal HERE and only here:
    not every subparser carries every dest (``models`` and
    ``transcribe`` add no provider flags at all), and this module
    is where the Namespace arrives and dies.
    """
    return ProviderOptions(
        model=getattr(args, "model", None),
        embed_model=getattr(args, "embed_model", None),
        transcribe_model=getattr(args, "transcribe_model", None),
        speak_model=getattr(args, "speak_model", None),
        provider=getattr(args, "provider", None),
        ollama_base_url=getattr(args, "ollama_base_url", None),
        anthropic_base_url=getattr(args, "anthropic_base_url", None),
        openai_base_url=getattr(args, "openai_base_url", None),
        openai_organization=getattr(args, "openai_organization", None),
        gemini_base_url=getattr(args, "gemini_base_url", None),
        vllm_base_url=getattr(args, "vllm_base_url", None),
        stream_timeout=getattr(args, "stream_timeout", None),
    )


def options_for(args: argparse.Namespace) -> CliOptions | None:
    """The typed options object for the parsed subcommand.

    Returns ``None`` for the option-less commands (``version``,
    ``providers``) -- they read nothing. The per-command branches
    read their own dests directly: the subparser for that command
    defines them all.
    """
    command = getattr(args, "command", None)
    if command == "complete":
        return CompleteOptions(
            config=_config(args),
            prompt=args.prompt,
            images=args.images,
            system=args.system,
            system_file=args.system_file,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            format_schema=args.format_schema,
            seed=args.seed,
            retries=args.retries,
            show_usage=args.show_usage,
            show_timing=args.show_timing,
            json=args.json,
            stream=args.stream,
            debug=args.debug,
        )
    if command == "chat":
        return ChatOptions(
            config=_config(args),
            system=args.system,
            system_file=args.system_file,
            image=args.image,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            format_schema=args.format_schema,
            retries=args.retries,
            stream=args.stream,
            show_usage=args.show_usage,
            show_timing=args.show_timing,
            debug=args.debug,
        )
    if command == "embed":
        return EmbedOptions(
            config=_config(args),
            texts=args.texts,
            text=args.text,
            json=args.json,
            debug=args.debug,
        )
    if command == "embed-images":
        return EmbedImagesOptions(
            config=_config(args),
            images=args.images,
            text=args.text,
            json=args.json,
            debug=args.debug,
        )
    if command == "estimate":
        return EstimateOptions(
            config=_config(args),
            prompt=args.prompt,
            file=args.file,
            exact=args.exact,
            json=args.json,
            debug=args.debug,
        )
    if command == "transcribe":
        return TranscribeOptions(
            config=_config(args),
            audio=args.audio,
            language=args.language,
            json=args.json,
            debug=args.debug,
        )
    if command == "speak":
        return SpeakOptions(
            config=_config(args),
            text=args.text,
            speed=args.speed,
            volume=args.volume,
            sentence_pause_s=args.sentence_pause_s,
            comma_pause_s=args.comma_pause_s,
            voice=args.voice,
            out=args.out,
            json=args.json,
            debug=args.debug,
        )
    if command == "models":
        return ModelsOptions(config=_config(args), debug=args.debug)
    if command == "bench":
        return BenchOptions(
            config=_config(args),
            models=args.models,
            runs=args.runs,
            stream=args.stream,
            parallel=args.parallel,
            prompt=args.prompt,
            prompt_file=args.prompt_file,
            prompt_dir=args.prompt_dir,
            json=args.json,
            no_warmup=args.no_warmup,
            seed=args.seed,
            debug=args.debug,  # the global flag plumbs here too
        )
    return None


__all__ = [
    "ProviderOptions",
    "CompleteOptions",
    "ChatOptions",
    "EmbedOptions",
    "EmbedImagesOptions",
    "EstimateOptions",
    "TranscribeOptions",
    "SpeakOptions",
    "ModelsOptions",
    "BenchOptions",
    "options_for",
]