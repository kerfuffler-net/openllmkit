"""The bench planning stage.

Prompt-source precedence (inline > file > dir > the built-in
default) and the raw estimate bench records: the bundled scale,
never the learned one -- implied_density_scale is a calibration
measurement, and an estimate carrying the learner's scale would
chase itself toward 1.0.
"""

from __future__ import annotations

import os

from llmkit.cli_options import BenchOptions
from llmkit.density import TokenEstimate, bundled_scale, estimate_tokens, learned_scale
from llmkit.errors import LLMKitConfigurationError


# The built-in default prompt (no source flags): a plain
# mid-length task, comparable across models.
_DEFAULT_PROMPT = (
    "Explain, in a short paragraph, the tradeoffs between "
    "streaming and request-response APIs for consuming large "
    "language model output in a terminal application."
)


def _load_prompts(opts: BenchOptions) -> list[str]:
    """Resolve the prompt list per the source precedence.

    One source fires (prompt > prompt-file > prompt-dir, then the
    built-in default); a missing file or an empty directory raises
    a typed configuration error, which the bench entry point
    reports as a usage error (exit 2).
    """
    prompts: list[str] = []
    if opts.prompt is not None:
        prompts = [opts.prompt]
    elif opts.prompt_file is not None:
        path = os.path.expanduser(opts.prompt_file)
        if not os.path.isfile(path):
            raise LLMKitConfigurationError(f"prompt file not found: {path}")
        # An unreadable file is the caller filesystem,
        # not a crash -- typed config error (the bench entry maps
        # LLMKitError to the usage exit code).
        try:
            with open(path, encoding="utf-8") as f:
                prompts = [f.read()]
        except (OSError, UnicodeDecodeError) as e:
            raise LLMKitConfigurationError(
                f"prompt file cannot be read: {path} ({e})"
            ) from e
    elif opts.prompt_dir is not None:
        path = os.path.expanduser(opts.prompt_dir)
        if not os.path.isdir(path):
            raise LLMKitConfigurationError(f"prompt directory not found: {path}")
        names = sorted(
            n for n in os.listdir(path)
            if os.path.isfile(os.path.join(path, n))
            and n.lower().endswith((".txt", ".md"))
        )
        if not names:
            raise LLMKitConfigurationError(
                f"no .txt/.md prompt files in directory: {path}"
            )
        for name in names:
            # The same typed guard for a directory member.
            try:
                with open(os.path.join(path, name), encoding="utf-8") as f:
                    prompts.append(f.read())
            except (OSError, UnicodeDecodeError) as e:
                raise LLMKitConfigurationError(
                    f"prompt file cannot be read: {name} in {path} ({e})"
                ) from e
    else:
        prompts = [_DEFAULT_PROMPT]
    return prompts


def _raw_estimate(text: str, model: str) -> TokenEstimate:
    """The estimate bench records: the bundled row's scale, never the learned one.

    implied_density_scale is actual / estimate, a calibration measurement. If the estimate
    already carried the learner's scale (which the client feeds on every call), the
    measurement would chase itself toward 1.0.
    """
    if learned_scale(model) is None:
        return estimate_tokens(text, model=model)
    return estimate_tokens(text, model=model, density_scale=bundled_scale(model))
