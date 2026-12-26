"""Shared constants for the llmkit package.

This module holds only what the LIBRARY consumes: the capability
vocabulary and the env-var names. (CLI exit codes are CLI policy,
not library surface.)

This module has no dependencies on any other llmkit module --
it is pure constants. Safe to import from anywhere without
creating circular dependencies.
"""

# Capability vocabulary map (the module is import-safe anywhere --
# zero llmkit imports):
#   1. The caps-dict keys ride model_info_parse.CAPABILITY_FIELDS
#      (the declared canonical home; this module's values shadow
#      four of its rows by design).
#   2. COMPLETE/EMBED/TRANSCRIBE_CAPABILITY are the CLI task-door
#      strings (the CLI's per-subcommand validation); their values
#      equal those three caps rows byte-for-byte.
#   3. SPEAK_CAPABILITY ("synthesis") is the speak task's own
#      vocabulary -- CAPABILITY_FIELDS carries "audio_speak" (the
#      speak door's caps row).
#   4. EMBED_IMAGES_CAPABILITY names the embed_images caps row for
#      the provider-ABC error faces.
#   5. resolve_model's model-axis strings ("transcribe"/"speak") are
#      resolve_model's own documented caller-side tokens -- CLI-layer
#      vocabulary, never library constants.
#   6. IMAGE_GENERATION_CAPABILITY names the image_output caps row for
#      the generate_image engine gate and the provider-ABC error faces.
#   7. IMAGE_EDIT_CAPABILITY names the image_edit caps row: the
#      generate_image edit face's gate. A row may carry image_output
#      without image_edit -- reference-image-constrained generation
#      is a separate provider capability from text-only generation.
#   8. AUDIO_GENERATION_CAPABILITY names the audio_output caps row:
#      the generate_audio gate. Voice synthesis stays the synthesis
#      row and the speak task -- distinct tasks, distinct rows.
COMPLETE_CAPABILITY = "completion"
EMBED_CAPABILITY = "embedding"
TRANSCRIBE_CAPABILITY = "transcription"
SPEAK_CAPABILITY = "synthesis"
EMBED_IMAGES_CAPABILITY = "embed_images"
IMAGE_GENERATION_CAPABILITY = "image_output"
IMAGE_EDIT_CAPABILITY = "image_edit"
AUDIO_GENERATION_CAPABILITY = "audio_output"

# Size-cap derivations shared by client_config.py and client_engine.py:
# audio transcribe items are capped at 50 MB by default, and the
# per-message byte cap derives from the model context window using
# 4 bytes per token.
DEFAULT_MAX_AUDIO_BYTES = 50 * 1024 * 1024

# Per-call aggregate streamed-text cap (chars); None = unbounded.
DEFAULT_MAX_STREAM_TEXT = 2_000_000
BYTES_PER_TOKEN = 4

# Env-var names. The names live here as constants instead of inline
# ``os.getenv("...")`` string literals -- a rename requires a
# grep-and-replace across many files. Single source of truth here
# so a future rename is one edit, plus the existing call sites.
LLMKIT_PROVIDER = "LLMKIT_PROVIDER"
LLMKIT_MODEL = "LLMKIT_MODEL"
LLMKIT_EMBED_MODEL = "LLMKIT_EMBED_MODEL"
LLMKIT_TRANSCRIBE_MODEL = "LLMKIT_TRANSCRIBE_MODEL"
LLMKIT_SPEAK_MODEL = "LLMKIT_SPEAK_MODEL"
ANTHROPIC_API_KEY = "ANTHROPIC_API_KEY"
OPENAI_API_KEY = "OPENAI_API_KEY"
GEMINI_API_KEY = "GEMINI_API_KEY"
VLLM_API_KEY = "VLLM_API_KEY"
VLLM_BASE_URL = "VLLM_BASE_URL"
ANTHROPIC_BASE_URL = "ANTHROPIC_BASE_URL"
OPENAI_BASE_URL = "OPENAI_BASE_URL"
# The provider-specific API-key and base-URL names live here -- in
# the shared constants module, not in each provider -- so each
# spelling has one home (a per-provider split would fork the
# rename surface): the providers read them at construction
# (``os.getenv(OPENAI_API_KEY)`` and friends), and cli_parser's
# help text names them. The LLMKIT_* re-exports in __init__.py
# stay (public API; the CLI imports them).