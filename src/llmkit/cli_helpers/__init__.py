"""CLI helpers package.

Each module owns one slice of CLI behavior. The CLI entry point
(``cli.py``), the slash-command handler (``cli_slash.py``), and the
tests import from the concrete modules directly:

- :mod:`audio` — bounded audio reading (transcribe)
- :mod:`capped_read` — bounded file reads (a file of unknown size is read head-first)
- :mod:`capability` — capability checks, capability printing
- :mod:`cli_call` — ``main()`` error handling, exit codes
- :mod:`complete` — complete-subcommand payload + stream runners
- :mod:`images` — image reading, media types, MAX_IMAGE_BYTES
- :mod:`model_parsing` — provider/model string splitting
- :mod:`output` — response rendering (returns strings; printing at the edge)
- :mod:`provider_listing` — provider catalogs and model listing helpers
- :mod:`repl` — chat-REPL turn helpers
- :mod:`stream` — shared stream consumer (``iter_stream``)
"""

from __future__ import annotations
