"""``python -m llmkit`` entry point.

Lets the CLI run from any interpreter without an installed
console script: ``python -m llmkit <command>``. The tests spawn
the CLI this way, so a source checkout runs the
full CLI suite with no pip-install step.
"""

import sys

from llmkit.cli import main

if __name__ == "__main__":
    sys.exit(main())