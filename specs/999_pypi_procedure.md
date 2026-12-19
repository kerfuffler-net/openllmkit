# 999 — openllmkit publication deltas

llmkit (distribution `openllmkit`) inherits the workspace publication
procedure (pre-tag gates, the one-tag law, the public voice,
build-from-tag, the two GO gates, the mirror band, failure doctrine,
roles). This spec carries only what differs here.

## The two names (llmkit law)

- The DISTRIBUTION (PyPI project, `pip install` name, wheel filename,
  METADATA `Name:`): `openllmkit`. Permanent.
- The IMPORT face (the source package, every import site, the console
  script): `llmkit`. Permanent.
- The split is architecture (the scikit-learn pattern:
  `pip install scikit-learn`, `import sklearn`), not a transition
  state. Only `llmkit.__init__._resolve_version` may know both
  (distribution-name metadata first, legacy `llmkit` metadata second,
  the pyproject fallback last).

## Project deltas ride the shared law

- Version cut: pyproject `[project]` version (single-sourced); the
  spec-drift suite is the guard.
- Wheel content: the shared law applies as written (package +
  dist-info only); this project adds no extra faces.
- METADATA battery rows: Name, Version, Development Status
  classifier, License-Expression, README body presence.
- Credentials: `PYPI_API_KEY` from the environment (never argv).
- The GitHub mirror carries the manifest below; everything not
  listed stays workspace-local.

## What the GitHub mirror carries (the manifest)

The mirror exports exactly the tagged revision's manifest faces —
the verified tag is the source, never a working copy:

- `src/` — the code (the wheel's only content).
- `tests/` — the suite and its spec-drift pins.
- `docs/` — the four published pages.
- `specs/` — included by ruling; specs/ is the one mirrored face
  carrying internal-process text, so the cleanup pass scrubs it (round
  histories, review conventions, house-arc notes) BEFORE the tag cut:
  the scrubbed faces land and commit with the release group, and the
  tagged revision already carries them. A spec face that cannot be
  cleaned stays local.
- README.md, LICENSE, NOTICE, CHANGELOG.md.
- pyproject.toml, mypy.ini.
- environment.md — the env-var reference (the five
  `LLMKIT_*` model vars, the ONNX weights-dir var, the
  eager-registry knob, and the provider-native vars, no
  credentials).

Workspace-local, never mirrored: research/ (fetch receipts), plans/
(internal pointers; consumed execution records ride svn history),
code-reviews/ (run artifacts + banked decisions), current_state.md
(the internal state doc), tools/ (the internal maintenance scripts +
calibration data), assets/ (the onnx face), .gate_runner.json (the
internal gate declaration), .code-review.json, .svnignore. Generated
caches (`.mypy_cache`, `__pycache__`) never ride anything.

The manifest ruling is a CONTENT ruling; the mirror push is still the
second irreversible gate — an explicit separate approval.

Gate note: the full declared gate needs the workspace (the drift pins
and the review tooling are workspace-shaped); a mirror clone builds
and imports, but the whole battery runs at home.
