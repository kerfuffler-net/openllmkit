"""Release tripwire: shipped source, specs, docs and tools must not name other projects, people or
private hosts. Workspace paper (plans, code-reviews, research, current_state) stays internal and is
never exported, so it is not scanned. tools/calibration/corpus_v1/samples.json is a frozen text
corpus with calibrated ground truth and is excluded on purpose."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED = re.compile(
    "|".join([
        r"baby[_ -]?brutus", r"pinch", r"code[-_]review[-_]multi", r"\bcrm\b", r"kerfuffler",
        r"llm_diagram", r"web-research", r"jaxport", r"bruzos", r"meowcaller", r"\bdavid\b",
        r"brutus", r"\bbrett\b", r"brubot", r"\bthe kid\b", r"/home/",
    ]),
    re.IGNORECASE,
)
SCAN = [("src", ("*.py", "*.json")), ("specs", ("*.md",)), ("docs", ("*.md",)), ("tools", ("*.py", "*.md")),
        ("tests", ("*.py",))]
SKIP = {"samples.json", "test_no_internal_names.py"}
# the one intentional hit: the generic home-path leak detector in the corpus builder
ALLOWED = {("tools/calibration/corpus_builder.py", "/home/")}
# release_check.py is the tripwire's executable form: it must carry the ban
# list itself, and it must stay scanned so future leaks in it still fail loud.
ALLOWED |= {("tools/release_check.py", tok) for tok in (
    "baby[_ -]?brutus", "pinch", "code[-_]review[-_]multi", "kerfuffler",
    "llm_diagram", "jaxport", "bruzos", "meowcaller", "brubot",
    "david", "brutus", "/home/",
)}


def _hits():
    out = []
    for d, pats in SCAN:
        for pat in pats:
            for p in sorted((ROOT / d).rglob(pat)):
                if p.name in SKIP or "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(ROOT).as_posix()
                for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    for m in BANNED.finditer(line):
                        if (rel, m.group(0).lower()) not in ALLOWED:
                            out.append(f"{rel}:{n}: {m.group(0)}")
    return out


def test_no_internal_names_in_shipped_trees():
    hits = _hits()
    assert not hits, "internal names found:\n" + "\n".join(hits[:40])
