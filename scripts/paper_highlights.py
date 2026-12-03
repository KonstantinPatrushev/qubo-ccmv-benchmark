"""The highlights of the manuscript as plain text for the submission system.

Reads ``paper/sections/highlights.tex`` (the ``highlights`` environment of elsarticle), resolves every ``\\res{key}``
from ``paper/generated/numbers.tex``, turns the remaining LaTeX into plain text and checks the rules of Elsevier:
three to five items, at most 85 characters each, spaces included. Writes ``paper/generated/highlights.txt``, one item
per line; the Word file that the submission system asks for is made from it at the submission stage.

    python scripts/paper_highlights.py            # write paper/generated/highlights.txt
    python scripts/paper_highlights.py --check    # exit 1 if the file is stale or a rule is broken
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper" / "sections" / "highlights.tex"
NUMBERS = ROOT / "paper" / "generated" / "numbers.tex"
OUT = ROOT / "paper" / "generated" / "highlights.txt"
MAX_CHARS = 85
MIN_ITEMS, MAX_ITEMS = 3, 5

_KEY = re.compile(r"\\csname res@(.+?)\\endcsname\{(.*)\}\s*$")
_RES = re.compile(r"\\res\{([^}]*)\}")
_COMMENT = re.compile(r"(?<!\\)%.*$")


def numbers(path: Path = NUMBERS) -> dict[str, str]:
    """The value of every result key defined in ``numbers.tex``."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _KEY.search(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def plain(tex: str, values: dict[str, str]) -> str:
    """One item as plain text: result keys resolved, dashes, percent signs and ties of LaTeX converted."""

    def res(m: re.Match) -> str:
        key = m.group(1)
        if key not in values:
            raise KeyError(f"undefined result key {key!r}")
        return values[key]

    s = _RES.sub(res, tex)
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("\\%", "%").replace("\\&", "&").replace("~", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if any(c in s for c in "\\{}$"):
        raise ValueError(f"LaTeX left in a highlight: {s!r}")
    return s


def items(source: Path = SOURCE, values: dict[str, str] | None = None) -> list[str]:
    """The items of the ``highlights`` environment, as plain text."""
    values = numbers() if values is None else values
    text = "\n".join(_COMMENT.sub("", line) for line in source.read_text(encoding="utf-8").splitlines())
    body = text.split("\\begin{highlights}", 1)[1].split("\\end{highlights}", 1)[0]
    return [plain(part, values) for part in body.split("\\item")[1:]]


def problems(found: list[str]) -> list[str]:
    """Every rule of Elsevier that the items break."""
    out = []
    if not MIN_ITEMS <= len(found) <= MAX_ITEMS:
        out.append(f"{len(found)} items: Elsevier asks for three to five")
    out += [f"item {i} has {len(s)} characters (at most {MAX_CHARS}): {s}"
            for i, s in enumerate(found, 1) if len(s) > MAX_CHARS]
    return out


def render(found: list[str]) -> str:
    return "".join(f"{s}\n" for s in found)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="only check: exit 1 if the file is stale or a rule is broken")
    args = p.parse_args(argv)
    found = items()
    bad = problems(found)
    for line in bad:
        print(f"ERROR: {line}", file=sys.stderr)
    text = render(found)
    if args.check:
        stale = not OUT.exists() or OUT.read_text(encoding="utf-8") != text
        if stale:
            print(f"ERROR: {OUT.relative_to(ROOT)} is stale: run scripts/paper_highlights.py", file=sys.stderr)
        return 1 if bad or stale else 0
    if bad:
        return 1
    OUT.write_text(text, encoding="utf-8")
    for i, s in enumerate(found, 1):
        print(f"{i}. ({len(s)}) {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
