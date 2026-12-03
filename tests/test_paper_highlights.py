"""scripts/paper_highlights.py: the highlights of the manuscript (paper/sections/highlights.tex) follow the rules of
Elsevier (three to five items, at most 85 characters each, spaces included, as plain text), their numbers come from
paper/generated/numbers.tex, and the plain text for the submission system (paper/generated/highlights.txt) is up to date.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("paper_highlights", ROOT / "scripts" / "paper_highlights.py")
hl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hl)


def test_the_highlights_of_the_manuscript_follow_the_rules_of_elsevier():
    items = hl.items()
    assert hl.problems(items) == []
    assert 3 <= len(items) <= 5 and all(len(item) <= 85 for item in items)


def test_the_plain_text_for_the_submission_system_is_up_to_date():
    assert hl.OUT.read_text(encoding="utf-8") == hl.render(hl.items())


def test_numbers_come_from_their_keys_and_latex_becomes_plain_text():
    values = {"a": "73", "b": "80"}
    assert hl.plain(r"within~target on \res{a}--\res{b}\% of  instances", values) == "within target on 73–80% of instances"
    with pytest.raises(KeyError, match="c"):
        hl.plain(r"\res{c} instances", values)
    with pytest.raises(ValueError, match="LaTeX"):
        hl.plain(r"\emph{x}", values)


def test_the_items_are_read_between_the_environment_markers_without_comments(tmp_path):
    src = tmp_path / "h.tex"
    src.write_text("% a comment with \\item in it\n\\begin{highlights}\n\\item One \\res{a}\\% % trailing note\n"
                   "\\item Two\n\n\\item Three\n\\end{highlights}\n", encoding="utf-8")
    assert hl.items(src, {"a": "5"}) == ["One 5%", "Two", "Three"]


def test_too_few_items_and_long_items_are_reported():
    assert hl.problems(["a", "b"]) == ["2 items: Elsevier asks for three to five"]
    long = "x" * 86
    assert hl.problems(["a", "b", long]) == [f"item 3 has 86 characters (at most 85): {long}"]
