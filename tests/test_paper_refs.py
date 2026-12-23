"""The manuscript bibliography (scripts/paper_refs.py): every cited key comes from the verified bibliographies of the
literature reviews, and the committed paper/refs.bib is what the citations give (golden rule 2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("paper_refs", ROOT / "scripts" / "paper_refs.py")
refs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refs)


def test_the_cited_keys_are_found_in_a_verified_bibliography_and_copied_unchanged_but_for_format():
    entries = refs.verified_entries()
    text = refs.build()
    for key in refs.cited_keys([ROOT / "paper" / "main.tex", *sorted((ROOT / "paper" / "sections").glob("*.tex"))]):
        assert key in entries and f"{{{key}," in text
    assert "&amp;" not in text and "month" not in text


def test_the_committed_bibliography_is_what_the_citations_give():
    assert (ROOT / "paper" / "refs.bib").read_text(encoding="utf-8") == refs.build(), "rerun scripts/paper_refs.py"


def test_cite_commands_with_options_and_comments_are_read(tmp_path):
    section = tmp_path / "x.tex"
    section.write_text("see \\cite{a2001,b2002} and \\citep[p.~3]{c2003} % \\cite{commented2004}\n", encoding="utf-8")
    assert refs.cited_keys([section]) == ["a2001", "b2002", "c2003"]


def test_a_citation_outside_the_verified_bibliographies_stops_the_script(monkeypatch):
    monkeypatch.setattr(refs, "cited_keys", lambda paths: ["nosuchkey2099"])
    with pytest.raises(SystemExit, match="nosuchkey2099"):
        refs.build()


def test_titles_keep_acronyms_and_proper_nouns_under_the_sentence_case_of_the_style():
    # the style lowers every title to sentence case: acronyms, CamelCase names and proper nouns need braces
    entry = ("@article{x, title={A computational comparison: SOCP vs. cutting planes in PySCIPOpt for Sparse Markowitz "
             "portfolios with QUBO-QAOA and Cardinality-Constrained Mean-Variance models, part I}, year={2009} }")
    out = refs.normalise(entry)
    for kept in ("{SOCP}", "{PySCIPOpt}", "{Markowitz}", "{QUBO}-{QAOA}", "part {I}"):
        assert kept in out, kept
    for lowered in ("Sparse", "Cardinality-Constrained", "Mean-Variance"):
        assert lowered in out and "{" + lowered not in out, lowered
    assert "title={A computational" in out and "{A}" not in out  # the article "A" is left to the style


def test_braced_parts_of_a_title_are_not_wrapped_twice():
    entry = "@article{x, title={{TTT} plots: a {Perl} program}, year={2006} }"
    assert refs.normalise(entry) == entry


def test_html_italics_of_crossref_titles_become_latex():
    entry = ("@article{x, title={Optimal Versus Naive Diversification: How Inefficient is the 1/\n"
             "                    <i>N</i>\n                  Portfolio Strategy?}, year={2009} }")
    out = refs.normalise(entry)
    assert "<i>" not in out and "How Inefficient is the 1/{$N$} Portfolio Strategy?" in out


def test_no_acronym_in_a_title_of_the_built_bibliography_is_left_to_the_case_change_of_the_style():
    import re
    for title in re.findall(r"\btitle=\{((?:[^{}]|\{[^{}]*\})*)\}", refs.build()):
        top = re.sub(r"\{[^{}]*\}", " ", title)  # what the style can still change
        assert not re.findall(r"[^\W\d_]*[A-Z][^\W\d_]*[A-Z][^\W\d_]*", top), title
        assert "<i>" not in title, title


def test_arxiv_preprints_are_marked_as_preprints_as_the_journal_asks():
    # Elsevier: a preprint reference names the server or says "preprint" and gives the preprint DOI
    entry = ("@misc{x, doi = {10.48550/ARXIV.2007.03488}, url = {https://arxiv.org/abs/2007.03488}, "
             "title = {Benchmarking in Optimization}, publisher = {arXiv}, year = {2020} }")
    out = refs.normalise(entry)
    assert "howpublished = {arXiv preprint arXiv:2007.03488}" in out
    assert "doi = {10.48550/ARXIV.2007.03488}" in out


def test_journal_articles_are_not_marked_as_preprints():
    entry = "@article{x, title={Optimal enough?}, DOI={10.1007/s10732-010-9138-y}, journal={J}, year={2011} }"
    assert refs.normalise(entry) == entry


def test_every_arxiv_entry_of_the_built_bibliography_says_it_is_a_preprint():
    import re
    for entry in re.split(r"\n(?=@)", refs.build()):
        if re.search(r"doi\s*=\s*\{10\.48550/arxiv\.", entry, flags=re.I):
            assert "howpublished = {arXiv preprint arXiv:" in entry, entry[:80]


def test_the_manuscript_uses_the_author_year_style_of_the_journal():
    # Journal of Heuristics: name and year in parentheses, "(Thompson 1990)", the list in alphabetical order; Springer's
    # class svjour3; every citation says which form it takes: \citep or \citet (the authors are part of the sentence)
    import re
    main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    assert "\\documentclass[smallextended]{svjour3}" in main
    assert "\\journalname{Journal of Heuristics}" in main
    assert re.search(r"\\usepackage(?:\[sort\])?\{natbib\}", main)
    assert "\\bibpunct{(}{)}{;}{a}{}{,}" in main  # no comma between the name and the year
    assert "\\bibliographystyle{spbasic}" in main
    for path in [ROOT / "paper" / "main.tex", *sorted((ROOT / "paper" / "sections").glob("*.tex"))]:
        text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.findall(r"\\cite\*?(?:\[[^\]]*\])*\{", text), path.name


def test_the_statements_and_declarations_come_before_the_references():
    # Journal of Heuristics: "in a 'Declarations' section before the reference list"
    main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    before = main[:main.index("\\bibliographystyle{")]
    statements = before[before.index("\\section*{Statements and Declarations}"):]
    for statement in ("Funding", "Competing interests", "Author contributions", "Data and code availability"):
        assert f"\\paragraph{{{statement}}}" in statements, statement


def test_no_caption_ends_with_punctuation():
    # Journal of Heuristics: no punctuation "at the end of the caption" (stated for figures, kept the same for tables)
    import re
    for path in sorted((ROOT / "paper" / "sections").glob("*.tex")):
        text = re.sub(r"(?<!\\)%[^\n]*\n\s*", " ", path.read_text(encoding="utf-8"))
        assert not re.findall(r"[^\n]{0,60}\.\}\s*\\label\{(?:fig|tab):[^}]*\}", text), path.name


def test_a_footnote_never_holds_a_citation():
    # Journal of Heuristics: footnotes "should not consist solely of a reference citation" and never give bibliographic details
    import re
    for path in [ROOT / "paper" / "main.tex", *sorted((ROOT / "paper" / "sections").glob("*.tex"))]:
        text = path.read_text(encoding="utf-8")
        assert not re.findall(r"\\footnote\{[^}]*\\cite", text), path.name


def test_a_url_that_repeats_the_doi_is_dropped_and_another_one_is_kept():
    doi = "@article{x, title={Name}, url={http://dx.doi.org/10.1000/1}, DOI={10.1000/1}, year={2020} }"
    assert refs.normalise(doi) == "@article{x, title={Name}, DOI={10.1000/1}, year={2020} }"
    arxiv = "@article{x, title={T}, journal={J}, url={https://arxiv.org/abs/2601.1}, DOI={10.48550/ARXIV.2601.1}, year={2026} }"
    assert "url" not in refs.normalise(arxiv)
    page = "@article{x, title={T}, url={https://ispranproceedings.elpub.ru/1}, DOI={10.15514/1}, year={2026} }"
    assert "url={https://ispranproceedings.elpub.ru/1}" in refs.normalise(page)
    assert "url" in refs.normalise("@misc{x, title={T}, url={https://arxiv.org/abs/2601.1}, year={2026} }")  # no DOI
