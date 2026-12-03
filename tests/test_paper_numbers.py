"""The result numbers of the manuscript (scripts/paper_numbers.py → paper/generated/numbers.tex; golden rule 1):
formats, the structure of the file (a source above every key, unique keys) and spot checks against the registered
analyses."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("paper_numbers", ROOT / "scripts" / "paper_numbers.py")
pn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pn)


def test_formats():
    assert pn.sig(0.164132) == "0.164" and pn.sig(2.621611) == "2.62" and pn.sig(12.2838) == "12.3"
    assert pn.sig(1.0) == "1.00" and pn.sig(0.0) == "0"
    assert pn.sig(-0.00364) == r"\ensuremath{-}0.00364"
    assert pn.sci(2.9491979909423982e-05) == r"\ensuremath{2.9\times10^{-5}}"
    assert pn.pval(0.0012) == "0.0012" and pn.pval(0.0002) == r"\ensuremath{2.0\times10^{-4}}"
    assert pn.pval(5.4e-20) == r"\ensuremath{5.4\times10^{-20}}"
    assert pn.pct(0.7323) == "73" and pn.pct(0.125, 1) == "12.5"
    assert pn.count(13356) == r"13\,356" and pn.count(636) == "636"
    assert pn.bp(0.0022858) == "22.9"
    assert pn.gap(1.1e-13) == "0" and pn.gap(-2e-12) == "0" and pn.gap(0.0972) == "0.097"


def test_rounding_keeps_the_significant_figures_and_rounds_halves_up():
    # review r2, minor 19: a value that rounds up across a power of ten keeps its significant figures, and a share
    # that is exactly a half (23/40 = 57.5 %) rounds up like 87.5 % does, whatever its binary representation
    assert pn.sig(9.996, 2) == "10" and pn.sig(0.09996, 2) == "0.10" and pn.sig(99.96) == "100"
    assert pn.sig(0.0999, 3) == "0.0999" and pn.sig(2.621611) == "2.62"
    assert (pn.pct(23 / 40), pn.pct(0.925), pn.pct(0.875), pn.pct(0.7323)) == ("58", "93", "88", "73")
    assert pn.pct(0.125, 1) == "12.5"


@pytest.fixture(scope="module")
def numbers():
    sources = [pn.E1_H1A, pn.E2_H1C, pn.E2_H2, pn.E2_SECONDARY, pn.E2_CURVES, pn.E2_DELAY, pn.E3_ANALYSIS]
    missing = [s for s in sources if not (ROOT / s).exists()]
    if missing:
        pytest.skip(f"analysis outputs absent: {missing}")
    return pn.generate()


def test_every_key_is_unique_well_formed_and_has_its_source_above_it(numbers):
    keys = numbers.keys()
    assert len(keys) == len(set(keys)) and len(keys) > 100
    assert all(re.fullmatch(r"[a-z0-9.]+", k) for k in keys)
    lines = numbers.text().splitlines()
    defs = [i for i, line in enumerate(lines) if line.startswith(r"\expandafter\def")]
    assert len(defs) == len(keys)
    assert all(lines[i - 1].startswith("% src: ") for i in defs)
    assert "run 20261013-102613-E2-bench_factor-623b58" in numbers.text()


def test_spot_checks_against_the_registered_analyses(numbers):
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    assert values["e2.h2"] == "0.164" and values["e2.h2b"] == "2.62"
    assert (values["e2.h2b.noc5"], values["e2.h2b.noc5.ci.low"], values["e2.h2b.noc5.ci.high"]) == ("1.85", "1.26",
                                                                                                     "2.76")
    assert values["e2.n.uncertified"] == "23" and values["e2.c5.uncertified"] == "9" and values["e2.c5.nports"] == "3"
    assert values["e1.h1a.p"] == r"\ensuremath{2.9\times10^{-5}}"
    assert values["e3.ff.gmv.h3a.p.tost.holm"] == r"\ensuremath{2.0\times10^{-4}}"
    assert (values["e3.ff.gmv.h3b.slope"], values["e3.ff.mv.h3b.slope"]) == ("0.0118", r"\ensuremath{4.70\times10^{-5}}")
    # the percentile interval of the plan (§2 H3b), as the analysis decides significance on it
    assert (values["e3.ff.gmv.h3b.slope.ci.low"], values["e3.ff.gmv.h3b.slope.ci.high"]) == ("0.00478", "0.0193")
    assert values["e2.curves.1049.qubo.pct"] == "0"
    if (ROOT / pn.E2_M11).exists():
        assert (values["e2.m11.t3.scip.median"], values["e2.m11.t4.scip.median"], values["e2.m11.t3.oa.median"]) == (
            "262", "14", "3.1")
        assert values["e2.m11.t4.scip.nours"] == "15" and values["e2.m11.t4.scip.npub"] == "14"


def test_the_range_of_trivial_shares_over_the_factor_cells_is_their_minimum_and_maximum(numbers):
    # the abstract and the introduction quote the factor cells C1–C3 as one range
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    shares = [int(values[f"e2.a3.{c}.pct"]) for c in ("c1", "c2", "c3")]
    assert values["e2.a3.factor.min.pct"] == str(min(shares)) == "73"
    assert values["e2.a3.factor.max.pct"] == str(max(shares)) == "80"


def test_the_outputs_added_for_the_review_r1_are_read_from_their_registered_sources(numbers):
    """Planned outputs that the first draft left out and the post hoc descriptions of §12, 2026-10-19 (review r1)."""
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    # RQ1: the pools of the real samplers (distinct subsets per call) and the share of instances above the target
    assert (values["e1.pool.tabu.unique"], values["e1.pool.swap.unique"]) == ("10", "3")
    assert (values["e1.pipe.swap.m200.nabove"], values["e1.pipe.ninstances"], values["e1.eform.m50.all.nexceed"]) == (
        "25", "160", "6")
    # A3: the gap of the common start in bp of CE, the undecided dense instances, the non-binding OR-Library points
    assert values["e2.a3.c2.gstart.max.bp"] == "16" and values["e2.a3.d1.n200.nundecided"] == "17"
    assert values["e2.a3.c5.nnonbinding"] == "55"
    # the distribution over the instances and the runs that never reached the target
    assert values["e2.inst.c2.rb.median"] == "0.47" and values["e2.inst.c2.rb.below.pct"] == "68"
    assert (values["e2.censor.c4.qubo"], values["e2.censor.c4.ls"]) == ("24", "0")
    # post hoc: the penalty samplers in the place of the representative; the first own portfolio
    assert (values["e2.sa.h2"], values["e2.tabu.h2"]) == ("7.74", "3.24")
    assert values["e2.first.c1.qubo.notworse.pct"] == "88" and values["e2.first.notlater.max.pct"] == "0"
    # tuning of the exact class and the times behind the ratios of M11
    assert (values["e2.tune.exact.n100.nconfigs"], values["e2.tune.exact.n200.nconfigs"]) == ("7", "5")
    # RQ3: the dose of rank 2 and the regime of the lower bound of K
    assert values["e3.ff.mv.dose2.median"] == "6.1" and values["e3.ff.regime.lb.pct"] == "96"
    assert values["e3.us.regime.lb.pct"] == "100" and values["e3.ff.mv.block"] == "42"


def test_the_sensitivity_to_the_exact_baseline_is_read_from_its_registered_analyses(numbers):
    """§12, 2026-10-19: the exact class re-run as SCIP with aggressive primal heuristics and as OA in every cell; the
    representative on the same inputs gives back the confirmatory estimate (the references did not move)."""
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    if "e2.exactsens.base.h2" not in values:
        pytest.skip("the analyses of the sensitivity are absent")
    assert (values["e2.exactsens.base.h2"], values["e2.exactsens.base.h2.ci.high"]) == (values["e2.h2"],
                                                                                        values["e2.h2.ci.high"])
    assert (values["e2.exactsens.scipaggr.h2"], values["e2.exactsens.oa.h2"]) == ("0.108", "0.128")
    assert values["e2.exactsens.oa.pirel.c3"] == "1.0"  # in C3 the representative is OA itself


def test_the_outputs_of_the_minor_points_of_the_review_r1_are_read_from_their_registered_sources(numbers):
    """Review r1, the minor points (2026-11-14): the split of the residual of the sampler (§12 B2), the descriptive
    operators of RQ3, the conditions of the timed runs and the volatility behind the margin of the mean-variance arm."""
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    # B2 at m = 200 in units of τ: the short pool is most of the residual of tabu search and all of that of swap-SA
    assert (values["e1.samp.sa.m200.tau"], values["e1.samp.tabu.m200.tau"], values["e1.samp.swap.m200.tau"]) == (
        "7.1", "0.54", "0.73")
    assert (values["e1.short.sa.m200.share.pct"], values["e1.short.tabu.m200.share.pct"],
            values["e1.short.swap.m200.share.pct"]) == ("0", "80", "100")
    # the operators (a) and (b) of RQ3: reach of the levels and the differences at the reached levels
    assert (values["e3.op.mv.swap.g10.reach.pct"], values["e3.op.gmv.swap.g100.reach.pct"]) == ("17", "96")
    assert (values["e3.op.gmv.swap.g25.var.pct"], values["e3.op.gmv.swap.g100.var.pct"]) == ("2.7", "9.8")
    assert values["e3.op.mv.swap.g100"] == r"\ensuremath{-}0.0129"
    # the timed runs of RQ2 and H1c: peak load averages and the CPU time over the wall time of every method run
    assert (values["e2.timing.load.min"], values["e2.timing.load.max"]) == ("16.7", "20.4")
    assert values["e2.timing.cpuwall.min.pct"] == "99.87" and values["e2.timing.nruns"] == r"13\,226"
    # the pilot volatility of the optimum of the mean-variance arm behind Δ_SR = SESOI/σ*
    assert values["cfg.e3.sigma.star"] == "0.120"
    # §12, 2026-11-14 (exploratory): the share of trivial instances at other targets, from the screening's gaps
    assert (values["e2.a3tau.factor.t1e4.min.pct"], values["e2.a3tau.factor.t1e4.max.pct"]) == ("47", "52")
    assert (values["e2.a3tau.factor.t1e2.min.pct"], values["e2.a3tau.factor.t1e2.max.pct"]) == ("99", "100")
    assert (values["e2.a3tau.c4.t1e4.pct"], values["e2.a3tau.c4.t1e2.pct"]) == ("30", "82")
    assert (values["e2.a3tau.c5.t1e2.pct"], values["e2.a3tau.c5.t1e2.max.pct"], values["e2.a3tau.c5.t1e2.nundecided"]) == (
        "84", "89", "3")


def test_the_outputs_added_for_the_review_r2_are_read_from_their_registered_sources(numbers):
    """Review r2 (2026-11-14): the best open-source exact configuration on each instance (§12, post hoc), the factor
    cells at τ = 1e-2, the ports of C5, the coverage of the US universe, the US sensitivity estimate and H1a's median."""
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    assert (values["e2.exactsens.best.h2"], values["e2.exactsens.best.h2.ci.high"]) == ("0.257", "0.400")
    assert (values["e2.exactsens.best.c12.oa"], values["e2.exactsens.best.c12.n"]) == ("45", "80")
    assert (values["e2.a3tau.factor.t1e2.nnontrivial"], values["e2.a3tau.factor.n"]) == ("1", "536")
    assert values["e2.tau1e2.bp.factor"] == "14"
    assert (values["e2.c5.ports.min"], values["e2.c5.ports.max"], values["e2.c5.n.min"], values["e2.c5.n.max"]) == (
        "2", "4", "85", "98")
    assert (values["e3.us.coverage.first.pct"], values["e3.us.coverage.last.pct"], values["e3.us.coverage.median.pct"]) == (
        "73", "99", "88")
    assert (values["e3.us.coverage.ge90.nfolds"], values["e3.us.coverage.ge90.from.year"]) == ("69", "2020")
    assert (values["e3.us.coverage.byyear.first.year"], values["e3.us.coverage.byyear.first.pct"],
            values["e3.us.coverage.byyear.last.year"], values["e3.us.coverage.byyear.last.pct"]) == ("2013", "74", "2025", "98")
    assert values["e3.us.mv.sens.coverage"] == "0.0198"
    assert (values["e1.h1a.diff.median"], values["e1.h1a.diff.median.ci.high"]) == ("0", "0.0015")
    # C5: single-flip annealing never improved the common start; tabu search on 4 points, in at most 4 of 10 runs
    assert (values["e2.c5.sa.improved.runs"], values["e2.c5.tabu.improved.runs"]) == ("0", "12")
    assert (values["e2.c5.tabu.improved.points"], values["e2.c5.tabu.improved.maxseeds"]) == ("4", "4")
    # the screening's re-check against the certified scale: one instance would change sides, its decision stands
    assert (values["e2.screen.refcheck.n"], values["e2.screen.refcheck.flipped"]) == ("781", "1")
    assert values["e2.screen.refcheck.gstart"] == "0.00101"
    # M11: building the SCIP model in Python is a small part of its time
    assert (values["e2.m11.t3.scip.build.median"], values["e2.m11.t3.scip.solve.median"]) == ("0.020", "4.7")
    # the exact enumeration of the best supports: 33 MIQPs per fold and arm, all certified
    assert (values["e3.kbest.nmiqp.median"], values["e3.kbest.certified.pct"]) == ("33", "100")
    assert (values["e3.kbest.elapsed.median"], values["e3.kbest.elapsed.max"]) == ("54", "298")


def test_the_outputs_added_for_the_review_of_the_supervisor_are_read_from_their_registered_sources(numbers):
    """The review of the manuscript by the scientific supervisor (§12, 2026-11-22): precision and band (M2, M3), the
    spread of the tuning criterion (M5) and the final gap (m9)."""
    values = {key: value for _, _, entries in numbers.blocks for key, value in entries}
    # the pooled estimates keep their outcomes under 97.5 % intervals and under bands up to these factors
    assert (values["e2.band.h2.max"], values["e2.band.h2b.max"]) == ("3.89", "1.71")
    assert (values["e2.bonf.h2.ci.low"], values["e2.bonf.h2.ci.high"]) == ("0.101", "0.274")
    assert (values["e2.bonf.h2b.ci.low"], values["e2.bonf.h2b.ci.high"]) == ("1.63", "4.39")
    assert values["e2.bonf.h2"] == values["e2.h2"] and values["e2.bonf.h2b"] == values["e2.h2b"]
    assert (values["e2.prec.h2.factor"], values["e2.prec.h2b.factor"]) == ("1.56", "1.54")
    assert (values["e2.rule.nuncapped.min"], values["e2.rule.nuncapped.max"]) == ("376", "818")
    assert (values["e2.prec.mde.min"], values["e2.prec.mde.max"], values["e2.prec.mde.c4"]) == ("2.1", "3.3", "2.8")
    # swap-SA depends on its tuning; local search beats the best exact configuration with any of its configurations
    assert (values["e2.tunesens.swap.median.min"], values["e2.tunesens.swap.median.max"]) == ("3.5", "7.0")
    assert [values[f"e2.tunesens.swap.median.vsexact.n{n}"] for n in (100, 200, 400)] == ["5.30", "1.04", "1.33"]
    assert [values[f"e2.tunesens.swap.winner.vsexact.n{n}"] for n in (100, 200, 400)] == ["1.5", "0.15", "0.26"]
    assert values["e2.tunesens.ls.worst.vsexact.max"] == "0.56"
    assert values["e2.tunesens.sa.ntie.min"] == values["e2.tunesens.sa.nconfigs"] == "30"
    # the median over the seeds of the final gap at the target; with 10 seeds the median of an even sample can miss
    # where the Kaplan-Meier median of the time to the target does not (C1: 7 against 6), so the two are not compared
    assert [values[f"e2.fgap.c{i}.qubo.attarget"] for i in (1, 2, 3, 4)] == ["33", "38", "36", "16"]
    assert (values["e2.fgap.c13.qubo.max.tau"], values["e2.fgap.c4.qubo.median.tau"]) == ("2.4", "2.4")
    # M6: the repetition of 30 instances in another session (run 20261125-180205-E2-stability-eeeaa6)
    assert values["e2.stab.n"] == "30"
    assert [values[f"e2.stab.{r}.noutside"] for r in ("exact", "qubo", "ls")] == ["3", "0", "0"]
    assert [values[f"e2.stab.{r}.median"] for r in ("exact", "qubo", "ls")] == ["1.01", "1.01", "1.01"]
    assert (values["e2.stab.logr.diff.max"], values["e2.stab.logrb.diff.max"]) == ("0.17", "0.015")
    assert values["e2.gstart.max"] == "0.076"
    assert all(values[f"e2.fgap.c{i}.ls.attarget"] == values[f"e2.fgap.c{i}.ls.n"] for i in (1, 2, 3, 4, 5))


def test_the_raw_rows_are_read_packed_or_unpacked(tmp_path):
    import gzip
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "results.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
    (tmp_path / "b").mkdir()
    with gzip.open(tmp_path / "b" / "results.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write('{"x": 2}\n\n')
    assert pn._rows(tmp_path / "a") == [{"x": 1}] and pn._rows(tmp_path / "b") == [{"x": 2}]


def test_the_committed_file_is_what_the_sources_give(numbers):
    assert pn.OUT.exists(), "run scripts/paper_numbers.py"
    assert pn.OUT.read_text(encoding="utf-8") == numbers.text() + "\n", "rerun scripts/paper_numbers.py"
