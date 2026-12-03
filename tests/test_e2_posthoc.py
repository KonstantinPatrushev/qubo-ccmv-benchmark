"""The descriptive and post hoc analyses of RQ2 after the review of the manuscript by the scientific supervisor
(``cif.experiments.e2_posthoc``; ANALYSIS_PLAN §12, entries of 2026-11-22)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cif.experiments import e2_analysis as an
from cif.experiments import e2_pilot as pilot
from cif.experiments import e2_posthoc as ph

ROOT = Path(__file__).resolve().parents[1]
H2_DIR = ROOT / "results" / "E2" / "analysis" / "h2_20261017"
N_RULE = ROOT / "configs" / "E2" / "pilot" / "n_rule.json"
BENCH = ROOT / "runs" / "20261013-102613-E2-bench_factor-623b58"
ELIG = ROOT / "configs" / "E2" / "pilot" / "eligibility_test.json"
REFERENCES = [ROOT / "runs" / "20261012-203423-E2-elig_test-e009b3", ROOT / "runs" / "20261013-032118-E2-elig_test-e009b3"]


def _ref(f_ref: float = 0.0, s_ref: float = 1.0) -> pilot.RefValue:
    return pilot.RefValue("x", f_ref, s_ref, "certified", "test", 1, False)


# --- precision and band ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("sd", "uncapped", "capped"), [(0.1, 1, 20), (0.5, 24, 24), (2.958, 818, 40)])
def test_the_rule_of_the_plan_with_and_without_its_cap(sd, uncapped, capped):
    assert ph.rule_n(sd, cap=False) == uncapped
    assert ph.rule_n(sd) == capped


def test_the_detectable_ratio_is_the_normal_approximation():
    z = 1.959963984540054 + 0.8416212335729143
    assert ph.detectable_ratio(1.0, 40) == pytest.approx(math.exp(z / math.sqrt(40)), rel=1e-12)
    assert ph.detectable_ratio(0.0, 7) == 1.0
    with pytest.raises(ValueError):
        ph.detectable_ratio(1.0, 0)
    with pytest.raises(ValueError):
        ph.detectable_ratio(float("nan"), 40)


def test_the_band_sensitivity_and_the_largest_band_that_keeps_the_outcome():
    better = [math.log(0.106), math.log(0.257)]
    assert ph.band_outcomes(better, (1.5, 4.0)) == {"1.5": "qubo_better", "4": "direction_only"}
    limit = ph.band_limit(better)
    assert limit["direction"] == "qubo_better" and limit["band_max"] == pytest.approx(1 / 0.257)
    worse = [math.log(1.71), math.log(4.08)]
    assert ph.band_outcomes(worse, (1.5, 2.0)) == {"1.5": "qubo_worse", "2": "direction_only"}
    assert ph.band_limit(worse)["band_max"] == pytest.approx(1.71)
    assert ph.band_limit([-0.1, 0.2]) == {"direction": None, "band_max": None}


# --- tuning --------------------------------------------------------------------------------------------------------

def test_the_spread_of_the_tuning_criterion():
    group = {"ranking": [{"id": f"c{i}", "criterion": c} for i, c in enumerate([5.0, 1.0, 3.0, 2.0, 4.0])],
             "winner": "c1", "second": "c3", "n_in_tie_band": 1}
    s = ph.tuning_spread(group)
    assert (s["winner"]["id"], s["second"]["id"], s["median"]["id"], s["worst"]["id"]) == ("c1", "c3", "c2", "c0")
    assert s["ratio_to_winner"] == {"second": 2.0, "median": 3.0, "worst": 5.0}
    assert s["quantiles"]["median"] == 3.0 and s["n_configs"] == 5
    with pytest.raises(ValueError, match="winner"):
        ph.tuning_spread({**group, "winner": "nope"})


def test_the_tuning_report_reads_the_registered_screen():
    screen = json.loads((ROOT / "configs" / "E2" / "pilot" / "screen.json").read_text(encoding="utf-8"))
    report = ph.tuning_report(screen)
    assert set(report["sizes"]) == {"100", "200", "400"}
    for size, block in report["sizes"].items():
        assert set(block["groups"]) == set(ph.TUNING_GROUPS)
        assert block["groups"]["swap_sa/pi"]["n_configs"] == 30
        assert all(v >= 1.0 for g in block["groups"].values() for v in g["ratio_to_winner"].values()
                   if g["winner"]["criterion"] == min(r["criterion"] for r in
                                                       screen["sizes"][size]["groups"]["swap_sa/pi"]["ranking"]))


# --- curves --------------------------------------------------------------------------------------------------------

def test_the_gap_on_the_grid_is_the_step_function_of_pi_plus():
    row = {"instance_id": "x", "start_time_s": 1.0, "start_f": 1.0, "trajectory": [[2.0, 0.5], [5.0, 0.2]]}
    grid = (0.5, 1.0, 1.5, 2.0, 4.0, 5.0, 10.0)
    assert ph.gap_on_grid(row, _ref(), grid).tolist() == [1.0, 1.0, 1.0, 0.5, 0.5, 0.2, 0.2]
    # min(1, ·) and the start before t0
    assert ph.gap_on_grid(row, _ref(0.0, 0.5), grid).tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.4]
    # an improvement timed before the start counts from the start
    early = {**row, "trajectory": [[0.5, 0.3]]}
    assert ph.gap_on_grid(early, _ref(), (0.6, 1.0, 2.0)).tolist() == [1.0, 0.3, 0.3]
    with pytest.raises(ValueError, match="common start"):
        ph.gap_on_grid({**row, "start_f": None}, _ref(), grid)


# --- on the registered runs ---------------------------------------------------------------------------------------

needs_runs = pytest.mark.skipif(not (H2_DIR / "instances.csv").exists() or not (BENCH / "results.jsonl").exists(),
                                reason="the registered runs are not unpacked (scripts/unpack_runs.py)")


@needs_runs
def test_the_precision_report_reproduces_the_registered_intervals():
    h2 = json.loads((H2_DIR / "h2.json").read_text(encoding="utf-8"))
    report = ph.precision_report(h2, pd.read_csv(H2_DIR / "instances.csv"),
                                 json.loads(N_RULE.read_text(encoding="utf-8")))
    assert report["pooled"]["H2"]["outcome"] == h2["pooled"]["H2"]["outcome"]
    assert report["pooled"]["H2"]["bands"]["1.5"] == h2["pooled"]["H2"]["outcome"]
    assert report["pooled"]["H2b"]["bands"]["1.5"] == h2["pooled"]["H2b"]["outcome"]
    b = report["pooled"]["H2"]["bonferroni"]
    assert b["level"] == pytest.approx(0.975)
    # a wider interval contains the 95 % one
    assert b["ci_log"][0] <= report["pooled"]["H2"]["ci_log"][0] and b["ci_log"][1] >= report["pooled"]["H2"]["ci_log"][1]
    for cell in ("C1", "C2", "C3", "C4"):
        assert report["cells"][cell]["rule"]["n_used"] == 40


@needs_runs
def test_a_repetition_identical_to_the_original_has_ratios_of_one():
    rows, errors = pilot.load_rows([BENCH])
    assert not errors
    report = json.loads(ELIG.read_text(encoding="utf-8"))
    firsts = {c: [an._unit(u) for u in report["cells"][c]["selected"][:2]] for c in ("C1", "C2")}
    roles = set(an.REPRESENTATIVES.values())
    repeat = [r for r in rows if r["cell"] in firsts and an._unit_of(r) in firsts[r["cell"]]
              and roles & set(r.get("roles") or ())]
    out = ph.stability_report(rows, repeat, report, pilot.reference_rows(REFERENCES))
    assert {k: v["median"] for k, v in out["roles"].items()} == {"exact": 1.0, "qubo": 1.0, "ls": 1.0}
    assert all(v["n_outside_band"] == 0 for v in out["roles"].values())
    assert set(out["cells"]) == {"C1", "C2"} and all(v["n"] == 2 for v in out["cells"].values())
    for cell in out["cells"].values():
        assert cell["log_r_original"] == cell["log_r_repeat"]
    assert np.isfinite(out["repeat_timing"]["cpu_over_wall_median"])
