"""Descriptive and post hoc analyses of RQ2 after the review of the manuscript by the scientific supervisor
(ANALYSIS_PLAN §12, the four entries of 2026-11-22, recorded before the computation). None of them changes a
confirmatory estimate or outcome.

* ``precision`` (M2, M3): the precision of the pooled estimates of H2 and H2b and of the cells, the sample size that the
  rule of the plan would have asked for without its cap, the smallest detectable ratio, the outcomes under 97.5 %
  intervals (Bonferroni over the two pooled estimates) and under other bands of practical equivalence;
* ``tuning`` (M5): the spread of the tuning criterion over the configurations of each class, from the registered report
  of the tuning screen (calibration instances, 10 s);
* ``final-gap`` (m9): the gap of the incumbent at the budget, per representative;
* ``curves`` (M7): the median gap ``min(1, ĝ(f_inc(t)))`` over time, per cell and representative;
* ``stability`` (M6): a repetition of a part of the bench (``configs/E2/stability.yaml``) against the original rows.

``python -m cif.experiments.e2_posthoc <command> …``; each command writes a JSON report with its inputs, the state of
the code and a notice that the numbers are descriptive, and CSV tables.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cif.experiments import e2_analysis as an
from cif.experiments import e2_secondary as sec
from cif.experiments import registry
from cif.metrics import anytime
from cif.stats import rq2

SECTION12 = "ANALYSIS_PLAN §12, entries of 2026-11-22 (review of the manuscript by the scientific supervisor)"
#: the bands of the sensitivity (M2): [1/b, b]
BANDS = (1.25, 1.5, 2.0)
#: the level of each pooled interval under a Bonferroni correction over the two pooled estimates (H2, H2b)
BONFERRONI_LEVEL = 1.0 - (1.0 - rq2.POOLED_LEVEL) / 2.0
#: the sample size at which the smallest detectable ratio is reported, and its power and level (two-sided)
MDE_N, MDE_POWER, MDE_ALPHA = 40, 0.8, 0.05
#: the sample-size rule of the plan (§3): n = max(20, ceil((2·1.96·SD/ln 1.5)²)), at most 40
RULE_Z, RULE_FLOOR, RULE_CAP = 1.96, 20, 40
#: the groups of the tuning screen that rank by the primal integral (the "/gap" groups are the tuning of H1c)
TUNING_GROUPS = ("exact/pi", "sa/pi", "tabu/pi", "swap_sa/pi", "ls/pi")
#: the time grid of the curves (s): logarithmic from 0.1 s to the budget
CURVE_GRID = tuple(float(t) for t in np.geomspace(0.1, an.BUDGET_S, 31))
#: a ratio of the primal integrals of the repetition and the original outside [1/1.2, 1.2] is noted (§12, M6)
STABILITY_BAND = 1.2


# --------------------------------------------------------------------------------------------------------------------
# precision and band (M2, M3)
# --------------------------------------------------------------------------------------------------------------------

def rule_n(sd: float, *, cap: bool = True) -> int:
    """The sample size of the rule of the plan for the standard deviation ``sd`` of a log ratio; ``cap=False`` gives
    ``ceil((2·1.96·SD/ln 1.5)²)`` without the floor of 20 and the cap of 40."""
    if not (math.isfinite(sd) and sd >= 0.0):
        raise ValueError(f"sd must be a finite non-negative number, got {sd!r}")
    n = math.ceil((2.0 * RULE_Z * sd / math.log(rq2.EQUIVALENCE_FACTOR)) ** 2)
    return min(RULE_CAP, max(RULE_FLOOR, n)) if cap else n


def detectable_ratio(sd: float, n: int, *, power: float = MDE_POWER, alpha: float = MDE_ALPHA) -> float:
    """The smallest ratio whose logarithm a two-sided test of level ``alpha`` detects with ``power`` from ``n``
    independent log ratios of standard deviation ``sd`` (normal approximation): ``exp((z₁₋α/₂ + z_power)·SD/√n)``."""
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not (math.isfinite(sd) and sd >= 0.0):
        raise ValueError(f"sd must be a finite non-negative number, got {sd!r}")
    z = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))
    return math.exp(z * sd / math.sqrt(int(n)))


def band_outcomes(ci_log: Sequence[float], bands: Sequence[float] = BANDS) -> dict[str, str]:
    """The outcome of :func:`cif.stats.rq2.outcome` of the interval ``ci_log`` (of a log ratio) for each band."""
    low, high = (float(x) for x in ci_log)
    return {f"{b:g}": rq2.outcome(low, high, factor=float(b)) for b in bands}


def band_limit(ci_log: Sequence[float]) -> dict[str, Any]:
    """The largest factor ``b`` of the band ``[1/b, b]`` for which the interval keeps an outcome "better" or "worse":
    ``exp(−high)`` if the interval lies below zero, ``exp(low)`` if above; ``None`` if it contains zero."""
    low, high = (float(x) for x in ci_log)
    if high < 0.0:
        return {"direction": "qubo_better", "band_max": math.exp(-high)}
    if low > 0.0:
        return {"direction": "qubo_worse", "band_max": math.exp(low)}
    return {"direction": None, "band_max": None}


def _half_width(ci_log: Sequence[float]) -> dict[str, float]:
    low, high = (float(x) for x in ci_log)
    return {"half_width_log": (high - low) / 2.0, "factor": math.exp((high - low) / 2.0)}


def _cells_of(instances: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """The cluster means of log R and log R_b per cell, as the estimate of H2 forms them
    (:func:`cif.experiments.e2_analysis._estimate`)."""
    usable = instances[instances["excluded"].isna() | (instances["excluded"].astype(str) == "")]
    out = {}
    for cell, part in usable.groupby("cell", sort=False):
        clusters = part["cluster"].astype(str).tolist()
        _, log_r = rq2.mean_of_means(part["log_r"].to_numpy(float), clusters)
        _, log_rb = rq2.mean_of_means(part["log_r_b"].to_numpy(float), clusters)
        out[str(cell)] = {an._METRIC["H2"]: log_r, an._METRIC["H2b"]: log_rb}
    return out


def precision_report(h2: Mapping, instances: pd.DataFrame, n_rule: Mapping) -> dict:
    """The report of ``precision`` from the registered H2 report (``h2.json``), its table of instances and the report of
    the sample-size rule. The pooled bootstrap is redrawn with the settings of the H2 report and must reproduce its 95 %
    intervals exactly before the 97.5 % intervals are read."""
    s = h2["settings"]
    if not s.get("prespecified"):
        raise ValueError("the H2 report was not computed with the prespecified settings")
    pooled_cells = list(h2["pooled"]["cells"])
    cells = _cells_of(instances)
    redo = rq2.estimate_rq2(cells, pooled=pooled_cells, seed=int(s["seed"]), n_boot=int(s["n_boot"]),
                            level=float(s["level"]))
    for name, metric in an._METRIC.items():
        got = redo.pooled[metric].interval
        want = h2["pooled"][name]["ci_log"]
        if abs(got.low - want[0]) > 1e-12 or abs(got.high - want[1]) > 1e-12:
            raise ValueError(f"the redrawn {name} interval ({got.low}, {got.high}) differs from the report {want}")
    bonf = rq2.estimate_rq2(cells, pooled=pooled_cells, seed=int(s["seed"]), n_boot=int(s["n_boot"]),
                            level=BONFERRONI_LEVEL)
    pooled: dict[str, Any] = {}
    for name, metric in an._METRIC.items():
        part = h2["pooled"][name]
        iv = bonf.pooled[metric].interval
        pooled[name] = {
            "estimate_log": part["estimate_log"], "ratio": part["ratio"], "level": part["level"],
            "ci_log": part["ci_log"], "ci_ratio": part["ci_ratio"], "outcome": part["outcome"],
            **_half_width(part["ci_log"]),
            "bands": band_outcomes(part["ci_log"]), **band_limit(part["ci_log"]),
            "bonferroni": {"level": BONFERRONI_LEVEL, "ci_log": [iv.low, iv.high],
                           "ci_ratio": [math.exp(iv.low), math.exp(iv.high)],
                           "outcome": rq2.outcome(iv.low, iv.high), "bands": band_outcomes([iv.low, iv.high]),
                           **band_limit([iv.low, iv.high])},
        }
    rule_cells = n_rule.get("cells") or {}
    by_cell: dict[str, Any] = {}
    for cell, block in h2["cells"].items():
        if cell not in cells:
            continue
        entry: dict[str, Any] = {"in_pooled": bool(block.get("in_pooled")), "n_clusters": len(cells[cell]["log_r"])}
        for name, metric in an._METRIC.items():
            values = cells[cell][metric]
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
            part = block.get(name) or {}
            entry[name] = {
                "estimate_log": part.get("estimate_log"), "level": part.get("level"), "ci_log": part.get("ci_log"),
                "outcome": part.get("outcome"), **(_half_width(part["ci_log"]) if part.get("ci_log") else {}),
                "sd_log": sd,
                "detectable_ratio_n40": detectable_ratio(sd, MDE_N) if sd is not None else None,
                "detectable_ratio_n": detectable_ratio(sd, entry["n_clusters"]) if sd is not None else None,
            }
        if cell in rule_cells:
            rc = rule_cells[cell]
            sd = max(float(rc["sd_log_r"]), float(rc["sd_log_r_b"]))
            capped = rule_n(sd)
            if capped != int(rc["n_instances"]):
                raise ValueError(f"{cell}: the rule gives {capped}, the n_rule report {rc['n_instances']}")
            entry["rule"] = {"sd_calibration": sd, "n_uncapped": rule_n(sd, cap=False), "n_used": capped}
        by_cell[cell] = entry
    return {
        "kind": "e2-precision", "schema": "e2-precision/1", "plan_version": "v2.4", "analysis": "descriptive",
        "confirmatory": False,
        "notice": f"DESCRIPTIVE ({SECTION12}, M2 and M3): precision of the registered estimates, the 97.5 % intervals "
                  "of a Bonferroni correction over H2 and H2b, and the outcomes under other bands; nothing changes",
        "settings": {"h2": {k: s[k] for k in ("n_boot", "seed", "level", "family_level", "cell_level")},
                     "bands": list(BANDS), "bonferroni_level": BONFERRONI_LEVEL,
                     "detectable": {"n": MDE_N, "power": MDE_POWER, "alpha": MDE_ALPHA},
                     "rule": {"z": RULE_Z, "floor": RULE_FLOOR, "cap": RULE_CAP,
                              "factor": rq2.EQUIVALENCE_FACTOR}},
        "pooled_cells": pooled_cells, "pooled": pooled, "cells": by_cell,
    }


# --------------------------------------------------------------------------------------------------------------------
# tuning (M5)
# --------------------------------------------------------------------------------------------------------------------

def tuning_spread(group: Mapping) -> dict:
    """The spread of the criterion over the configurations of one group of the tuning screen: the winner and the
    runner-up of the report, the configuration of the median rank (rank ⌈n/2⌉ by the criterion) and the worst, the
    quartiles of the criteria and the ratios to the winner."""
    ranking = sorted(group["ranking"], key=lambda r: float(r["criterion"]))
    if not ranking:
        raise ValueError("an empty ranking")
    by_id = {r["id"]: float(r["criterion"]) for r in ranking}
    winner = group["winner"]
    if winner not in by_id:
        raise ValueError(f"the winner {winner!r} is not in the ranking")
    best = by_id[winner]
    if not (math.isfinite(best) and best > 0.0):
        raise ValueError(f"the criterion of the winner must be positive, got {best!r}")
    values = np.array([float(r["criterion"]) for r in ranking])
    median_cfg = ranking[math.ceil(len(ranking) / 2) - 1]
    worst_cfg = ranking[-1]
    second = group.get("second")
    out = {
        "n_configs": len(ranking), "n_in_tie_band": group.get("n_in_tie_band"),
        "winner": {"id": winner, "criterion": best},
        "second": {"id": second, "criterion": by_id.get(second)} if second else None,
        "median": {"id": median_cfg["id"], "criterion": float(median_cfg["criterion"])},
        "worst": {"id": worst_cfg["id"], "criterion": float(worst_cfg["criterion"])},
        "quantiles": {q: float(np.quantile(values, p)) for q, p in (("q1", 0.25), ("median", 0.5), ("q3", 0.75))},
    }
    out["ratio_to_winner"] = {k: out[k]["criterion"] / best for k in ("second", "median", "worst")
                              if out.get(k) and out[k]["criterion"] is not None}
    return out


def tuning_report(screen: Mapping) -> dict:
    """The report of ``tuning`` from the registered report of the tuning screen (``configs/E2/pilot/screen.json``)."""
    sizes: dict[str, Any] = {}
    for size, block in screen["sizes"].items():
        groups = {name: tuning_spread(block["groups"][name]) for name in TUNING_GROUPS if name in block["groups"]}
        exact = groups["exact/pi"]["winner"]["criterion"]
        cross = {}
        for name in ("swap_sa/pi", "ls/pi"):
            if name in groups:
                cross[name] = {k: groups[name][k]["criterion"] / exact for k in ("winner", "median", "worst")}
        sizes[size] = {"groups": groups, "against_exact_winner": cross}
    return {
        "kind": "e2-tuning-spread", "schema": "e2-tuning-spread/1", "plan_version": "v2.4", "analysis": "exploratory",
        "confirmatory": False,
        "notice": f"EXPLORATORY ({SECTION12}, M5): the tuning criterion (median over the calibration instances of the "
                  "median over the seeds of PI+ at 10 s) over the configurations of each class; not a test contrast",
        "settings": {"groups": list(TUNING_GROUPS), "criterion": (screen.get("settings") or {}).get("criteria", {}).get("pi"),
                     "budget_s": (screen.get("settings") or {}).get("budget_s"),
                     "median_rank": "ceil(n/2) by the criterion"},
        "sizes": sizes,
    }


# --------------------------------------------------------------------------------------------------------------------
# final gap and curves (m9, M7)
# --------------------------------------------------------------------------------------------------------------------

def gap_on_grid(row: Mapping, ref, grid: Sequence[float] = CURVE_GRID) -> np.ndarray:
    """``min(1, ĝ(f_inc(t)))`` of a warm row on the times of ``grid``: the incumbent is the common start (from its
    time t₀ on) and the improvements of the trajectory, as in PI⁺; before t₀ the value is the gap of the start."""
    t0, f0 = row.get("start_time_s"), row.get("start_f")
    if t0 is None or f0 is None or not math.isfinite(float(f0)):
        raise ValueError(f"{row.get('instance_id')}: a warm row with a common start is needed")
    times, values = anytime.incumbent_curve(row["trajectory"], start=(float(t0), float(f0)))
    gaps = (values - ref.f_ref) / ref.s_ref
    start_gap = (float(f0) - ref.f_ref) / ref.s_ref
    out = np.empty(len(grid))
    for k, t in enumerate(grid):
        i = int(np.searchsorted(times, t, side="right")) - 1
        out[k] = start_gap if i < 0 else gaps[i]
    return np.minimum(1.0, out)


def _load(args) -> tuple[list[dict], list[Mapping], list[dict], list[dict]]:
    """Rows, eligibility reports, reference rows and input entries of the bench (as for ``e2_analysis secondary``)."""
    pilot = an._pilot()
    files = [args.eligibility, *([args.eligibility_dense] if getattr(args, "eligibility_dense", None) else [])]
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in files]
    rows, errors = pilot.load_rows(args.rows)
    references = pilot.reference_rows(args.reference)
    inputs = [entry for role, paths in (("rows", args.rows), ("reference", args.reference))
              for entry in an._run_inputs(paths, role)]
    inputs += [{**pilot._file_entry(Path(p)), "role": "eligibility"} for p in files]
    return [*rows, *errors], reports, references, inputs


def _bench(rows, reports, references) -> tuple[list[dict], dict, Mapping]:
    pilot = an._pilot()
    used, _ = an._reference_rows(references)
    refs = pilot.reference_table([*rows, *used])
    instances = an.bench_instances(rows, reports, refs=refs, budget_s=an.BUDGET_S)
    return instances, sec._role_groups(rows), refs


def _check_against_h2(instances: Sequence[Mapping], h2_instances: pd.DataFrame | None) -> None:
    if h2_instances is None:
        return
    want = dict(zip(h2_instances["instance_id"], h2_instances["pi_qubo"], strict=True))
    got = {i["instance_id"]: i["pi"]["qubo"] for i in instances}
    if set(want) != set(got):
        raise ValueError(f"the instances differ from the H2 report ({len(got)} against {len(want)})")
    worst = max(abs(got[k] - want[k]) / want[k] for k in want)
    if worst > 1e-12:
        raise ValueError(f"the primal integrals differ from the H2 report (relative {worst:.3g})")


def _summary(values: Sequence[float]) -> dict:
    a = np.asarray(values, dtype=float)
    finite = a[np.isfinite(a)]
    out = {"n": int(a.size), "n_no_incumbent": int(np.sum(~np.isfinite(a)))}
    for name, p in (("min", 0.0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1.0)):
        out[name] = float(np.quantile(a, p)) if a.size else None  # inf sorts last: no incumbent is the worst
    out["median_finite"] = float(np.median(finite)) if finite.size else None
    return out


def final_gap_report(rows, reports, references, *, h2_instances: pd.DataFrame | None = None) -> dict:
    """The report of ``final-gap``: per instance and representative, the median over the seeds of ``ĝ`` of the incumbent
    at the budget; per cell, its distribution and the share of instances at the target τ."""
    pilot = an._pilot()
    instances, groups, refs = _bench(rows, reports, references)
    _check_against_h2(instances, h2_instances)
    records = []
    for inst in instances:
        ref = refs[inst["instance_id"]]
        group = groups[(inst["cell"], inst["unit"])]
        rec = {"cell": inst["cell"], "unit": an._unit_text(inst["unit"]), "instance_id": inst["instance_id"],
               "ref_type": inst["ref_type"], "g_start": inst["g_start"]}
        for key in an.REPRESENTATIVES:
            gaps = [pilot.row_gap_at_budget(r, ref) for r in group[key]]
            rec[f"g_final_{key}"] = float(np.median(gaps))
            rec[f"n_seeds_{key}"] = len(gaps)
        records.append(rec)
    table = pd.DataFrame(records)
    cells: dict[str, Any] = {}
    for cell, part in table.groupby("cell", sort=False):
        cells[str(cell)] = {}
        for key in an.REPRESENTATIVES:
            values = part[f"g_final_{key}"].to_numpy(float)
            cells[str(cell)][key] = {**_summary(values), "share_at_target": float(np.mean(values <= anytime.TAU_MAIN)),
                                     "n_at_target": int(np.sum(values <= anytime.TAU_MAIN))}
    return {
        "kind": "e2-final-gap", "schema": "e2-final-gap/1", "plan_version": "v2.4", "analysis": "descriptive",
        "confirmatory": False,
        "notice": f"DESCRIPTIVE ({SECTION12}, m9): the gap of the incumbent at the budget of 60 s, median over the seeds "
                  "per instance; not part of any estimate",
        "settings": {"budget_s": an.BUDGET_S, "tau": anytime.TAU_MAIN, "representatives": dict(an.REPRESENTATIVES)},
        "cells": cells, "instances": records,
    }


def curves_report(rows, reports, references, *, h2_instances: pd.DataFrame | None = None,
                  grid: Sequence[float] = CURVE_GRID) -> dict:
    """The report of ``curves``: per cell, representative and time of the grid, the quartiles over the instances of the
    median over the seeds of ``min(1, ĝ(f_inc(t)))``."""
    instances, groups, refs = _bench(rows, reports, references)
    _check_against_h2(instances, h2_instances)
    per: dict[tuple[str, str], list[np.ndarray]] = {}
    for inst in instances:
        ref = refs[inst["instance_id"]]
        group = groups[(inst["cell"], inst["unit"])]
        for key in an.REPRESENTATIVES:
            curves = np.vstack([gap_on_grid(r, ref, grid) for r in group[key]])
            per.setdefault((inst["cell"], key), []).append(np.median(curves, axis=0))
    table = []
    for (cell, key), curves in per.items():
        stack = np.vstack(curves)
        q1, med, q3 = np.quantile(stack, [0.25, 0.5, 0.75], axis=0)
        for k, t in enumerate(grid):
            table.append({"cell": cell, "role": key, "t_s": float(t), "n": int(stack.shape[0]),
                          "q1": float(q1[k]), "median": float(med[k]), "q3": float(q3[k])})
    return {
        "kind": "e2-curves", "schema": "e2-curves/1", "plan_version": "v2.4", "analysis": "descriptive",
        "confirmatory": False,
        "notice": f"DESCRIPTIVE ({SECTION12}, M7): min(1, gap of the incumbent) over time, median over the instances of "
                  "the median over the seeds; before t0 the gap of the common start",
        "settings": {"grid_s": list(grid), "budget_s": an.BUDGET_S, "representatives": dict(an.REPRESENTATIVES)},
        "table": table,
    }


# --------------------------------------------------------------------------------------------------------------------
# stability (M6)
# --------------------------------------------------------------------------------------------------------------------

def _subset_report(report: Mapping, units: Mapping[str, set]) -> dict:
    """A copy of the eligibility report whose cells select only ``units[cell]`` (in the order of the report)."""
    out = copy.deepcopy(report)
    out["cells"] = {cell: {**st, "selected": [u for u in st["selected"] if an._unit(u) in units[cell]]}
                    for cell, st in report["cells"].items() if cell in units}
    summary = dict(out.get("summary") or {})  # the pooled set of the part: its cells only
    summary["cells"] = [c for c in summary.get("cells") or [] if c in units]
    out["summary"] = summary
    for cell, st in out["cells"].items():
        if len(st["selected"]) != len(units[cell]):
            raise ValueError(f"{cell}: the repetition has instances that the report does not select")
    return out


def stability_report(original, repeat, report: Mapping, references, *, manifest: Mapping | None = None) -> dict:
    """The report of ``stability``: the primal integrals PI⁺ of the representatives on the instances of the repetition,
    in the original run and in the repetition (median over the same seeds), their ratio per instance and role, and the
    mean log R and log R_b of the part in both runs per cell."""
    pilot = an._pilot()
    repeat = list(repeat)
    units: dict[str, set] = {}
    for row in repeat:
        units.setdefault(row["cell"], set()).add(an._unit_of(row))
    part = _subset_report(report, units)
    roles = set(an.REPRESENTATIVES.values())
    kept = [r for r in original if r.get("cell") in units and an._unit_of(r) in units[r["cell"]]
            and roles & set(r.get("roles") or ())]
    used, _ = an._reference_rows(references)
    refs = pilot.reference_table([*original, *used])
    first = an.bench_instances(kept, [part], refs=refs, budget_s=an.BUDGET_S)
    second = an.bench_instances(repeat, [part], refs=refs, budget_s=an.BUDGET_S)
    g1, g2 = sec._role_groups(kept), sec._role_groups(repeat)
    records = []
    for a, b in zip(first, second, strict=True):
        if a["instance_id"] != b["instance_id"]:
            raise ValueError("the instances of the two runs are not in the same order")
        rec = {"cell": a["cell"], "instance_id": a["instance_id"]}
        for key in an.REPRESENTATIVES:
            s1 = sorted(r.get("solver_seed") for r in g1[(a["cell"], a["unit"])][key])
            s2 = sorted(r.get("solver_seed") for r in g2[(b["cell"], b["unit"])][key])
            if s1 != s2:
                raise ValueError(f"{a['instance_id']}, {key}: other seeds in the repetition ({s2} against {s1})")
            rec[f"pi_original_{key}"] = a["pi"][key]
            rec[f"pi_repeat_{key}"] = b["pi"][key]
            rec[f"ratio_{key}"] = b["pi"][key] / a["pi"][key]
        rec.update(log_r_original=a["log_r"], log_r_repeat=b["log_r"], log_rb_original=a["log_r_b"],
                   log_rb_repeat=b["log_r_b"])
        records.append(rec)
    table = pd.DataFrame(records)
    roles_out = {}
    for key in an.REPRESENTATIVES:
        ratios = table[f"ratio_{key}"].to_numpy(float)
        outside = np.sum((ratios < 1.0 / STABILITY_BAND) | (ratios > STABILITY_BAND))
        roles_out[key] = {**_summary(ratios), "n_outside_band": int(outside),
                          "median_outside_band": bool(not (1.0 / STABILITY_BAND <= np.median(ratios) <= STABILITY_BAND))}
    cells_out = {}
    for cell, p in table.groupby("cell", sort=False):
        cells_out[str(cell)] = {k: float(p[k].mean()) for k in ("log_r_original", "log_r_repeat", "log_rb_original",
                                                                "log_rb_repeat")} | {"n": len(p)}
    cpu = [r["method_cpu_s"] / r["method_wall_s"] for r in repeat
           if r.get("method_wall_s") and r.get("method_cpu_s") is not None]
    load = None
    if manifest is not None:
        peaks = [v for v in (manifest.get("loadavg_start_max"), manifest.get("loadavg_end_max")) if v is not None]
        load = {"loadavg_start_max": manifest.get("loadavg_start_max"),
                "loadavg_end_max": manifest.get("loadavg_end_max"), "peak": max(peaks) if peaks else None}
    return {
        "kind": "e2-stability", "schema": "e2-stability/1", "plan_version": "v2.4", "analysis": "descriptive",
        "confirmatory": False,
        "notice": f"DESCRIPTIVE ({SECTION12}, M6): a repetition of a part of the bench against the original rows; the "
                  "confirmatory estimates are not recomputed",
        "settings": {"budget_s": an.BUDGET_S, "band": STABILITY_BAND, "representatives": dict(an.REPRESENTATIVES)},
        "roles": roles_out, "cells": cells_out,
        "repeat_timing": {"n_rows": len(cpu), "cpu_over_wall_min": min(cpu) if cpu else None,
                          "cpu_over_wall_median": float(np.median(cpu)) if cpu else None, "load": load},
        "instances": records,
    }


# --------------------------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------------------------

def _finish(report: dict, inputs: list[dict], out: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    state = registry._git_state()
    code = {"git_sha": state.get("sha") or None, "git_dirty": state.get("dirty"), "branch": state.get("branch") or None}
    versions = {"python": sys.version.split()[0], **{p: metadata.version(p) for p in ("numpy", "pandas", "scipy")}}
    report.update(inputs=inputs, code=code, versions=versions)
    out.mkdir(parents=True, exist_ok=True)
    name = report["kind"].removeprefix("e2-").replace("-", "_")
    (out / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for label, frame in tables.items():
        frame.to_csv(out / f"{label}.csv", index=False)
    print(f"{report['kind']}: {out} ({report['analysis']}, not confirmatory); code {code['git_sha']} "
          f"{'dirty' if code['git_dirty'] else 'clean'}")


def _entry(path: Path, role: str) -> dict:
    return {**an._pilot()._file_entry(Path(path)), "role": role}


def _h2_instances(path: Path | None) -> pd.DataFrame | None:
    return None if path is None else pd.read_csv(Path(path) / "instances.csv")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cif.experiments.e2_posthoc", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("precision", help="precision of the estimates of RQ2 and sensitivity to the band (M2, M3)")
    p.add_argument("--h2", type=Path, required=True, help="the directory of the registered H2 report")
    p.add_argument("--n-rule", type=Path, required=True, help="the report of the sample-size rule (n_rule.json)")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("tuning", help="spread of the tuning criterion over the configurations (M5)")
    p.add_argument("--screen", type=Path, required=True, help="the report of the tuning screen (screen.json)")
    p.add_argument("--out", type=Path, required=True)
    for name, text in (("final-gap", "gap of the incumbent at the budget (m9)"), ("curves", "gap over time (M7)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--rows", type=Path, nargs="+", required=True, help="the bench runs of the H2 report")
        p.add_argument("--eligibility", type=Path, required=True)
        p.add_argument("--eligibility-dense", type=Path, default=None)
        p.add_argument("--reference", type=Path, nargs="*", default=[])
        p.add_argument("--h2", type=Path, default=None, help="the H2 report: its instances and PI+ must be reproduced")
        p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("stability", help="repetition of a part of the bench against the original (M6)")
    p.add_argument("--original", type=Path, required=True, help="the original bench run (bench_factor)")
    p.add_argument("--repeat", type=Path, required=True, help="the run of configs/E2/stability.yaml")
    p.add_argument("--eligibility", type=Path, required=True)
    p.add_argument("--reference", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    pilot = an._pilot()
    if args.command == "precision":
        h2 = json.loads((args.h2 / "h2.json").read_text(encoding="utf-8"))
        n_rule = json.loads(args.n_rule.read_text(encoding="utf-8"))
        report = precision_report(h2, pd.read_csv(args.h2 / "instances.csv"), n_rule)
        cells = pd.DataFrame([{"cell": c, "in_pooled": e["in_pooled"], "n_clusters": e["n_clusters"],
                               **{f"{h}_{k}": e[h].get(k) for h in ("H2", "H2b")
                                  for k in ("estimate_log", "half_width_log", "factor", "sd_log",
                                            "detectable_ratio_n40", "detectable_ratio_n")},
                               **{f"rule_{k}": (e.get("rule") or {}).get(k) for k in ("sd_calibration", "n_uncapped",
                                                                                      "n_used")}}
                              for c, e in report["cells"].items()])
        bands = pd.DataFrame([{"estimate": name, "level": lvl, "band": b, "outcome": o}
                              for name, part in report["pooled"].items()
                              for lvl, outs in ((part["level"], part["bands"]),
                                                (part["bonferroni"]["level"], part["bonferroni"]["bands"]))
                              for b, o in outs.items()])
        inputs = [_entry(args.h2 / "h2.json", "h2"), _entry(args.h2 / "instances.csv", "h2"),
                  _entry(args.n_rule, "n_rule")]
        _finish(report, inputs, args.out, {"precision_cells": cells, "precision_bands": bands})
    elif args.command == "tuning":
        screen = json.loads(args.screen.read_text(encoding="utf-8"))
        report = tuning_report(screen)
        table = pd.DataFrame([{"size": size, "group": g, "n_configs": e["n_configs"], "n_in_tie_band": e["n_in_tie_band"],
                               **{f"{k}_criterion": (e[k] or {}).get("criterion") for k in ("winner", "second",
                                                                                            "median", "worst")},
                               **{f"{k}_over_winner": e["ratio_to_winner"].get(k) for k in ("second", "median",
                                                                                             "worst")}}
                              for size, b in report["sizes"].items() for g, e in b["groups"].items()])
        _finish(report, [_entry(args.screen, "screen")], args.out, {"tuning_spread": table})
    elif args.command in ("final-gap", "curves"):
        rows, reports, references, inputs = _load(args)
        h2i = _h2_instances(args.h2)
        if args.h2 is not None:
            inputs.append(_entry(args.h2 / "instances.csv", "h2"))
        if args.command == "final-gap":
            report = final_gap_report(rows, reports, references, h2_instances=h2i)
            cells = pd.DataFrame([{"cell": c, "role": k, **v} for c, part in report["cells"].items()
                                  for k, v in part.items()])
            _finish(report, inputs, args.out, {"final_gap_cells": cells,
                                               "final_gap_instances": pd.DataFrame(report["instances"])})
        else:
            report = curves_report(rows, reports, references, h2_instances=h2i)
            _finish(report, inputs, args.out, {"curves": pd.DataFrame(report["table"])})
    else:
        original, e1 = pilot.load_rows([args.original])
        repeat, e2 = pilot.load_rows([args.repeat])
        if e1 or e2:
            raise ValueError(f"error rows: {len(e1)} in the original, {len(e2)} in the repetition")
        report_json = json.loads(args.eligibility.read_text(encoding="utf-8"))
        manifest_path = Path(args.repeat) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        report = stability_report(original, repeat, report_json, pilot.reference_rows(args.reference),
                                  manifest=manifest)
        inputs = [*an._run_inputs([args.original], "original"), *an._run_inputs([args.repeat], "repeat"),
                  *an._run_inputs(args.reference, "reference"), _entry(args.eligibility, "eligibility")]
        _finish(report, inputs, args.out, {"stability_instances": pd.DataFrame(report["instances"])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
