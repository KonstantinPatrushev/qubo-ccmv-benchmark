"""A quick qualitative check of the comparison of methods (RQ2) on any machine, without the data sets.

The first non-trivial test instances of the synthetic cells C1 (N = 100) and C2 (N = 200), in the order of their seeds,
are rebuilt from the seeds, and the three representatives of the paper (the open-source exact method, the QUBO pipeline
with swap-SA and local search) run on them from the common start with their tuned configurations, one seed each and a
short budget:

    python scripts/quick_check.py                        # 3 instances of C1 and 2 of C2, 10 s per run: under 2 minutes
    python scripts/quick_check.py --c1 10 --c2 10 --budget 60

Per run it prints the gap at the end of the budget, the time to the target (a gap of 1e-3) and PI+, the primal integral
after the common start; per instance the ratios of PI+ next to the archived ones (60 s, medians over the seeds, on the
server of the paper). Gaps are measured against the certified optimum recorded by the screening
(``configs/E2/pilot/eligibility_test.json``). The start must equal the archived one; times depend on the machine, so only
the pattern can agree: the exact method keeps the gap of the start for seconds, the other two leave it early, and the
QUBO pipeline is not always the faster of these two. Nothing is written: this is not a registered run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONFIG = ROOT / "configs" / "E2" / "bench_factor.yaml"
SCREENING = ROOT / "configs" / "E2" / "pilot" / "eligibility_test.json"
ARCHIVED = ROOT / "results" / "E2" / "analysis" / "h2_20261017" / "instances.csv"
TAU = 1e-3
SEED = 20000  # the first solver seed of the registered runs
METHODS = {"exact_rep": "exact", "qubo_rep": "QUBO pipeline", "ls": "local search"}


def screening_report() -> dict:
    return json.loads(SCREENING.read_text(encoding="utf-8"))


def instances(counts: dict[str, int]) -> list[dict]:
    """The first ``counts[cell]`` instances that the screening selected, with its record (start, certified optimum)."""
    report = screening_report()
    out = []
    for cell, count in counts.items():
        record = {i["unit"]: i for i in report["cells"][cell]["instances"]}
        out += [{"cell": cell, "n": report["cells"][cell]["n"], **record[unit]}
                for unit in report["cells"][cell]["selected"][:count]]
    return out


def run(counts: dict[str, int], budget_s: float) -> list[dict]:
    """One row per instance and method, instance by instance."""
    import yaml

    from cif.experiments import e2_benchmark
    from cif.metrics.anytime import primal_integral_after_start, time_to_target

    chosen = instances(counts)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["inputs"] = {k: str(ROOT / v) for k, v in cfg["inputs"].items()}
    params = cfg["params"]
    params.update(budget_s=budget_s, solver_seeds={"exact": [SEED], "heuristic": [SEED]},
                  methods={"source": "tuned", "roles": list(METHODS)},
                  instances=[{"cell": i["cell"], "family": "factor", "n": i["n"], "config_size": i["n"],
                              "seeds": [i["unit"]]} for i in chosen])
    record = {(i["cell"], i["unit"]): i for i in chosen}
    rows = []
    for cell in e2_benchmark.cells(cfg):
        r, ref = e2_benchmark.run_cell(cell, cfg), record[cell["cell"], cell["seed"]]
        start = (r["start_time_s"], r["start_f"])
        measure = {"f_ref": ref["f_best"], "s_ref": ref["s_start"], "budget_s": budget_s, "start": start}
        ttt = time_to_target(r["trajectory"], tau=TAU, **measure)
        rows.append({
            "cell": cell["cell"], "unit": cell["seed"], "instance": ref["instance_id"],
            "method": METHODS[cell["roles"][0]], "start_f": r["start_f"], "archived_start_f": ref["f_start"],
            "gap_start": (r["start_f"] - ref["f_best"]) / ref["s_start"],
            "gap_end": (r["f_at_budget"] - ref["f_best"]) / ref["s_start"],
            "ttt": ttt.time_s if ttt.reached else None,
            "pi_plus": primal_integral_after_start(r["trajectory"], **measure),
        })
    return rows


def _ratio(a: float, b: float) -> str:
    return f"{a / b:.3g}" if b > 0 else ("1" if a == 0 else "inf")


def render(rows: list[dict], budget_s: float) -> str:
    with ARCHIVED.open(encoding="utf-8") as f:
        archived = {(r["cell"], r["unit"]): r for r in csv.DictReader(f)}
    lines = [f"budget {budget_s:g} s per run, one seed; gaps against the certified optimum, target {TAU:g}", ""]
    by_instance: dict[tuple, dict] = {}
    for r in rows:
        by_instance.setdefault((r["cell"], r["unit"]), {})[r["method"]] = r
    ahead = {"new": 0, "archived": 0}
    for key, methods in by_instance.items():
        first = next(iter(methods.values()))
        same = abs(first["start_f"] - first["archived_start_f"]) <= 1e-7
        lines.append(f"{first['instance']} ({key[0]}): gap of the common start {first['gap_start']:.2e}, "
                     f"{'as archived' if same else 'NOT the archived start'}")
        for name, r in methods.items():
            reached = "not reached" if r["ttt"] is None else f"{r['ttt']:.2f} s"
            lines.append(f"  {name:<14} gap at the end {max(r['gap_end'], 0.0):.1e}   target {reached:<12} "
                         f"PI+ {r['pi_plus']:.2e}")
        qubo, exact, ls = (methods[m]["pi_plus"] for m in ("QUBO pipeline", "exact", "local search"))
        old = archived[key[0], str(key[1])]
        ahead["new"] += qubo < exact
        ahead["archived"] += float(old["r"]) < 1
        lines.append(f"  R = {_ratio(qubo, exact)} (archived {float(old['r']):.3g}), "
                     f"R_b = {_ratio(qubo, ls)} (archived {float(old['r_b']):.3g})")
    n = len(by_instance)
    reached = sum(m["local search"]["ttt"] is not None for m in by_instance.values())
    lines += ["", f"QUBO pipeline ahead of the exact method (R < 1) on {ahead['new']} of {n} instances "
                  f"(archived: {ahead['archived']}); local search reached the target on {reached} of {n}.",
              "Times depend on the machine; this is not a registered run."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--c1", type=int, default=3, help="instances of C1 (N = 100), default 3")
    parser.add_argument("--c2", type=int, default=2, help="instances of C2 (N = 200), default 2")
    parser.add_argument("--budget", type=float, default=10.0, help="seconds per run, default 10")
    args = parser.parse_args(argv)
    print(render(run({"C1": args.c1, "C2": args.c2}, args.budget), args.budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
