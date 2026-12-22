"""scripts/quick_check.py: the quick qualitative check of RQ2 for a reader of the archive (no data sets, not a registered
run): the first non-trivial test instances rebuilt from their seeds, the three representatives with a short budget."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("quick_check", ROOT / "scripts" / "quick_check.py")
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)


def test_the_instances_are_the_first_selected_ones_in_the_order_of_their_seeds():
    # not a choice of favourable instances: the first seeds that the registered screening kept
    chosen = qc.instances({"C1": 3, "C2": 2})
    report = qc.screening_report()
    assert [i["unit"] for i in chosen if i["cell"] == "C1"] == report["cells"]["C1"]["selected"][:3]
    assert [i["unit"] for i in chosen if i["cell"] == "C2"] == report["cells"]["C2"]["selected"][:2]
    assert all(i["class"] == "nontrivial" and i["certificate"] == "full" for i in chosen)


@pytest.fixture(scope="module")
def rows():
    return qc.run({"C1": 1}, budget_s=1.0)


def test_every_representative_runs_and_the_instance_is_the_archived_one(rows):
    assert [r["method"] for r in rows] == ["exact", "QUBO pipeline", "local search"]
    for r in rows:
        assert r["start_f"] == pytest.approx(r["archived_start_f"], abs=1e-7)  # the same instance and the same start
        assert -1e-6 <= r["gap_end"] <= r["gap_start"] + 1e-12 and r["gap_start"] > 1e-3
        assert r["pi_plus"] >= 0.0


def test_the_report_sets_the_new_ratios_beside_the_archived_ones(rows):
    text = qc.render(rows, budget_s=1.0)
    assert "factor/100/2001" in text and "archived" in text
    assert "not a registered run" in text
