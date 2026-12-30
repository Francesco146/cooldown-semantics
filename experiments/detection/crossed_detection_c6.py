"""c = 6 three-policy crossed-threshold evaluation.

Each policy is evaluated at its own selected c = 6 threshold (the diagonal) and
at the other two policies' selected c = 6 thresholds. 48 settings x 3 policies x
3 threshold sources = 432 logical evaluations. No c = 10 threshold is used.

Episode detection uses the manuscript's overlap, strict post-onset and near-onset
(30 s) rules on the native expansion of the emitted alarms. Workload metrics and
nominal feasibility are recorded for the evaluated policy at the evaluated
threshold, without recalibrating it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as evmod
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal
from cooldown_semantics.io.files import load_cells

D, G, M, C = 2, 5, 2, 6
GAMMA = 0.25
BUDGETS = [0.1, 0.2, 0.5, 1.0]
RULES = ("overlap", "strict", "near30")
POLICIES = {
    "tr": evmod.author_main_policy(C),
    "coal": evmod.PolicySpec("coalesce_c", "coalesce", C, 1, "comparison"),
    "supp": evmod.PolicySpec("whole_drop_c", "drop", C, 1, "comparison"),
}


def match_ids(native_events, episodes, rule):
    ids = []
    for idx, (a, b) in enumerate(episodes, 1):
        if rule == "overlap":
            hit = any(l <= b and r >= a for l, r in native_events)
        elif rule == "strict":
            hit = any(l <= b and r >= a and l >= a for l, r in native_events)
        elif rule == "near30":
            hit = any(l <= b and r >= a - 30 for l, r in native_events)
        else:
            raise ValueError(rule)
        if hit:
            ids.append(idx)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--calibration", type=Path, required=True,
                        help="c6_three_policy_calibration.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    calib = list(csv.DictReader(args.calibration.open(newline="")))
    tau = {(r["stream"], r["domain"], float(r["budget"]), r["policy"]): float(r["threshold"])
           for r in calib}
    cells = load_cells(args.cells)
    cell_by_key = {(c["stream"], c["domain"], float(c["budget"])): c for c in cells}

    settings = sorted({(r["stream"], r["domain"], float(r["budget"])) for r in calib})
    rows = []
    for key in settings:
        stream, domain, budget = key
        cell = cell_by_key[key]
        dataset, kind = stream.split("_", 1)
        attack = np.load(args.arrays_dir / f"{dataset}_attack_{kind}.npy")
        nominal = np.load(args.arrays_dir / f"{dataset}_nominal_{kind}.npy")
        T = len(attack)
        T_native = int(cell["T_native"])
        stride, width = int(cell["stride"]), int(cell["width"])
        episodes = [(int(e["start"]), int(e["end"])) for e in cell["episodes"]]
        thresholds = {name: tau[(stream, domain, budget, name)] for name in POLICIES}
        for source, source_tau in thresholds.items():
            for name, policy in POLICIES.items():
                ev = evmod.eventize(attack, source_tau, evmod.StageParams(D, G, M), policy)
                native = evmod.expand_events(ev["events"], T_native, stride, width)
                detected = {rule: match_ids(native, episodes, rule) for rule in RULES}
                nominal_metric = evaluate_nominal(
                    nominal, source_tau, evmod.StageParams(D, G, M), policy, 1.0, stride, width
                )
                support = int(np.count_nonzero(attack >= source_tau))
                coverage = sum(b - a + 1 for a, b in ev["events"])
                longest = max((b - a + 1 for a, b in ev["events"]), default=0)
                rows.append({
                    "stream": stream, "domain": domain, "budget": budget,
                    "threshold_source": source, "policy": name,
                    "threshold": source_tau,
                    "diagonal": source == name,
                    "nominal_event_rate": nominal_metric["event_rate_per_hour"],
                    "nominal_duty": nominal_metric["nominal_duty"],
                    "nominal_feasible": (
                        nominal_metric["event_rate_per_hour"] <= budget
                        and nominal_metric["nominal_duty"] <= GAMMA
                    ),
                    "attack_support_density": support / T,
                    "alarm_count": len(ev["events"]),
                    "attack_duty": coverage / T,
                    "longest_alarm_fraction": longest / T,
                    "episode_count": len(episodes),
                    **{f"detected_{rule}": len(detected[rule]) for rule in RULES},
                    **{f"detected_ids_{rule}": ";".join(str(i) for i in detected[rule])
                       for rule in RULES},
                })

    out_dir = args.out_dir
    csv_path = out_dir / "c6_crossed_detection.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / "c6_crossed_detection.json"
    json_path.write_text(json.dumps({
        "params": {"d": D, "g": G, "m": M, "c": C, "gamma": GAMMA, "budgets": BUDGETS},
        "settings": len(settings),
        "rows": len(rows),
        "records": rows,
    }, indent=2))
    print(json.dumps({"settings": len(settings), "rows": len(rows)}, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
