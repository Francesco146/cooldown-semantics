"""Three-policy crossed detection at c = 10.

Thresholds:
  * TR, coalescing and suppression: the common three-policy calibration at c = 10
    (`c10_common_three_policy_calibration.csv`, produced by
    `calibrate_three_policies_c6.py --c 10 --out-prefix c10_common`), one
    independently selected threshold per policy and setting.

For every setting, evaluate each of TR, coalescing and suppression at each of the
three selected thresholds (3x3). Episode detection uses the manuscript's overlap,
strict post-onset and near-onset (30 s) rules.

Historical records are compared separately from the workflow inputs and are never
threshold sources: the thresholds stored in `cells.json` are the frozen baseline
cells (the common recalibration changed some of them at machine precision), and the
matching table was computed at those earlier thresholds. Both comparisons are
recorded under `historical_comparison` and do not fail the run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as evmod
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal
from cooldown_semantics.io.files import load_cells

PARAMS = evmod.StageParams(2, 5, 2)
POLICIES = {
    "tr": evmod.author_main_policy(10),
    "coal": evmod.PolicySpec("coalesce_c", "coalesce", 10, 1, "comparison"),
    "supp": evmod.PolicySpec("whole_drop_c", "drop", 10, 1, "comparison"),
}
RULES = ("overlap", "strict", "near30")
BUDGETS = [0.1, 0.2, 0.5, 1.0]


def episodes_from_cell(cell):
    return [(int(e["start"]), int(e["end"])) for e in cell["episodes"]]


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


def as_ids(value):
    return {int(x) for x in value.split(";") if x}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--calibration", type=Path, required=True,
                        help="c10_common_three_policy_calibration.csv")
    parser.add_argument("--historical-matching-table", type=Path, default=None,
                        help="optional matching_cell_summary.csv, compared only as a "
                             "historical record")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    thresholds_by_key = {}
    for r in csv.DictReader(args.calibration.open(newline="")):
        key = (r["stream"], r["domain"], float(r["budget"]))
        thresholds_by_key.setdefault(key, {})[r["policy"]] = float(r["threshold"])
    cells = load_cells(args.cells)
    cell_by_key = {
        (c["stream"], c["domain"], float(c["budget"])): c for c in cells
    }

    # Verify the common calibration supplies one threshold per policy and setting.
    threshold_errors = []
    for key in cell_by_key:
        for policy_name in POLICIES:
            if policy_name not in thresholds_by_key.get(key, {}):
                threshold_errors.append((key, policy_name, "missing threshold"))
    historical = {
        "note": (
            "Historical records only: cells.json and matching_cell_summary.csv store the "
            "frozen baseline thresholds and the matching table computed at them. The "
            "current thresholds come from the common three-policy calibration, so small "
            "threshold differences here are expected and are not workflow errors."
        ),
        "cells_json_tr_threshold_differences": [],
        "matching_table_id_differences": [],
    }
    for key, cell in cell_by_key.items():
        tr_tau = thresholds_by_key.get(key, {}).get("tr")
        cell_tau = float(cell["threshold"])
        if tr_tau is not None and tr_tau != cell_tau:
            historical["cells_json_tr_threshold_differences"].append({
                "stream": key[0], "domain": key[1], "budget": key[2],
                "calibration_threshold": tr_tau,
                "cells_json_threshold": cell_tau,
                "relative_difference": abs(tr_tau - cell_tau) / abs(cell_tau),
            })

    expected = {}
    if args.historical_matching_table is not None:
        for r in csv.DictReader(args.historical_matching_table.open(newline="")):
            key = (r["stream"], r["domain"], float(r["budget"]))
            expected[(key, r["threshold_source"], r["policy"], r["rule"])] = as_ids(
                r["detected_ids"]
            )
    rows = []
    mismatches = []
    for key, cell in cell_by_key.items():
        stream, domain, budget = key
        dataset, kind = stream.split("_", 1)
        attack = np.load(args.arrays_dir / f"{dataset}_attack_{kind}.npy")
        nominal = np.load(args.arrays_dir / f"{dataset}_nominal_{kind}.npy")
        episodes = episodes_from_cell(cell)
        stride, width = int(cell["stride"]), int(cell["width"])
        T_native = int(cell["T_native"])
        thresholds = {
            "tr": thresholds_by_key.get(key, {}).get("tr"),
            "coal": thresholds_by_key.get(key, {}).get("coal"),
            "supp": thresholds_by_key.get(key, {}).get("supp"),
        }
        if any(tau is None for tau in thresholds.values()):
            continue
        for source, tau in thresholds.items():
            for policy_name, policy in POLICIES.items():
                ev = evmod.eventize(attack, tau, PARAMS, policy)
                native = evmod.expand_events(ev["events"], T_native, stride, width)
                detected = {rule: match_ids(native, episodes, rule) for rule in RULES}
                nominal_metric = evaluate_nominal(
                    nominal, tau, PARAMS, policy, 1.0, stride, width
                )
                support = int(np.count_nonzero(attack >= tau))
                coverage = sum(b - a + 1 for a, b in ev["events"])
                longest = max((b - a + 1 for a, b in ev["events"]), default=0)
                row = {
                    "stream": stream,
                    "domain": domain,
                    "budget": budget,
                    "threshold_source": source,
                    "policy": policy_name,
                    "threshold": tau,
                    "diagonal": source == policy_name,
                    "nominal_event_rate": nominal_metric["event_rate_per_hour"],
                    "nominal_duty": nominal_metric["nominal_duty"],
                    "nominal_feasible": (
                        nominal_metric["event_rate_per_hour"] <= budget
                        and nominal_metric["nominal_duty"] <= 0.25
                    ),
                    "attack_support_density": support / len(attack),
                    "alarm_count": len(ev["events"]),
                    "attack_duty": coverage / len(attack),
                    "longest_alarm_fraction": longest / len(attack),
                    "episode_count": len(episodes),
                }
                for rule in RULES:
                    ids = detected[rule]
                    row[f"detected_{rule}"] = len(ids)
                    row[f"detected_ids_{rule}"] = ";".join(str(i) for i in ids)
                rows.append(row)

                if (args.historical_matching_table is not None
                        and source in {"tr", "coal"} and policy_name in {"tr", "coal"}):
                    for rule in RULES:
                        want = expected.get((key, source, policy_name, rule))
                        got = set(detected[rule])
                        if want is None:
                            mismatches.append([list(key), source, policy_name, rule,
                                               "missing expected"])
                        elif got != want:
                            mismatches.append([list(key), source, policy_name, rule,
                                               sorted(got - want), sorted(want - got)])
    historical["matching_table_id_differences"] = mismatches

    pairwise = []
    lookup = {
        (r["stream"], r["domain"], float(r["budget"]), r["threshold_source"], r["policy"]): r
        for r in rows
    }
    for key in cell_by_key:
        for source in ("tr", "coal", "supp"):
            for a, b in (("tr", "coal"), ("tr", "supp"), ("coal", "supp")):
                ra = lookup[(key[0], key[1], key[2], source, a)]
                rb = lookup[(key[0], key[1], key[2], source, b)]
                for rule in RULES:
                    sa = as_ids(ra[f"detected_ids_{rule}"])
                    sb = as_ids(rb[f"detected_ids_{rule}"])
                    pairwise.append({
                        "stream": key[0], "domain": key[1], "budget": key[2],
                        "threshold_source": source, "policy_a": a, "policy_b": b,
                        "rule": rule,
                        "a_only_count": len(sa - sb),
                        "b_only_count": len(sb - sa),
                        "a_only_ids": ";".join(str(i) for i in sorted(sa - sb)),
                        "b_only_ids": ";".join(str(i) for i in sorted(sb - sa)),
                    })

    out_dir = args.out_dir
    with (out_dir / "c10_crossed_detection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "c10_pairwise_policy_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairwise[0]))
        writer.writeheader()
        writer.writerows(pairwise)
    (out_dir / "c10_crossed_detection.json").write_text(json.dumps({
        "rows": rows,
        "calibration": str(args.calibration),
        "threshold_errors": threshold_errors,
        "historical_comparison": historical,
        "pairwise_rows": len(pairwise),
    }, indent=2))
    print(json.dumps({
        "settings": len(cell_by_key),
        "rows": len(rows),
        "threshold_errors": len(threshold_errors),
        "historical_cells_threshold_differences": len(
            historical["cells_json_tr_threshold_differences"]
        ),
        "historical_matching_id_differences": len(
            historical["matching_table_id_differences"]
        ),
        "pairwise_rows": len(pairwise),
    }, indent=2))


if __name__ == "__main__":
    main()
