
#!/usr/bin/env python3
"""Add native-sample workload metrics to crossed-detection and census records.

The score-index duty and longest-alarm fraction are paired with native-sample
versions computed by the canonical attack evaluator on the unperturbed alarms:
``attack_partition_duty`` and ``max_alarm_fraction``. No calibration, detection,
masking or vulnerability value is changed; this pass only adds fields. Outputs
are written to a separate directory and never overwrite the archived records.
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

from cooldown_semantics import eventizer as ev
from cooldown_semantics.evaluation.harness_metrics import evaluate_attack
from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS

D, G, M = 2, 5, 2
POLICIES = {
    "tr": lambda c: ev.author_main_policy(c),
    "coal": lambda c: ev.PolicySpec("coalesce_c", "coalesce", c, 1, "comparison"),
    "supp": lambda c: ev.PolicySpec("whole_drop_c", "drop", c, 1, "comparison"),
}


def stream_meta(cells):
    meta = {}
    for cell in cells:
        stream = cell["stream"]
        t_native = int(cell["T_native"])
        labels = np.zeros(t_native, dtype=bool)
        for episode in cell["episodes"]:
            labels[int(episode["start"]): int(episode["end"]) + 1] = True
        meta.setdefault(stream, {
            "T_native": t_native,
            "stride": int(cell["stride"]),
            "width": int(cell["width"]),
            "labels": labels,
        })
    return meta


def native_from_events(native, t_native):
    native = [(int(a), int(b)) for a, b in native]
    if not native:
        return 0.0, 0.0
    merged = []
    for a, b in sorted(native):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    covered = sum(b - a + 1 for a, b in merged)
    longest = max(b - a + 1 for a, b in native)
    return covered / t_native, longest / t_native


def annotate_crossed(path, out_path, arrays_dir, meta, c, errors):
    rows = list(csv.DictReader(path.open(newline="")))
    fields = list(rows[0].keys())
    for extra in ("attack_duty_score_index", "longest_alarm_fraction_score_index",
                  "attack_duty_native", "longest_alarm_fraction_native"):
        if extra not in fields:
            fields.append(extra)
    cache = {}
    for row in rows:
        stream = row["stream"]
        info = meta[stream]
        ds, kind, stride, width = STREAM_SPECS[stream]
        tau = float(row["threshold"])
        policy = POLICIES[row["policy"]](c)
        key = (stream, tau, row["policy"])
        if key not in cache:
            attack = np.load(arrays_dir / f"{ds}_attack_{kind}.npy")
            evn = evaluate_attack(attack, info["labels"], tau, ev.StageParams(D, G, M),
                                  policy, 1.0, info["stride"], info["width"])
            ind_duty, ind_long = native_from_events(evn["events_native"], info["T_native"])
            if abs(ind_duty - evn["attack_partition_duty"]) > 1e-12:
                errors.append(["native duty mismatch", c, stream, tau, row["policy"]])
            if abs(ind_long - evn["max_alarm_fraction"]) > 1e-12:
                errors.append(["native longest mismatch", c, stream, tau, row["policy"]])
            cache[key] = (evn["attack_partition_duty"], evn["max_alarm_fraction"])
        duty, longest = cache[key]
        row["attack_duty_score_index"] = row["attack_duty"]
        row["longest_alarm_fraction_score_index"] = row["longest_alarm_fraction"]
        row["attack_duty_native"] = repr(duty)
        row["longest_alarm_fraction_native"] = repr(longest)
        if info["stride"] == 1 and info["width"] == 1:
            if abs(duty - float(row["attack_duty"])) > 1e-12:
                errors.append(["pointwise native != score", c, stream, row["policy"]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def annotate_census(path, out_path, arrays_dir, meta, c, errors):
    doc = json.loads(path.read_text(encoding="utf-8"))
    for group in doc["results"]:
        stream = group["stream"]
        info = meta[stream]
        ds, kind, stride, width = STREAM_SPECS[stream]
        tau = float(group["threshold"])
        attack = np.load(arrays_dir / f"{ds}_attack_{kind}.npy")
        evn = evaluate_attack(attack, info["labels"], tau, ev.StageParams(D, G, M),
                              POLICIES["supp"](c), 1.0, info["stride"], info["width"])
        ind = native_from_events(evn["events_native"], info["T_native"])
        if abs(ind[0] - evn["attack_partition_duty"]) > 1e-12:
            errors.append(["census native duty mismatch", c, stream, tau])
        group["baseline_duty_score_index"] = group["baseline_duty"]
        group["baseline_longest_fraction_score_index"] = group["baseline_longest_fraction"]
        group["baseline_duty_native"] = evn["attack_partition_duty"]
        group["baseline_longest_fraction_native"] = evn["max_alarm_fraction"]
    doc.setdefault("field_units", {})
    doc["field_units"].update({
        "baseline_duty": "score-index coverage positions / T (alias of baseline_duty_score_index)",
        "baseline_longest_fraction": "score-index longest alarm / T (alias)",
        "baseline_duty_native": "native alarm samples / native attack partition length",
        "baseline_longest_fraction_native": "longest native alarm / native attack partition length",
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--crossed-c10", type=Path, required=True)
    parser.add_argument("--crossed-c6", type=Path, required=True)
    parser.add_argument("--census-c10", type=Path, required=True)
    parser.add_argument("--census-c6", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = stream_meta(load_cells(args.cells))
    errors = []
    annotate_crossed(args.crossed_c10, args.out_dir / "c10_crossed_detection.csv",
                     args.arrays_dir, meta, 10, errors)
    annotate_crossed(args.crossed_c6, args.out_dir / "c6_crossed_detection.csv",
                     args.arrays_dir, meta, 6, errors)
    annotate_census(args.census_c10, args.out_dir / "c10_suppression_census.json",
                    args.arrays_dir, meta, 10, errors)
    annotate_census(args.census_c6, args.out_dir / "c6_suppression_census.json",
                    args.arrays_dir, meta, 6, errors)
    units = {
        "attack_duty": "score-index coverage positions / T (alias, legacy name)",
        "longest_alarm_fraction": "score-index longest alarm / T (alias, legacy name)",
        "attack_duty_score_index": "score-index coverage positions / T",
        "longest_alarm_fraction_score_index": "score-index longest alarm / T",
        "attack_duty_native": "native alarm samples / native attack partition length (attack_partition_duty)",
        "longest_alarm_fraction_native": "longest native alarm / native attack partition length (max_alarm_fraction)",
        "attack_support_density": "attack support points / T (score-index)",
        "alarm_count": "number of emitted alarm intervals",
    }
    (args.out_dir / "field_units.json").write_text(
        json.dumps({"fields": units, "generated_by": "experiments/detection/add_native_workload_metrics.py"},
                   indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"errors": len(errors), "examples": errors[:5]}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
