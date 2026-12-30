#!/usr/bin/env python3
"""Cross-check the c = 10 suppression calibration against the canonical evaluator."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.calibration import selection
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal
from cooldown_semantics.io.frozen import STREAM_SPECS

PARAMS = ev.StageParams(2, 5, 2)
POLICY = ev.PolicySpec("whole_drop_c", "drop", 10, 1, "comparison")
GAMMA = 0.25
TOL = 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True,
                        help="c10_suppression_calibration.csv")
    parser.add_argument("--arrays-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.calibration.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    bad = []
    checked = 0
    for row in rows:
        stream = row["stream"]
        domain = row["domain"]
        dataset, kind, stride, width = STREAM_SPECS[stream]
        nominal = np.load(args.arrays_dir / f"{dataset}_nominal_{kind}.npy")
        candidates = (
            selection.exhaustive_candidates(nominal)
            if domain == "exhaustive"
            else selection.published_grid_candidates(nominal)
        )
        idx = int(row["selected_index"])
        tau = float(row["threshold"])
        if len(candidates) != int(row["candidate_count"]):
            bad.append((stream, domain, row["budget"], "candidate count"))
        if abs(float(candidates[idx]) - tau) > TOL:
            bad.append((stream, domain, row["budget"], "threshold/index"))
        evn = evaluate_nominal(nominal, tau, PARAMS, POLICY, 1.0, stride, width)
        if (evn["event_count"] != int(row["event_count"])
                or abs(evn["nominal_duty"] - float(row["nominal_duty"])) > TOL
                or abs(evn["event_rate_per_hour"] - float(row["event_rate_per_hour"])) > TOL):
            bad.append((stream, domain, row["budget"], "selected metrics", evn))
        if idx > 0:
            prev_tau = float(candidates[idx - 1])
            prev = evaluate_nominal(nominal, prev_tau, PARAMS, POLICY, 1.0, stride, width)
            if (prev["event_rate_per_hour"] <= float(row["budget"])
                    and prev["nominal_duty"] <= GAMMA):
                bad.append((stream, domain, row["budget"], "predecessor feasible", prev))
        checked += 1
    print(f"rows checked: {checked}, mismatches: {len(bad)}")
    for item in bad[:10]:
        print(item)
    print("CALIBRATION CROSS-CHECK:", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
