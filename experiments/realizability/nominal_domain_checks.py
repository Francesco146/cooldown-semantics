"""Section 6.2 verification: coalescing noncontiguous feasibility and suppression duty crossings.

Run from the extracted artifact root (or pass --artifact-root):
  python3 fdi_realizability/extended/procedures/section62.py \
      --frozen-dir <path-to-frozen-arrays>

The frozen arrays are not redistributed with the artifact. The procedure reads
only the nominal score arrays and the artifact's own calibration code; it
writes aggregate verification records, not raw data or channel-level values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as evmod
from cooldown_semantics.calibration import selection
from cooldown_semantics.calibration.sweep import sweep
from cooldown_semantics.io.frozen import STREAM_SPECS
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal

ARTIFACT_ROOT = ROOT
D, G, M, C = 2, 5, 2, 10
GAMMA = 0.25
BUDGETS = [0.1, 0.2, 0.5, 1.0]
STREAMS = {
    "swat_pointwise": ("swat", "pointwise", 1, 1),
    "swat_windowed": ("swat", "windowed", 8, 64),
    "swat_pca_spe_corr": ("swat", "pca_spe_corr", 1, 1),
    "wadi_pointwise": ("wadi", "pointwise", 1, 1),
    "wadi_windowed": ("wadi", "windowed", 8, 64),
    "wadi_pca_spe_corr": ("wadi", "pca_spe_corr", 1, 1),
}


def load_nominal(dataset, kind, frozen_dir):
    return np.load(frozen_dir / f"{dataset}_nominal_{kind}.npy")


def run(root: Path, frozen_dir: Path):
    def check_a():
        nominal = load_nominal("swat", "pca_spe_corr", frozen_dir)
        candidates = selection.exhaustive_candidates(nominal)
        metrics = sweep(nominal, candidates, D, G, M, C, 1, 1, kind="coalesce")
        result = {"stream": "swat_pca_spe_corr", "policy": "coalescing",
                  "domain": "exhaustive", "c": C, "candidates": len(candidates),
                  "budgets": {}}
        for B in BUDGETS:
            feasible = [i for i, m in enumerate(metrics)
                        if m["event_rate_per_hour"] <= B and m["nominal_duty"] <= GAMMA]
            event_only, duty_only, both = [], [], []
            for i, m in enumerate(metrics):
                rate_bad = m["event_rate_per_hour"] > B
                duty_bad = m["nominal_duty"] > GAMMA
                if rate_bad and not duty_bad:
                    event_only.append(i)
                elif duty_bad and not rate_bad:
                    duty_only.append(i)
                elif rate_bad and duty_bad:
                    both.append(i)
            intervening = []
            for a, b in zip(feasible, feasible[1:]):
                if b > a + 1:
                    ev = [j for j in event_only if a < j < b]
                    if ev:
                        intervening.append({
                            "left_index": a, "left_threshold": metrics[a]["threshold"],
                            "right_index": b, "right_threshold": metrics[b]["threshold"],
                            "event_budget_violations": len(ev),
                            "min_threshold": metrics[ev[0]]["threshold"],
                            "max_threshold": metrics[ev[-1]]["threshold"],
                        })
            result["budgets"][str(B)] = {
                "feasible_candidates": len(feasible),
                "event_budget_only_violations": len(event_only),
                "duty_cap_only_violations": len(duty_only),
                "both_violations": len(both),
                "consecutive_feasible_pairs_with_intervening_event_violation": len(intervening),
                "phenomenon_present": len(intervening) > 0,
                "examples": intervening[:3],
            }
        return result

    def check_b():
        result = {}
        for stream, (dataset, kind, stride, width) in STREAMS.items():
            nominal = load_nominal(dataset, kind, frozen_dir)
            candidates = selection.exhaustive_candidates(nominal)
            metrics = sweep(nominal, candidates, D, G, M, C, stride, width, kind="drop")
            upward, downward = [], []
            for i in range(len(metrics) - 1):
                d0, d1 = metrics[i]["nominal_duty"], metrics[i + 1]["nominal_duty"]
                if d0 <= GAMMA and d1 > GAMMA:
                    upward.append(i)
                elif d0 > GAMMA and d1 <= GAMMA:
                    downward.append(i)
            first = upward[0] if upward else None
            result[stream] = {
                "candidates": len(candidates),
                "upward_crossings": len(upward),
                "downward_transitions": len(downward),
                "first_upward": None if first is None else {
                    "index": first,
                    "threshold_low": metrics[first]["threshold"],
                    "threshold_high": metrics[first + 1]["threshold"],
                    "duty_low": metrics[first]["nominal_duty"],
                    "duty_high": metrics[first + 1]["nominal_duty"],
                },
                "exception_candidate": len(upward) == 0,
            }
        return result

    return {"check_a": check_a(), "check_b": check_b()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arrays-dir", type=Path, required=True,
                    help="directory containing the frozen nominal score arrays")
    ap.add_argument("--out", type=Path, required=True,
                    help="output JSON path (write outside results/ to keep reference evidence immutable)")
    args = ap.parse_args()
    frozen = args.arrays_dir.resolve()
    result = run(ROOT, frozen)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("CHECK A")
    for b, r in result["check_a"]["budgets"].items():
        print(" B", b, "feasible", r["feasible_candidates"],
              "event-only", r["event_budget_only_violations"],
              "duty-only", r["duty_cap_only_violations"],
              "intervening", r["consecutive_feasible_pairs_with_intervening_event_violation"],
              "present", r["phenomenon_present"])
    print("CHECK B")
    for s, r in result["check_b"].items():
        print(" ", s, "upward", r["upward_crossings"],
              "downward", r["downward_transitions"],
              "exception", r["exception_candidate"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
