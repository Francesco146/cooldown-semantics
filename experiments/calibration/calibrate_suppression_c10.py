#!/usr/bin/env python3
"""Independent whole-event-suppression calibration at c = 10 over all 48 settings.

The selected threshold is the first feasible candidate in the ascending candidate
order. The script records a SHA-256 digest of the feasibility vector for every
earlier candidate, so lowest-feasible selection is evidenced over the whole
prefix, not just the immediate predecessor.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.calibration import selection
from cooldown_semantics.calibration.sweep import select_lowest, sweep
from cooldown_semantics.io.files import load_cells, read_json
from cooldown_semantics.io.frozen import STREAM_SPECS

BUDGETS = [0.1, 0.2, 0.5, 1.0]
GAMMA = 0.25
D, G, M, C = 2, 5, 2, 10


def feasible(record, budget):
    return (
        record["event_rate_per_hour"] <= float(budget)
        and record["nominal_duty"] <= GAMMA
    )


def prefix_evidence(metrics, idx, budget):
    bits = [1 if feasible(m, budget) else 0 for m in metrics[:idx]]
    digest = hashlib.sha256(bytes(bits)).hexdigest()
    return {
        "earlier_count": idx,
        "earlier_all_infeasible": not any(bits),
        "infeasible_prefix_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--baseline-identification", type=Path, default=None,
                        help="output of identify_baseline_policy.py; default: repository reference")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ident_path = args.baseline_identification
    if ident_path is None:
        ident_path = ROOT / "results" / "calibration" / "baseline_policy_identification.json"
    ident = read_json(ident_path)
    if ident["match_counts"].get("tr") != 48:
        raise SystemExit("baseline identification is not the expected 48/48 TR match")
    cells = load_cells(args.cells)
    tr_threshold = {c["cell"]: c["threshold"] for c in cells}

    records = []
    started = time.time()
    for stream, (dataset, kind, stride, width) in STREAM_SPECS.items():
        nominal = np.load(args.arrays_dir / f"{dataset}_nominal_{kind}.npy")
        for domain in ("exhaustive", "published_grid"):
            t0 = time.perf_counter()
            candidates = (
                selection.exhaustive_candidates(nominal)
                if domain == "exhaustive"
                else selection.published_grid_candidates(nominal)
            )
            metrics = sweep(nominal, candidates, D, G, M, C, stride, width)
            selected = select_lowest(metrics, BUDGETS, GAMMA)
            elapsed = time.perf_counter() - t0
            print(f"{stream:22} {domain:15} candidates={len(candidates):6} seconds={elapsed:.2f}", flush=True)
            for budget in BUDGETS:
                cell = f"{stream}::{domain}::B={budget}"
                record = selected[float(budget)]
                if record is None:
                    records.append({
                        "stream": stream, "domain": domain, "budget": budget,
                        "candidate_count": len(candidates), "selected_index": None,
                        "threshold": None, "event_count": None,
                        "event_rate_per_hour": None, "nominal_duty": None,
                        "support_size": None, "nominal_length": len(nominal),
                        "support_density": None, "baseline_policy": "tr",
                        "tr_threshold": tr_threshold.get(cell),
                        "threshold_delta_vs_tr": None, "predecessor_infeasible": None,
                        "earlier_count": None, "earlier_all_infeasible": None,
                        "infeasible_prefix_sha256": None, "selected_feasible": False,
                    })
                    continue
                idx = record["candidate_index"]
                evidence = prefix_evidence(metrics, idx, budget)
                tau = record["threshold"]
                support = int(np.count_nonzero(nominal >= tau))
                base_tau = tr_threshold.get(cell)
                records.append({
                    "stream": stream, "domain": domain, "budget": budget,
                    "candidate_count": len(candidates), "selected_index": idx,
                    "threshold": tau, "event_count": record["event_count"],
                    "event_rate_per_hour": record["event_rate_per_hour"],
                    "nominal_duty": record["nominal_duty"],
                    "support_size": support, "nominal_length": len(nominal),
                    "support_density": support / len(nominal),
                    "baseline_policy": "tr", "tr_threshold": base_tau,
                    "threshold_delta_vs_tr": (None if base_tau is None else tau - base_tau),
                    "predecessor_infeasible": (
                        None if idx == 0 else not feasible(metrics[idx - 1], budget)
                    ),
                    "earlier_count": evidence["earlier_count"],
                    "earlier_all_infeasible": evidence["earlier_all_infeasible"],
                    "infeasible_prefix_sha256": evidence["infeasible_prefix_sha256"],
                    "selected_feasible": feasible(record, budget),
                })

    csv_path = args.out_dir / "c10_suppression_calibration.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_path = args.out_dir / "c10_suppression_calibration.json"
    json_path.write_text(json.dumps({
        "protocol": "configs/experiments/experimental_protocol_v1.md",
        "baseline_policy": "tr",
        "params": {"d": D, "g": G, "m": M, "c": C, "gamma": GAMMA, "budgets": BUDGETS},
        "records": records,
        "elapsed_seconds": round(time.time() - started, 2),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} and {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
