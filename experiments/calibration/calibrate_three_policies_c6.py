#!/usr/bin/env python3
"""Three-policy calibration at c = 6 (or a specified cooldown width).

Calibrates TR, coalescing and whole-event suppression independently on the full
candidate domains with first-feasible selection and re-derives each selection with
the canonical nominal evaluator.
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
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal
from cooldown_semantics.io.frozen import STREAM_SPECS

D, G, M = 2, 5, 2
GAMMA = 0.25
BUDGETS = [0.1, 0.2, 0.5, 1.0]
KINDS = {"tr": "truncate", "coal": "coalesce", "supp": "drop"}


def policy_for(name, c):
    if name == "tr":
        return ev.author_main_policy(c)
    if name == "coal":
        return ev.PolicySpec("coalesce_c", "coalesce", c, 1, "comparison")
    return ev.PolicySpec("whole_drop_c", "drop", c, 1, "comparison")


def feasible(record, budget):
    return (record["event_rate_per_hour"] <= float(budget)
            and record["nominal_duty"] <= GAMMA)


def prefix_evidence(metrics, idx, budget):
    bits = [1 if feasible(m, budget) else 0 for m in metrics[:idx]]
    return {
        "earlier_count": idx,
        "earlier_all_infeasible": not any(bits),
        "infeasible_prefix_sha256": hashlib.sha256(bytes(bits)).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--c", type=int, default=6)
    parser.add_argument("--out-prefix", default=None)
    args = parser.parse_args()
    c = args.c
    prefix = args.out_prefix or f"c{c}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    errors = []
    started = time.time()
    for stream, (dataset, kind, stride, width) in STREAM_SPECS.items():
        nominal = np.load(args.arrays_dir / f"{dataset}_nominal_{kind}.npy")
        for domain in ("exhaustive", "published_grid"):
            candidates = (
                selection.exhaustive_candidates(nominal)
                if domain == "exhaustive"
                else selection.published_grid_candidates(nominal)
            )
            for name in ("tr", "coal", "supp"):
                policy = policy_for(name, c)
                t0 = time.perf_counter()
                metrics = sweep(nominal, candidates, D, G, M, c, stride, width, kind=KINDS[name])
                selected = select_lowest(metrics, BUDGETS, GAMMA)
                elapsed = time.perf_counter() - t0
                print(f"{stream:20} {domain:15} {name:5} candidates={len(candidates):6} seconds={elapsed:.2f}", flush=True)
                for budget in BUDGETS:
                    record = selected[float(budget)]
                    if record is None:
                        records.append({
                            "stream": stream, "domain": domain, "budget": budget,
                            "policy": name, "c": c, "candidate_count": len(candidates),
                            "selected_index": None, "threshold": None, "event_count": None,
                            "event_rate_per_hour": None, "nominal_duty": None,
                            "support_size": None, "support_density": None,
                            "selected_feasible": False, "earlier_all_infeasible": None,
                            "infeasible_prefix_sha256": None, "harness_checked": False,
                        })
                        errors.append([stream, domain, name, budget, "no feasible candidate"])
                        continue
                    idx = record["candidate_index"]
                    tau = float(record["threshold"])
                    evidence = prefix_evidence(metrics, idx, budget)
                    nominal_eval = evaluate_nominal(
                        nominal, tau, ev.StageParams(D, G, M), policy, 1.0, stride, width
                    )
                    harness_ok = (
                        len(nominal_eval["events_native"]) == record["event_count"]
                        and abs(nominal_eval["nominal_duty"] - record["nominal_duty"]) <= 1e-12
                    )
                    if not harness_ok:
                        errors.append([stream, domain, name, budget, "harness mismatch"])
                    support = int(np.count_nonzero(nominal >= tau))
                    records.append({
                        "stream": stream, "domain": domain, "budget": budget,
                        "policy": name, "c": c, "candidate_count": len(candidates),
                        "selected_index": idx, "threshold": tau,
                        "event_count": record["event_count"],
                        "event_rate_per_hour": record["event_rate_per_hour"],
                        "nominal_duty": record["nominal_duty"],
                        "support_size": support, "support_density": support / len(nominal),
                        "selected_feasible": feasible(record, budget),
                        "earlier_all_infeasible": evidence["earlier_all_infeasible"],
                        "infeasible_prefix_sha256": evidence["infeasible_prefix_sha256"],
                        "harness_checked": harness_ok,
                    })

    csv_path = args.out_dir / f"{prefix}_three_policy_calibration.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_path = args.out_dir / f"{prefix}_three_policy_calibration.json"
    json_path.write_text(json.dumps({
        "protocol": "configs/experiments/experimental_protocol_v1.md",
        "params": {"d": D, "g": G, "m": M, "c": c, "gamma": GAMMA, "budgets": BUDGETS},
        "settings": len(records), "errors": errors, "records": records,
        "elapsed_seconds": round(time.time() - started, 2),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"settings": len(records), "errors": len(errors),
                      "elapsed_seconds": round(time.time() - started, 2)}, indent=2))
    for item in errors[:10]:
        print(" ", item)
    print(f"wrote {csv_path} and {json_path}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
