#!/usr/bin/env python3
"""Derive the retained-fraction summary and breakdown tables from aggregates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fmt(value, nd=6):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{nd}f}".rstrip("0").rstrip(".") if nd else str(value)
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregates", type=Path, required=True,
                        help="retained_aggregates.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    agg = json.loads(args.aggregates.read_text(encoding="utf-8"))
    rows = []
    for width in ("10", "6"):
        for policy in ("tr", "coal"):
            for metric in ("f_score", "f_native"):
                s = agg["overall"][width][policy][metric]
                rows.append({"width": width, "policy": policy, "metric": metric, **s})
        sup = agg["suppression"][width]
        rows.append({
            "width": width, "policy": "supp", "metric": "guaranteed_fraction",
            "n": 0, "min": None, "p5": None, "p25": None, "median": None,
            "p75": None, "p95": None, "max": None, "mean": None,
            "n_complete": 0, "fraction_complete": None,
            "note": (f"no established certificate; detected={sup['detected_overlap_pairs']}, "
                     f"vacuous full-support={sup['vacuous_full_support_pairs']}, "
                     f"perturbable={sup['perturbable_pairs']}"),
        })
    fields = ["width", "policy", "metric", "n", "min", "p5", "p25", "median", "p75",
              "p95", "max", "mean", "n_complete", "fraction_complete", "note"]
    with (args.out_dir / "table_retained_fraction_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            r.setdefault("note", "")
            writer.writerow({k: (fmt(v) if k != "note" else v) for k, v in r.items()})
    brows = []
    for width in ("10", "6"):
        for policy in ("tr", "coal"):
            for dim in ("dataset", "detector", "scoring"):
                block = agg["breakdowns"][width][policy][dim]
                for value, stats in block.items():
                    for metric in ("f_score", "f_native"):
                        s = stats[metric]
                        brows.append({"width": width, "policy": policy, "dimension": dim,
                                      "value": value, "metric": metric, **s})
    bfields = ["width", "policy", "dimension", "value", "metric", "n", "min", "p5",
               "p25", "median", "p75", "p95", "max", "mean", "n_complete", "fraction_complete"]
    with (args.out_dir / "table_retained_fraction_breakdowns.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=bfields)
        writer.writeheader()
        for r in brows:
            writer.writerow({k: (fmt(v) if k not in ("dimension", "value") else v)
                             for k, v in r.items()})
    print(f"wrote {args.out_dir / 'table_retained_fraction_summary.csv'} and breakdowns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
