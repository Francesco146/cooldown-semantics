#!/usr/bin/env python3
"""Evaluate all available learned-detector score arrays with the published protocol.

Usage:
  python evaluate_all.py --scores-dir SCORES --cells CELLS.json \
      --out-csv results.csv --out-summary summary.json

SCORES holds {swat,wadi}_{AE,CNN}_{seed}.npz files produced by train_detectors.py.
For primary runs seed=2021; AE sensitivity runs seeds 2022, 2023 are included if present.
The CNN score offset is 201: score i is the error on native sample i+201.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.detectors import learned_masking as ml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()
    scores = Path(args.scores_dir)
    cells = json.loads(Path(args.cells).read_text())["cells"]
    episodes = {}
    for k in cells:
        episodes.setdefault(k["stream"].split("_")[0], [(e["start"], e["end"]) for e in k["episodes"]])

    rows = []
    summaries = {}
    for c in (10, 6):
        for det in ("AE", "CNN"):
            seeds = (2021, 2022, 2023) if det == "AE" else (2021,)
            for ds in ("swat", "wadi"):
                for seed in seeds:
                    f = scores / f"{ds}_{det}_{seed}.npz"
                    if not f.exists():
                        continue
                    z = np.load(f)
                    off = 0 if det == "AE" else 201
                    res = ml.run(f"{ds}_{det}", z["nominal"], z["attack"],
                                 [(a - off, b - off) for a, b in episodes[ds]], c)
                    key = f"{ds}_{det}_{seed}_c{c}"
                    summaries[key] = ml.summary(res)
                    for r in res:
                        q = {"detector": det, "dataset": ds, "seed": seed, "cooldown": c,
                             "domain": r["domain"], "budget": r["B"],
                             "feasible": all(p in r for p in ml.POL)}
                        for p in ml.POL:
                            if p not in r:
                                continue
                            v = r[p]
                            q[f"{p}_threshold"] = r["thr_" + p]
                            q[f"{p}_attack_duty"] = v["duty"]
                            q[f"{p}_alarms"] = v["alarms"]
                            q.update({f"{p}_detected_{u}": int(v["det"][u].sum())
                                      for u in ("overlap", "strict", "near")})
                            if "census" in v:
                                w = v["census"]
                                q[f"{p}_admissible"] = w["adm"]
                                q[f"{p}_vulnerable_overlap"] = int(w["vul"][:, 0].sum())
                                q[f"{p}_vulnerable_strict"] = int(w["vul"][:, 1].sum())
                                q[f"{p}_vulnerable_near"] = int(w["vul"][:, 2].sum())
                                q[f"{p}_vulnerable_ids_overlap"] = ";".join(
                                    str(i + 1) for i in np.flatnonzero(w["vul"][:, 0]))
                            if p == "tr":
                                q["tr_certified"] = int((v["cert"] & v["det"]["overlap"]).sum())
                        rows.append(q)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_csv} ({len(rows)} rows) and {args.out_summary} ({len(summaries)} runs)")


if __name__ == "__main__":
    main()
