#!/usr/bin/env python3
"""Identify the policy behind the frozen baseline thresholds in cells.json.

Compares the stored `events` with the canonical eventizer for TR, coalescing and
suppression at each stored threshold. Writes a JSON identification record; no
reference result is modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.io.files import load_cells, write_json
from cooldown_semantics.io.frozen import STREAM_SPECS

PARAMS = ev.StageParams(2, 5, 2)
POLICIES = {
    "tr": ev.author_main_policy(10),
    "coalesce": ev.PolicySpec("coalesce_c", "coalesce", 10, 1, "comparison"),
    "suppression": ev.PolicySpec("whole_drop_c", "drop", 10, 1, "comparison"),
}


def as_lists(events):
    return [[int(a), int(b)] for a, b in events]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True,
                        help="directory containing the frozen score arrays")
    parser.add_argument("--cells", type=Path, required=True,
                        help="frozen baseline cells.json")
    parser.add_argument("--out", type=Path, required=True,
                        help="output JSON (e.g. <work>/results/calibration/baseline_policy_identification.json)")
    args = parser.parse_args()

    cells = load_cells(args.cells)
    records = []
    for cell in cells:
        stream = cell["stream"]
        dataset, kind, _, _ = STREAM_SPECS[stream]
        attack = np.load(args.arrays_dir / f"{dataset}_attack_{kind}.npy")
        tau = float(cell["threshold"])
        expected_events = as_lists(cell["events"])
        matches = {}
        for name, policy in POLICIES.items():
            events = ev.eventize(attack, tau, PARAMS, policy)["events"]
            matches[name] = as_lists(events) == expected_events
        records.append({
            "cell": cell["cell"],
            "stream": stream,
            "domain": cell["domain"],
            "budget": cell["budget"],
            "threshold": tau,
            "event_count": len(expected_events),
            "matches_attack_events": matches,
        })

    counts = Counter(
        name
        for rec in records
        for name, hit in rec["matches_attack_events"].items()
        if hit
    )
    result = {
        "interpretation": (
            "Each policy is compared to the stored attack-stream `events` at the "
            "stored threshold; counts are cells with an exact event-list match."
        ),
        "match_counts": dict(counts),
        "records": records,
    }
    write_json(args.out, result)
    print(json.dumps({"match_counts": dict(counts), "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
