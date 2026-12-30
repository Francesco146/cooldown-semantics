#!/usr/bin/env python3
"""Verify the recorded sweep TR certificate against the frozen inputs.

Recomputes the expanded Corollary 2 counts (masking-immune suffix OR
preceding-``c``-position condition) and the separately reported suffix-only counts
from the sweep calibration, metadata cells, and the twelve frozen attack score
arrays, then compares every recorded count with ``results/sensitivity/
sweep_tr_certificate.json``.  This is a reproducibility check; it does not
recalibrate thresholds or run new experiments.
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
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS
from sweep_tr_certificate import certified_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--certificate", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_tr_certificate.json")
    parser.add_argument("--cells", type=Path,
                        default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--sweep-calibration", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_calibration.json")
    args = parser.parse_args()

    certificate = json.loads(args.certificate.read_text(encoding="utf-8"))
    cells = {cell["stream"]: cell for cell in load_cells(args.cells)}
    calibration = json.loads(args.sweep_calibration.read_text(encoding="utf-8"))["rows"]
    scores = {
        stream: np.load(args.arrays_dir / f"{dataset}_attack_{detector}.npy")
        for stream, (dataset, detector, _stride, _width) in STREAM_SPECS.items()
    }

    failures = []
    checked = 0
    for section in ("widths", "reference_widths"):
        for width_key, recorded in certificate.get(section, {}).items():
            width = int(width_key)
            rows = [r for r in calibration
                    if int(r["c"]) == width and r["policy"] == "tr"]
            if len(rows) != 48:
                failures.append(f"{section} c={width}: expected 48 TR rows, got {len(rows)}")
                continue
            stats = certified_counts(width, rows, cells, scores)
            expected = {
                "detected_overlap_pairs": stats["detected"],
                "certified_pairs": stats["certified_expanded"],
                "uncertified_pairs": len(stats["uncertified_expanded"]),
                "preceding_condition_pairs": stats["preceding_hits"],
                "certified_only_by_preceding_condition_pairs": stats["preceding_only"],
                "score_native_detection_mismatches": stats["mismatches"],
                "suffix_only.certified_pairs": stats["certified_suffix"],
                "suffix_only.certified_pairs_native": stats["certified_suffix_native"],
                "suffix_only.uncertified_pairs": len(stats["uncertified_suffix"]),
            }
            for path, want in expected.items():
                node = recorded
                for part in path.split("."):
                    node = node.get(part) if isinstance(node, dict) else None
                if node != want:
                    failures.append(f"{section} c={width} {path}: recorded {node!r} != recomputed {want!r}")
                checked += 1
            if recorded.get("uncertified_pairs") != len(stats["uncertified_expanded"]):
                failures.append(f"{section} c={width}: uncertified list mismatch")
            if recorded.get("suffix_only", {}).get("uncertified") != stats["uncertified_suffix"]:
                failures.append(f"{section} c={width}: suffix-only uncertified list mismatch")
            print(f"{section} c={width}: recorded {recorded.get('certified_pairs')}/"
                  f"{recorded.get('detected_overlap_pairs')} (expanded), "
                  f"suffix-only {recorded.get('suffix_only', {}).get('certified_pairs')}", flush=True)

    if failures:
        print("SWEEP TR CERTIFICATE VERIFY: FAIL")
        for failure in failures:
            print("  -", failure)
        return 1
    print(f"SWEEP TR CERTIFICATE VERIFY: PASS ({checked} recorded counts checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
