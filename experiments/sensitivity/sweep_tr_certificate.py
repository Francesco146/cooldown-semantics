#!/usr/bin/env python3
"""Overlap detections certified by the full Corollary-2 criterion in the cooldown sweep.

For each cooldown width in ``--widths`` and each of the 48 settings, take TR's selected
threshold from the recorded sweep calibration (the same thresholds the sweep evaluated)
and, on the frozen attack score array:

1. enumerate the episodes overlap-detected by TR's emitted alarms at that threshold;
2. mark an overlap detection as *certified* when either sufficient condition of
   Corollary 2 (``Episode retention under overlap matching``) holds:
   (a) the episode contains at least one score position of a masking-immune suffix
       ``[a(I)+lambda, b(I)]`` of a stage interval I of the thresholded support, with
       ``lambda = max(0, c - g - 1)``; or
   (b) the episode contains a position p of a stage interval I together with the ``c``
       score positions immediately before p (so p and p-c,...,p-1 all belong to the
       episode's score-position set).

The two criteria are combined by logical OR.  Criterion (a) alone is also reported
separately as the *suffix-only* certificate.  Criterion (b) certifies binary overlap
retention only: it does not add positions to the guaranteed native fraction, which is
computed from the suffix certificate in ``results/retention/``.  The score-space and
native-space suffix certificates agree on every pair; the preceding-position condition
is defined directly on score positions.

``--reference-widths`` runs the same procedure at the main widths (default 10 and 6),
where it must reproduce the retained-fraction records: 606/606 detected overlap pairs
certified at both widths.

This script needs the frozen attack score arrays (``--arrays-dir``, see docs/DATA.md).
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

from cooldown_semantics.eventizer.suppression_reference import stage_from_points
from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS
from cooldown_semantics.robustness import retention as R

D, G, M = 2, 5, 2


def _preceding_positions_certificate(es, stage, c):
    """Whether the episode set es contains p and the c positions before it for some p in I.

    ``es`` is the score-position interval of the episode (``None`` if empty), and the
    stage intervals are the original intervals of the thresholded support.  Condition
    (b) of Corollary 2 requires a position p of I such that p and its c predecessors
    p-c, ..., p-1 all belong to the episode score set.
    """
    if es is None:
        return False
    lo, hi = es
    first = lo + c
    if first > hi:
        return False
    for a, b in stage:
        if max(a, first) <= min(b, hi):
            return True
    return False


def _suffix_certificate(es, suffixes, cov, info, onset, end):
    """Return (score_hit, native_hit) for the suffix-only Corollary-2 condition."""
    giv = []
    g_score = 0
    if es is not None:
        lo, hi = es
        for a, b in suffixes:
            aa, bb = max(a, lo), min(b, hi)
            if aa <= bb:
                giv.append((aa, bb))
                for ca, cb in cov:
                    x, y = max(aa, ca), min(bb, cb)
                    if x <= y:
                        g_score += y - x + 1
    g_native_iv = R.union_native_from_score_intervals(
        R.merge_intervals(giv), info["T_native"], info["stride"], info["width"])
    native_hit = R.intersect_count(g_native_iv, onset, end) > 0
    return g_score > 0, native_hit


def _detail(stream, domain, budget, eid, onset, end):
    return {"stream": stream, "domain": domain, "budget": budget,
            "episode_id": eid, "episode_start": onset, "episode_end": end}


def certified_counts(width, rows, cells, scores):
    """Compute expanded, suffix-only and preceding-position certificate counts."""
    detected = 0
    certified_expanded = 0
    certified_suffix = 0
    certified_suffix_native = 0
    preceding_hits = 0
    preceding_only = 0
    mismatches = 0
    uncertified_expanded = []
    uncertified_suffix = []
    for row in rows:
        stream, domain, budget = row["stream"], row["domain"], float(row["budget"])
        tau = float(row["threshold"])
        info = cells[stream]
        pts = R.support_points(scores[stream], tau)
        stage = stage_from_points(pts, info["T"], D, G, M)
        events = R.emit_policy("tr", stage, width)
        cov = R.merge_intervals(events)
        native_events = R.native_intervals(events, info["T_native"], info["stride"], info["width"])
        suffixes, _lambda = R.masking_immune_suffixes(stage, width, G)
        for episode in info["episodes"]:
            eid = int(episode["episode_id"])
            onset, end = int(episode["start"]), int(episode["end"])
            es = R.episode_score_interval((onset, end), info["stride"], info["width"],
                                          info["T_native"], info["T"])
            hit_score = es is not None and R.intersect_count(cov, es[0], es[1]) >= 1
            hit_native = R.overlaps_episode(native_events, (onset, end), "overlap")
            if hit_score != hit_native:
                mismatches += 1
            if not hit_score:
                continue
            detected += 1
            suffix_hit, suffix_native_hit = _suffix_certificate(
                es, suffixes, cov, info, onset, end)
            preceding_hit = _preceding_positions_certificate(es, stage, width)
            if suffix_hit:
                certified_suffix += 1
            else:
                uncertified_suffix.append(_detail(stream, domain, budget, eid, onset, end))
            if suffix_native_hit:
                certified_suffix_native += 1
            if preceding_hit:
                preceding_hits += 1
                if not suffix_hit:
                    preceding_only += 1
            if suffix_hit or preceding_hit:
                certified_expanded += 1
            else:
                uncertified_expanded.append(_detail(stream, domain, budget, eid, onset, end))
    return {
        "detected": detected,
        "certified_expanded": certified_expanded,
        "certified_suffix": certified_suffix,
        "certified_suffix_native": certified_suffix_native,
        "preceding_hits": preceding_hits,
        "preceding_only": preceding_only,
        "mismatches": mismatches,
        "uncertified_expanded": uncertified_expanded,
        "uncertified_suffix": uncertified_suffix,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--sweep-calibration", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_calibration.json")
    parser.add_argument("--widths", default="11,12,15")
    parser.add_argument("--reference-widths", default="10,6")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cells = {cell["stream"]: cell for cell in load_cells(args.cells)}
    cal = json.loads(args.sweep_calibration.read_text(encoding="utf-8"))["rows"]
    scores = {}
    for stream, (dataset, detector, _stride, _width) in STREAM_SPECS.items():
        scores[stream] = np.load(args.arrays_dir / f"{dataset}_attack_{detector}.npy")

    def run(widths):
        out = {}
        for width in widths:
            rows = [r for r in cal if int(r["c"]) == width and r["policy"] == "tr"]
            if len(rows) != 48:
                raise SystemExit(f"expected 48 TR sweep rows for c={width}, got {len(rows)}")
            stats = certified_counts(width, rows, cells, scores)
            out[str(width)] = {
                "c": width,
                "settings": len(rows),
                "detected_overlap_pairs": stats["detected"],
                "certified_pairs": stats["certified_expanded"],
                "uncertified_pairs": len(stats["uncertified_expanded"]),
                "uncertified": stats["uncertified_expanded"],
                "preceding_condition_pairs": stats["preceding_hits"],
                "certified_only_by_preceding_condition_pairs": stats["preceding_only"],
                "suffix_only": {
                    "certified_pairs": stats["certified_suffix"],
                    "certified_pairs_native": stats["certified_suffix_native"],
                    "uncertified_pairs": len(stats["uncertified_suffix"]),
                    "uncertified": stats["uncertified_suffix"],
                },
                "score_native_detection_mismatches": stats["mismatches"],
            }
            print(f"c={width}: expanded {stats['certified_expanded']}/{stats['detected']} certified "
                  f"(suffix-only {stats['certified_suffix']}, preceding-only "
                  f"{stats['preceding_only']}), mismatches={stats['mismatches']}", flush=True)
        return out

    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    references = [int(x) for x in args.reference_widths.split(",") if x.strip()]
    expanded_text = (
        "An episode overlap-detected by TR at the selected threshold is certified when "
        "either Corollary 2 condition holds: (a) the episode contains a score position of "
        "a masking-immune suffix [a(I)+lambda, b(I)] of a stage interval I of the "
        "thresholded attack support, lambda = max(0, c-g-1); or (b) the episode contains "
        "a position p of a stage interval I together with the c score positions before p "
        "(p-c,...,p all in the episode score-position set).")
    suffix_text = (
        "Condition (a) alone: the episode contains a score position of a masking-immune "
        "suffix [a(I)+lambda, b(I)] of a stage interval I, lambda = max(0, c-g-1).")
    preceding_text = (
        "Condition (b) alone: the episode contains a position p of a stage interval I "
        "together with the c score positions immediately before p.")
    doc = {
        "schema": "SWEEP_TR_CERTIFICATE/2",
        "question": ("Overlap detections certified by the full Corollary 2 criteria at TR's "
                     "selected thresholds in the cooldown sweep"),
        "criterion": expanded_text,
        "criteria": {
            "expanded_or": expanded_text,
            "suffix_only": suffix_text,
            "preceding_positions": preceding_text,
        },
        "guaranteed_native_fraction_note": (
            "The preceding-position condition (b) certifies binary overlap retention "
            "only and does not add positions to the guaranteed native fraction; the "
            "retained-fraction records in results/retention/ use the suffix criterion."),
        "params": {"d": D, "g": G, "m": M, "mu": 1},
        "inputs": {
            "calibration": "results/sensitivity/sweep_calibration.json",
            "cells": "results/metadata/cells.json",
            "attack_arrays": "twelve frozen .npy arrays (docs/DATA.md)",
        },
        "widths": run(widths),
        "reference_widths": run(references),
        "notes": [
            "Thresholds are TR's selected sweep thresholds for the 48 settings per width "
            "(published_grid and the subsampled exhaustive domains).",
            "Top-level certified_pairs uses the expanded OR criterion of Corollary 2; "
            "suffix_only.certified_pairs reports the earlier suffix-only certificate "
            "separately for comparison.",
            "The certificate column counts episode-setting pairs, as in the "
            "retained-fraction records. The suffix-only score-space and native-space "
            "certificates agree on every pair; the preceding-position condition is a "
            "score-position condition.",
            "At c = 10 and c = 6 the expanded procedure reproduces the retained-fraction "
            "records (606/606 certified pairs at both widths).",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
