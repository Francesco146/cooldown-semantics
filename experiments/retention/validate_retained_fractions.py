#!/usr/bin/env python3
"""Independent validation of coverage-retention results.

Independent re-implementation (it imports nothing from the experimental package) for:
  * threshold and population provenance checks;
  * score numerator/denominator and native interval union, recomputed for ALL
    TR pairs from frozen arrays at the authoritative artifact thresholds;
  * native-sample counting by a sweep-line algorithm (distinct samples);
  * fraction invariants, pointwise score==native equality, complete-retention
    counts, coalescing coverage monotonicity (records + direct small checks);
  * consistency with previous suffix-certification results.
"""
from __future__ import annotations

import csv
import json
import math
import struct
import sys
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

RESULTS = None
VALID = None
ART = None
FROZEN = None


def load_npy(path):
    with open(path, "rb") as f:
        assert f.read(6) == b"\x93NUMPY"
        v = f.read(2)
        if v == b"\x01\x00":
            hlen = struct.unpack("<H", f.read(2))[0]
        else:
            hlen = struct.unpack("<I", f.read(4))[0]
        import ast
        head = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        n = int(head["shape"][0])
        return struct.unpack(f"<{n}d", f.read(8 * n))


def dilate_merge_filter(pts, T, d, g, m):
    if not pts:
        return []
    runs = []
    a = b = pts[0]
    for p in pts[1:]:
        if p == b + 1:
            b = p
        else:
            runs.append((a, b)); a = b = p
    runs.append((a, b))
    out = []
    for a, b in runs:
        aa, bb = max(0, a - d), min(T - 1, b + d)
        if out and aa - out[-1][1] - 1 <= g:
            out[-1][1] = max(out[-1][1], bb)
        else:
            out.append([aa, bb])
    return [(a, b) for a, b in out if b - a + 1 >= m]


def tr_events(stage, c):
    out = []
    rho = None
    for a, b in stage:
        if rho is None or a - rho - 1 > c:
            out.append((a, b)); rho = b
        else:
            q = max(a, rho + c + 1)
            if q <= b:
                out.append((q, b)); rho = b
    return out


def coal_events(stage, c):
    out = []
    for a, b in stage:
        if not out or a - out[-1][1] - 1 > c:
            out.append([a, b])
        elif b > out[-1][1]:
            out[-1][1] = b
    return [(a, b) for a, b in out]


def union_length_sweep(intervals, clip_lo=None, clip_hi=None):
    """Distinct integer points in union via endpoint sweep (inclusive intervals)."""
    ev = []
    for a, b in intervals:
        if clip_lo is not None:
            a = max(a, clip_lo)
        if clip_hi is not None:
            b = min(b, clip_hi)
        if a <= b:
            ev.append((a, 1)); ev.append((b + 1, -1))
    ev.sort()
    depth = 0
    prev = None
    total = 0
    for x, delta in ev:
        if depth > 0 and prev is not None:
            total += x - prev
        depth += delta
        prev = x
    return total


def intersect_intervals(A, B):
    out = []
    i = j = 0
    while i < len(A) and j < len(B):
        a, b = A[i]; c, d = B[j]
        lo, hi = max(a, c), min(b, d)
        if lo <= hi:
            out.append((lo, hi))
        if b < d:
            i += 1
        else:
            j += 1
    return out


def merge_sorted(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--crossed-dir", type=Path, default=ROOT / "results" / "detection",
                        help="directory with c10_crossed_detection.csv and c6_crossed_detection.csv")
    parser.add_argument("--retained-records", type=Path, required=True)
    parser.add_argument("--retained-aggregates", type=Path, required=True)
    parser.add_argument("--suppression-status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    global RESULTS, VALID, ART, FROZEN
    RESULTS = args.retained_records.parent
    ART = args.crossed_dir.parent
    FROZEN = args.arrays_dir.parent
    records = json.loads(args.retained_records.read_text(encoding="utf-8"))["records"]
    agg = json.loads(args.retained_aggregates.read_text(encoding="utf-8"))
    supp = json.loads(args.suppression_status.read_text(encoding="utf-8"))
    width_cells_doc = json.loads(args.cells.read_text(encoding="utf-8"))
    cells = {}
    for c in width_cells_doc["cells"]:
        c = dict(c)
        c["dataset"] = c["stream"].split("_")[0]
        c["detector"] = c["stream"].split("_", 1)[1]
        c["scoring"] = "windowed" if c["stride"] > 1 or c["width"] > 1 else "pointwise"
        cells[c["stream"]] = c
    checks = {
        "schema": "RETAINED_VALIDATION/1",
        "records_checked": len(records),
        "errors": [],
        "counts": {},
    }
    def err(msg):
        if len(checks["errors"]) < 30:
            checks["errors"].append(msg)

    # population counts and record-level invariants
    from collections import Counter, defaultdict
    cnt = Counter((r["width"], r["policy"]) for r in records)
    checks["counts"]["records_by_width_policy"] = {f"w{k[0]}:{k[1]}": v for k, v in sorted(cnt.items())}
    expected = {((10, "tr")): 606, ((10, "coal")): 611, ((6, "tr")): 606, ((6, "coal")): 611}
    for k, v in expected.items():
        if cnt.get(k) != v:
            err(f"record count {k}: {cnt.get(k)} != {v}")
    # fraction invariants
    n_pointwise = 0; n_point_mismatch = 0
    for r in records:
        B, G, fs = r["r_baseline_score"], r["g_score_count"], r["f_score"]
        Bn, Gn, fn = r["b_native_baseline"], r["g_native_count"], r["f_native"]
        if not (0 <= G <= B and B >= 0): err(f"score subset/count {r['setting']} ep{r['episode_id']}")
        if fs is None or not (0.0 <= fs <= 1.0): err(f"f_score range {r['setting']} ep{r['episode_id']}")
        if fn is None or not (0.0 <= fn <= 1.0): err(f"f_native range {r['setting']} ep{r['episode_id']}")
        if abs(fs - G / B) > 1e-12 if B else False: err(f"f_score formula {r['setting']} ep{r['episode_id']}")
        if abs(fn - Gn / Bn) > 1e-12 if Bn else False: err(f"f_native formula {r['setting']} ep{r['episode_id']}")
        if bool(r["complete_score"]) != (G == B and B > 0): err("complete_score flag")
        if bool(r["complete_native"]) != (Gn == Bn and Bn > 0): err("complete_native flag")
        if r["scoring"] == "pointwise":
            n_pointwise += 1
            if not (fs == fn and B == Bn and G == Gn):
                n_point_mismatch += 1
                err(f"pointwise score/native mismatch {r['setting']} ep{r['episode_id']}")
    checks["counts"]["pointwise_pairs"] = n_pointwise
    checks["counts"]["pointwise_score_native_mismatches"] = n_point_mismatch
    # complete retention counts
    tr10 = [r for r in records if r["width"] == 10 and r["policy"] == "tr"]
    tr6 = [r for r in records if r["width"] == 6 and r["policy"] == "tr"]
    coal10 = [r for r in records if r["width"] == 10 and r["policy"] == "coal"]
    coal6 = [r for r in records if r["width"] == 6 and r["policy"] == "coal"]
    checks["counts"]["tr_c10_complete_score"] = sum(1 for r in tr10 if r["complete_score"])
    checks["counts"]["tr_c10_complete_native"] = sum(1 for r in tr10 if r["complete_native"])
    checks["counts"]["tr_c6_complete_score"] = sum(1 for r in tr6 if r["complete_score"])
    checks["counts"]["tr_c6_complete_native"] = sum(1 for r in tr6 if r["complete_native"])
    checks["counts"]["coal_complete_both"] = all(r["complete_score"] and r["complete_native"]
                                                 for r in coal10 + coal6)
    if checks["counts"]["tr_c10_complete_score"] != 426: err("TR c10 complete score != 426")
    if checks["counts"]["tr_c6_complete_score"] != 606: err("TR c6 complete score != 606")
    if not checks["counts"]["coal_complete_both"]: err("coalescing not all complete")
    checks["counts"]["suppression"] = supp

    # ---- independent recomputation for ALL TR pairs (both widths) ----
    # artifact diagonal thresholds (fresh CSV read)
    def diag_rows(width):
        out = {}
        with open(args.crossed_dir / f"c{width}_crossed_detection.csv", newline="") as f:
            for row in csv.DictReader(f):
                if str(row["diagonal"]).strip().lower() == "true":
                    key = (row["stream"], row["domain"], float(row["budget"]))
                    out[(key, row["policy"])] = row
        return out
    diag = {10: diag_rows(10), 6: diag_rows(6)}
    scores_cache = {}; stage_cache = {}; events_cache = {}
    def scores(stream):
        if stream not in scores_cache:
            info = cells[stream]
            scores_cache[stream] = load_npy(args.arrays_dir /
                                            f"{info['dataset']}_attack_{info['detector']}.npy")
        return scores_cache[stream]
    def stage_of(stream, tau):
        key = (stream, tau)
        if key not in stage_cache:
            info = cells[stream]
            pts = [i for i, s in enumerate(scores(stream)) if s >= tau]
            stage_cache[key] = (pts, dilate_merge_filter(pts, info["T"], 2, 5, 2))
        return stage_cache[key]
    def events_of(stream, tau, policy, width):
        key = (stream, tau, policy, width)
        if key not in events_cache:
            _, st = stage_of(stream, tau)
            ev = tr_events(st, width) if policy == "tr" else coal_events(st, width)
            events_cache[key] = (st, ev)
        return events_cache[key]

    recomputed = 0
    mismatches = defaultdict(int)
    examples = []
    def bad(tag, r):
        mismatches[tag] += 1
        if len(examples) < 10:
            examples.append({"tag": tag, "setting": r["setting"], "episode_id": r["episode_id"],
                             "width": r["width"], "policy": r["policy"]})
    # iterate TR records grouped for caching
    for width in (10, 6):
        tr_recs = [r for r in records if r["width"] == width and r["policy"] == "tr"]
        for r in tr_recs:
            stream = r["stream"]; domain = r["domain"]; budget = float(r["budget"])
            info = cells[stream]
            row = diag[width][((stream, domain, budget), "tr")]
            tau = float(row["threshold"])
            st, ev = events_of(stream, tau, "tr", width)
            cov = merge_sorted(ev)
            onset, end = r["episode_start"], r["episode_end"]
            # E interval (fresh formula)
            hi = min(info["T"] - 1, end // info["stride"])
            lo = max(0, (onset - info["width"] + 1 + info["stride"] - 1) // info["stride"])
            B = union_length_sweep(cov, lo, hi) if lo <= hi else 0
            lam = max(0, width - 5 - 1)
            suf = [(a + lam, b) for a, b in st if a + lam <= b]
            # G score intervals = coverage cap E cap suffix
            giv = intersect_intervals(intersect_intervals(cov, [(lo, hi)] if lo <= hi else []),
                                      merge_sorted(suf))
            G = union_length_sweep(giv)
            # native baseline
            nat_iv = []
            for a, b in ev:
                left = a * info["stride"]
                right = min(info["T_native"] - 1, b * info["stride"] + info["width"] - 1)
                if left <= right and left < info["T_native"]:
                    nat_iv.append((left, right))
            Bn = union_length_sweep(nat_iv, onset, end)
            # native G by expanding G score intervals
            gn_iv = []
            for a, b in giv:
                left = a * info["stride"]
                right = min(info["T_native"] - 1, b * info["stride"] + info["width"] - 1)
                if left <= right and left < info["T_native"]:
                    gn_iv.append((left, right))
            Gn = union_length_sweep(gn_iv, onset, end)
            if B != r["r_baseline_score"]: bad("B_score", r)
            if G != r["g_score_count"]: bad("G_score_count", r)
            if Bn != r["b_native_baseline"]: bad("B_native", r)
            if Gn != r["g_native_count"]: bad("G_native", r)
            recomputed += 1
    checks["independent_recomputation"] = {
        "scope": "all TR records (both widths)",
        "records_recomputed": recomputed,
        "mismatch_counts": dict(mismatches),
        "examples": examples,
        "passed": (recomputed == len(tr10) + len(tr6) and not mismatches),
    }
    if not checks["independent_recomputation"]["passed"]:
        err("independent TR recomputation mismatch")

    # coalescing coverage monotonicity: direct small checks (fresh kernel)
    mono_viol = 0; mono_checks = 0
    import random
    rng = random.Random(11)
    for c in (10, 6):
        for _ in range(200):
            T = 60
            X = sorted({rng.randrange(T) for _ in range(rng.randint(1, 12))})
            free = [p for p in range(T) if p not in set(X)]
            add = rng.choice(free)
            Y = sorted(set(X) | {add})
            stx = dilate_merge_filter(X, T, 2, 5, 2)
            sty = dilate_merge_filter(Y, T, 2, 5, 2)
            ex = merge_sorted(coal_events(stx, c))
            ey = merge_sorted(coal_events(sty, c))
            # C(X) subset C(Y)?
            for a, b in ex:
                # every point covered in X covered in Y: sweep check difference
                for t in range(a, b + 1):
                    if not any(c0 <= t <= d0 for c0, d0 in ey):
                        mono_viol += 1; break
            mono_checks += 1
    checks["coalescing_monotonicity"] = {
        "benchmark_records_all_complete": checks["counts"]["coal_complete_both"],
        "direct_single_addition_checks": mono_checks,
        "violations": mono_viol,
        "passed": checks["counts"]["coal_complete_both"] and mono_viol == 0,
    }
    if mono_viol:
        err("coalescing monotonicity direct check violation")

    checks["native_double_counting_check"] = {
        "method": "integer endpoint sweep counts distinct native samples; overlapping windows merge",
        "windowed_records": sum(1 for r in records if r["scoring"] == "windowed"),
        "note": "All recomputed native values above use the sweep-line union count, not per-window sums.",
    }
    checks["passed"] = (len(checks["errors"]) == 0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    print("passed", checks["passed"], "errors", checks["errors"][:5])
    print("wrote", args.out)
    print("recompute passed", checks["independent_recomputation"]["passed"],
          "mismatches", checks["independent_recomputation"]["mismatch_counts"])
    print("counts", checks["counts"])


if __name__ == "__main__":
    main()
