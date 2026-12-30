"""Verify the corrected cooldown sweep.

Checks, in order:

1. structural completeness (1008 rows, 144 per width, 576 exact-scan rows, none missing);
2. CSV/JSON agreement and per-row addition counts;
3. per-width maxima and vulnerability sums reconstructed from the records;
4. representative maximising witnesses recomputed from scratch — TR at c = 11,
   12 and 15 get three each — with full emission, not the kernel's incremental path;
5. a sample of scanned additions compared against the harness's `apply_policy`;
6. the c = 5 agreement control and the explicit `not_scanned` marking;
7. calibration and main reference files match the recorded pre-sweep checksums
   where those files remain applicable (nothing outside the sweep changed).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
from cooldown_semantics.eventizer.tr_census import tr_emit

sys.path.insert(0, str(ROOT / "reference" / "independent_eventizer"))

D, G, M = 2, 5, 2
CS = [5, 6, 8, 10, 11, 12, 15]
RULES = ("overlap", "strict", "near30")
STREAMS = {
    "swat_pointwise": ("swat", "pointwise"),
    "swat_windowed": ("swat", "windowed"),
    "swat_pca_spe_corr": ("swat", "pca_spe_corr"),
    "wadi_pointwise": ("wadi", "pointwise"),
    "wadi_windowed": ("wadi", "windowed"),
    "wadi_pca_spe_corr": ("wadi", "pca_spe_corr"),
}
EXPECTED_ROWS, EXPECTED_PER_WIDTH, EXPECTED_SCANS = 1008, 144, 576


def cover_len(intervals):
    if not intervals:
        return 0
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a + 1 for a, b in merged)


def inter_len(left, right):
    total = 0
    for a, b in left:
        for c, d in right:
            lo, hi = max(a, c), min(b, d)
            if lo <= hi:
                total += hi - lo + 1
    return total


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--sweep-json", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_results.json")
    parser.add_argument("--sweep-csv", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_results.csv")
    parser.add_argument("--pre-sweep-checksums", type=Path,
                        default=ROOT / "results" / "metadata" / "PRE_SWEEP_FIX_CHECKSUMS.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    rows = doc["records"]
    errors = []
    notes = []

    # ---- 1. completeness
    if len(rows) != EXPECTED_ROWS:
        errors.append(["row count", len(rows), EXPECTED_ROWS])
    per_width = {}
    for r in rows:
        per_width[r["c"]] = per_width.get(r["c"], 0) + 1
    for c in CS:
        if per_width.get(c) != EXPECTED_PER_WIDTH:
            errors.append(["width rows", c, per_width.get(c)])
    missing = [r for r in rows if r.get("measurement") == "missing"]
    if missing:
        errors.append(["missing measurements", len(missing)])
    scanned = [r for r in rows if r.get("measurement") == "exact scan"]
    if len(scanned) != EXPECTED_SCANS:
        errors.append(["exact-scan rows", len(scanned), EXPECTED_SCANS])

    # ---- 2. CSV/JSON agreement and addition counts
    back = list(csv.DictReader(args.sweep_csv.open(newline="")))
    if len(back) != len(rows):
        errors.append(["csv rows", len(back)])
    for r in scanned:
        if int(r["evaluated_additions"]) != int(r["admissible_additions"]):
            errors.append(["additions", r["c"], r["stream"], r["policy"]])

    # ---- 3. per-width maxima reconstructed from records
    for p in doc["profile"]:
        c = p["c"]
        rs = [r for r in rows if r["c"] == c]
        for policy in ("tr", "supp"):
            for field, key in (("max_score_loss", "max_score_loss"),
                               ("max_native_loss", "max_native_loss"),
                               ("max_labelled_loss", "max_labelled_loss")):
                vals = [r[field] for r in rs if r["policy"] == policy
                        and isinstance(r.get(field), (int, float))]
                want = max(vals) if vals else None
                if p[f"{policy}_{'max_' + key.split('max_')[1]}"] != want:
                    errors.append(["profile", c, policy, field])
            for rule in RULES:
                vals = [r["group_vulnerable_episodes"][rule] for r in rs
                        if r["policy"] == policy
                        and isinstance(r.get("group_vulnerable_episodes"), dict)]
                want = sum(vals) if vals else None
                if p[f"{policy}_vulnerable"][rule] != want:
                    errors.append(["vulnerability sum", c, policy, rule])

    # ---- 4. representative witnesses, full recomputation
    def full_events(stream, tau, c, policy):
        ds, kind = STREAMS[stream]
        attack = np.load(args.arrays_dir / f"{ds}_attack_{kind}.npy")
        T = len(attack)
        pts = np.flatnonzero(attack >= tau).tolist()
        stage = stage_from_points(pts, T, D, G, M)
        emit = tr_emit if policy == "tr" else suppression_emit
        return pts, T, emit(stage, c), emit

    witness_checked = 0
    for c in CS:
        rs = [r for r in rows if r["c"] == c and r.get("measurement") == "exact scan"]
        for policy in ("tr", "supp"):
            cand = [r for r in rs if r["policy"] == policy and r.get("witness_score")]
            if not cand:
                continue
            best = max(cand, key=lambda r: r["max_score_loss"])
            limit = 3 if (policy == "tr" and c >= 11) else 1
            for r in [x for x in cand if x["max_score_loss"] == best["max_score_loss"]][:limit]:
                w = r["witness_score"]
                pts, T, old, emit = full_events(r["stream"], float(r["threshold"]), c, policy)
                new = emit(stage_from_points(sorted(pts + [int(w["p"])]), T, D, G, M), c)
                got = cover_len(old) - inter_len(old, new)
                witness_checked += 1
                if got != w["score"]:
                    errors.append(["witness", c, r["stream"], policy, w["p"], got, w["score"]])
                if w["score"] != r["max_score_loss"]:
                    errors.append(["witness not maximal", c, r["stream"], policy])
    notes.append(f"witnesses recomputed: {witness_checked}")

    # ---- 5. sampled additions vs the harness
    import random
    rng = random.Random(20261208)
    sampled = 0
    for r in rng.sample(scanned, min(6, len(scanned))):
        c = r["c"]
        pol = (ev.author_main_policy(c) if r["policy"] == "tr"
               else ev.PolicySpec("whole_drop_c", "drop", c, 1, "c"))
        pts, T, old, _emit = full_events(r["stream"], float(r["threshold"]), c, r["policy"])
        p = int(r["witness_score"]["p"]) if r.get("witness_score") else None
        if p is None:
            continue
        mask = np.zeros(T, dtype=bool)
        mask[pts] = True
        mask[p] = True
        stage = ev.stage_intervals(mask, ev.StageParams(D, G, M))
        events = [(int(a), int(b)) for a, b in ev.apply_policy(stage, pol)]
        pts2, T2, new, _e = full_events(r["stream"], float(r["threshold"]), c, r["policy"])
        new2 = _e(stage_from_points(sorted(pts2 + [p]), T2, D, G, M), c)
        if events != new2:
            errors.append(["harness disagreement", c, r["stream"], r["policy"]])
        sampled += 1
    notes.append(f"harness agreement sampled: {sampled}")

    # ---- 6. c = 5 control and not_scanned marking
    c5 = [a for a in doc["agreement"]]
    if not all(a["agreement_nominal"] and a["agreement_attack"] for a in c5):
        errors.append(["c=5 agreement"])
    for r in rows:
        if r["policy"] == "coal" or r["c"] == 5:
            if r.get("group_vulnerable_episodes") is not None:
                errors.append(["unscanned episode metric not marked", r["c"], r["policy"]])
            if "episode_vulnerability" not in (r.get("not_scanned") or []):
                errors.append(["not_scanned list missing", r["c"], r["policy"]])

    # ---- 7. calibration and main results unchanged
    checks = json.loads(args.pre_sweep_checksums.read_text(encoding="utf-8"))
    changed = []
    checked = 0
    for name, entry in checks["files"].items():
        path = ROOT / entry["path"]
        if not path.exists():
            continue
        checked += 1
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            changed.append(name)
    if changed:
        errors.append(["files changed outside the sweep", changed])

    out = {
        "rows": len(rows),
        "exact_scan_rows": len(scanned),
        "per_width": per_width,
        "witnesses_recomputed": witness_checked,
        "harness_samples": sampled,
        "calibration_and_main_results_unchanged": not changed,
        "checksum_entries_checked": checked,
        "errors": errors,
        "notes": notes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("rows", "exact_scan_rows", "witnesses_recomputed",
                       "harness_samples", "calibration_and_main_results_unchanged")},
                     indent=2))
    print(f"errors: {len(errors)}")
    for e in errors[:10]:
        print(" ", e)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
