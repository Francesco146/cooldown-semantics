"""Phase F — cooldown sweep with whole-event suppression (corrected export).

Exploratory cooldown sweep over
suppression across `c in {5, 6, 8, 10, 11, 12, 15}` with `(d, g, m) = (2, 5, 2)`
fixed. The original protocol is preserved: the 5,000-quantile published grid and
the exhaustive unique-score domain subsampled deterministically to 20,000 points
(labelled `exhaustive_sub20k` when the cap binds), first-feasible selection in
ascending order under the rate budget and the 0.25 duty cap, and `c = 5 = g` as
the agreement-boundary control.

Corrections in this version (review):

* **One key construction.** Task creation, result storage and retrieval all use
  `support_key`, which keys on the *exact* calibrated threshold (no rounding) and
  includes the policy. The previous version rounded at one site and not the
  others, so 295 of 576 expected exact-scan rows were silently recorded as
  `missing`. Rounding is not used: two distinct calibrated thresholds could
  collapse, and the exact float identity is available, so it is preferred.
  A collision audit still reports whether 12-decimal rounding *would* have
  collided on these data.
* **Fail-fast completeness.** No CSV/JSON/summary is written unless every
  expected measurement is present: no missing rows, no unexpected or duplicate
  keys, evaluated additions equal admissible additions for every scanned support,
  1,008 rows, 144 per width, 48 per (width, policy), and 576 exact-scan rows.
* **Episode matching under coverage-preserving changes.** Coverage metrics are
  only defined when emitted coverage shrinks, but strict post-onset credit can be
  lost while coverage is preserved (an alarm start crossing an onset). Episode
  vulnerability is therefore evaluated whenever the emitted alarm list changes,
  unless `start_preserving_growth` proves that no rule can lose detection.
* **`c = 5` agreement from the frozen calibration.** The control reads the
  existing calibration records instead of recalibrating, preserving the selected
  thresholds and the original agreement semantics.
* **Unscanned metrics are labelled.** At `c = 5` and for coalescing, zero coverage
  loss is established (Theorem 1 / monotonicity), but episode vulnerability is
  *not* scanned and is recorded as `null` with an explicit `not_scanned` list, so
  zero coverage loss is never read as zero strict vulnerability.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.calibration import selection
from cooldown_semantics.evaluation.coverage import (
    EventIndex,
    expand_events,
    intersection_length,
    native_change,
    subtract_intervals,
)
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
from cooldown_semantics.eventizer.suppression_fast import census_events as supp_events
from cooldown_semantics.eventizer.tr_census import census_events as tr_events, tr_emit
from cooldown_semantics.io.files import load_cells

ARRAYS_DIR = None
CELLS_PATH = None

D, G, M = 2, 5, 2
GAMMA = 0.25
CS = [5, 6, 8, 10, 11, 12, 15]
BUDGETS = [0.1, 0.2, 0.5, 1.0]
RULES = ("overlap", "strict", "near30")
CAP = 20000
STREAMS = {
    "swat_pointwise": ("swat", "pointwise", 1, 1),
    "swat_windowed": ("swat", "windowed", 8, 64),
    "swat_pca_spe_corr": ("swat", "pca_spe_corr", 1, 1),
    "wadi_pointwise": ("wadi", "pointwise", 1, 1),
    "wadi_windowed": ("wadi", "windowed", 8, 64),
    "wadi_pca_spe_corr": ("wadi", "pca_spe_corr", 1, 1),
}
POLICY_NAMES = ("tr", "coal", "supp")
SCANNED_POLICIES = ("tr", "supp")
EXPECTED_ROWS = len(CS) * len(STREAMS) * 2 * len(BUDGETS) * len(POLICY_NAMES)  # 1008
EXPECTED_PER_WIDTH = len(STREAMS) * 2 * len(BUDGETS) * len(POLICY_NAMES)       # 144
EXPECTED_SCANS = sum(len(STREAMS) * 2 * len(BUDGETS) * len(SCANNED_POLICIES)
                     for c in CS if c > 5)                                     # 576


def support_key(c, stream, threshold, policy):
    """The single key construction used for tasks, results and retrieval.

    The threshold is carried as its exact float identity, never a rounded copy,
    and the policy is part of the key so that two policies that select the same
    threshold keep their own emission and metrics.
    """
    return (int(c), str(stream), float(threshold), str(policy))


def start_preserving_growth(old, new):
    """Every baseline alarm keeps its start and has an equal-or-later end.

    When true, perturbed coverage contains baseline coverage and no qualifying
    alarm start disappears, so overlap, strict and near-onset detection can only
    gain: episode vulnerability need not be scanned.
    """
    by_start = {}
    for l, r in new:
        previous = by_start.get(l)
        if previous is None or r > previous:
            by_start[l] = r
    for l, r in old:
        perturbed = by_start.get(l)
        if perturbed is None or perturbed < r:
            return False
    return True


def build_candidates(nominal):
    pub = selection.published_grid_candidates(nominal, 5000)
    ex = selection.exhaustive_candidates(nominal)
    label = "exhaustive"
    if len(ex) > CAP:
        idx = np.linspace(0, len(ex) - 1, CAP, dtype=int)
        ex = ex[idx]
        label = "exhaustive_sub20k"
    return {"published_grid": pub, label: ex}


def policy_for(name, c):
    if name == "tr":
        return ev.author_main_policy(c)
    kind = "coalesce" if name == "coal" else "drop"
    return ev.PolicySpec(f"{kind}_c", kind, c, 1, "comparison")


def calibrate():
    """First feasible candidate per policy and budget on the sweep domains."""
    rows = []
    for c in CS:
        policies = [policy_for(n, c) for n in POLICY_NAMES]
        for stream, (ds, kind, stride, width) in STREAMS.items():
            nominal = np.load(Path(ARRAYS_DIR) / f"{ds}_nominal_{kind}.npy")
            for domain, cand in build_candidates(nominal).items():
                t0 = time.perf_counter()
                sel = selection.select_streaming(nominal, cand, ev.StageParams(D, G, M),
                                                 policies, BUDGETS, GAMMA, 1.0, stride, width)
                elapsed = time.perf_counter() - t0
                for name in POLICY_NAMES:
                    for budget in BUDGETS:
                        rec = sel.get((policy_for(name, c).name, float(budget)), {})
                        rows.append({
                            "c": c, "stream": stream, "domain": domain,
                            "budget": budget, "policy": name,
                            "feasible": bool(rec.get("feasible", False)),
                            "threshold": rec.get("threshold"),
                            "candidate_index": rec.get("candidate_index"),
                            "candidate_count": int(len(cand)),
                            "calibration_seconds": round(elapsed, 3),
                        })
                print(f"cal c={c:2} {stream:20} {domain:16} {len(cand):6} "
                      f"{elapsed:5.2f}s", flush=True)
    return rows


def _stream_meta(cells_path=None):
    cells = load_cells(cells_path or CELLS_PATH)
    meta = {}
    for cell in cells:
        meta.setdefault(cell["stream"], {
            "T_native": int(cell["T_native"]),
            "stride": int(cell["stride"]),
            "width": int(cell["width"]),
            "episodes": [(int(e["start"]), int(e["end"])) for e in cell["episodes"]],
        })
    return meta


def masking_task(args):
    """Exact single-addition measurements over one coincident support."""
    c, stream, tau, policy, arrays_dir, cells_path = args

    ds, kind, _stride, _width = STREAMS[stream]
    meta = _stream_meta(cells_path)[stream]
    T_native, stride, width = meta["T_native"], meta["stride"], meta["width"]
    episodes = meta["episodes"]
    attack = np.load(Path(arrays_dir) / f"{ds}_attack_{kind}.npy")
    T = len(attack)
    pts = np.flatnonzero(attack >= tau).tolist()
    stage = stage_from_points(pts, T, D, G, M)
    base_events = tr_emit(stage, c) if policy == "tr" else suppression_emit(stage, c)
    base_native = expand_events(base_events, T_native, stride, width)
    base_index = EventIndex(base_native)
    base_det = {rule: set(base_index.ids(episodes, rule)) for rule in RULES}
    kernel = tr_events if policy == "tr" else supp_events

    max_score = max_native = max_labelled = 0
    max_episode = {rule: 0 for rule in RULES}
    vulnerable = {rule: set() for rule in RULES}
    witness_positions = {rule: set() for rule in RULES}
    witness_pairs = {rule: 0 for rule in RULES}
    best = {"score": None, "labelled": None}
    episode_max = {rule: None for rule in RULES}
    episode_first = {rule: None for rule in RULES}
    additions = changed = episode_evaluated = 0

    for p, old, new in kernel(pts, T, D, G, M, c):
        additions += 1
        if old == new:
            continue
        changed += 1
        lost_score = subtract_intervals(old, new)
        if lost_score:
            score_count = sum(b - a + 1 for a, b in lost_score)
            lost_native, _gained = native_change(old, new, T_native, stride, width)
            native_count = sum(b - a + 1 for a, b in lost_native)
            labelled = intersection_length(lost_native, episodes)
            if score_count > max_score:
                max_score = score_count
                best["score"] = {"p": p, "score": score_count, "native": native_count,
                                 "labelled": labelled}
            if native_count > max_native:
                max_native = native_count
            if labelled > max_labelled:
                max_labelled = labelled
                best["labelled"] = {"p": p, "score": score_count,
                                    "native": native_count, "labelled": labelled}

        # Episode matching. Coverage loss is not the only route to lost detection:
        # a coverage-preserving change can move an alarm start across an onset and
        # remove strict credit. Evaluate unless the start-preserving-growth
        # invariant proves that no rule can lose detection.
        if lost_score or not start_preserving_growth(old, new):
            episode_evaluated += 1
            index = EventIndex(expand_events(new, T_native, stride, width))
            for rule in RULES:
                lost = {eid for eid in base_det[rule]
                        if not index.detected(episodes[eid - 1], rule)}
                if not lost:
                    continue
                vulnerable[rule] |= lost
                witness_positions[rule].add(p)
                witness_pairs[rule] += len(lost)
                if episode_first[rule] is None:
                    episode_first[rule] = {"p": p, "lost": sorted(lost)}
                if len(lost) > max_episode[rule]:
                    max_episode[rule] = len(lost)
                    episode_max[rule] = {"p": p, "lost": sorted(lost)}

    coverage = sum(b - a + 1 for a, b in base_events)
    return {
        "key": list(support_key(c, stream, tau, policy)),
        "admissible_additions": T - len(pts),
        "evaluated_additions": additions,
        "changed_alarm_additions": changed,
        "episode_evaluated_additions": episode_evaluated,
        "baseline_alarm_count": len(base_events),
        "baseline_duty": coverage / T,
        "support_density": len(pts) / T,
        "max_score_loss": max_score,
        "max_native_loss": max_native,
        "max_labelled_loss": max_labelled,
        "group_baseline_detected": {rule: len(base_det[rule]) for rule in RULES},
        "group_vulnerable_episodes": {rule: len(vulnerable[rule]) for rule in RULES},
        "group_max_simultaneous_episode_loss": max_episode,
        "group_witness_pairs": witness_pairs,
        "group_witness_positions": {rule: len(witness_positions[rule])
                                    for rule in RULES},
        "witness_score": best["score"],
        "witness_labelled": best["labelled"],
        "witness_episode_max": episode_max,
        "witness_episode_first": episode_first,
    }


def c5_agreement(calib):
    """Theorem-1 control from the frozen calibration records (no recalibration).

    Original semantics preserved: at the TR-selected threshold of each cell, the
    three policies must emit identical alarms on the nominal and on the attack
    support.
    """
    by_cell = defaultdict(dict)
    for row in calib:
        if row["c"] != 5 or not row.get("feasible") or row.get("threshold") is None:
            continue
        by_cell[(row["stream"], row["domain"], float(row["budget"]))][row["policy"]] = \
            float(row["threshold"])

    rows = []
    for (stream, domain, budget), thresholds in sorted(by_cell.items()):
        tau = thresholds.get("tr")
        if tau is None:
            continue
        ds, kind, _s, _w = STREAMS[stream]
        attack = np.load(Path(ARRAYS_DIR) / f"{ds}_attack_{kind}.npy")
        nominal = np.load(Path(ARRAYS_DIR) / f"{ds}_nominal_{kind}.npy")
        same = {}
        for label, array in (("nominal", nominal), ("attack", attack)):
            stage = ev.stage_intervals(array >= tau, ev.StageParams(D, G, M))
            outs = [ev.apply_policy(stage, policy_for(name, 5)) for name in POLICY_NAMES]
            same[label] = bool(outs[0] == outs[1] == outs[2])
        rows.append({
            "stream": stream, "domain": domain, "budget": budget,
            "threshold": tau,
            "thresholds_by_policy": dict(thresholds),
            "thresholds_coincide": len(set(thresholds.values())) == 1,
            "agreement_nominal": same["nominal"],
            "agreement_attack": same["attack"],
        })
    return rows


def main():
    global ARRAYS_DIR, CELLS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--reuse-calibration", action="store_true",
                        help="reuse a recorded sweep_calibration.json via --calibration-file")
    parser.add_argument("--calibration-file", type=Path,
                        default=ROOT / "results" / "sensitivity" / "sweep_calibration.json")
    parser.add_argument("--out-prefix", default="sweep")
    args = parser.parse_args()
    ARRAYS_DIR = args.arrays_dir
    CELLS_PATH = args.cells
    args.out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    if args.reuse_calibration:
        if not args.calibration_file.exists():
            print(f"NOT RUN: calibration file not found: {args.calibration_file}")
            return 2
        calib = json.loads(args.calibration_file.read_text(encoding="utf-8"))["rows"]
        print(f"reused {len(calib)} calibration rows", flush=True)
    else:
        calib = calibrate()
        print(f"calibration done in {time.time()-started:.1f}s", flush=True)
    if args.calibration_only:
        path = args.out_dir / "sweep_calibration.json"
        path.write_text(json.dumps({"rows": calib,
                                    "elapsed_seconds": round(time.time()-started, 2)},
                                   indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
        return 0

    # ---- calibration structure
    if len(calib) != EXPECTED_ROWS:
        raise SystemExit(f"calibration has {len(calib)} rows, expected {EXPECTED_ROWS}")
    per_width = defaultdict(int)
    per_width_policy = defaultdict(int)
    for row in calib:
        per_width[row["c"]] += 1
        per_width_policy[(row["c"], row["policy"])] += 1
    for c in CS:
        if per_width[c] != EXPECTED_PER_WIDTH:
            raise SystemExit(f"c = {c} has {per_width[c]} rows, "
                             f"expected {EXPECTED_PER_WIDTH}")
        for name in POLICY_NAMES:
            if per_width_policy[(c, name)] != EXPECTED_PER_WIDTH // len(POLICY_NAMES):
                raise SystemExit(f"c = {c} policy {name}: missing logical settings")

    # ---- tasks, one per coincident (c, stream, threshold, policy)
    tasks = {}
    for row in calib:
        if row["policy"] not in SCANNED_POLICIES or row["c"] == 5:
            continue
        if not row.get("feasible") or row.get("threshold") is None:
            raise SystemExit(f"infeasible scan cell: {row}")
        key = support_key(row["c"], row["stream"], row["threshold"], row["policy"])
        tasks.setdefault(key, (row["c"], row["stream"], float(row["threshold"]),
                               row["policy"], str(args.arrays_dir), str(args.cells)))

    # rounding-collision audit: would 12-decimal rounding have merged distinct keys?
    rounded = defaultdict(set)
    for (c, stream, tau, policy) in tasks:
        rounded[(c, stream, round(tau, 12), policy)].add(tau)
    colliding = {k: sorted(v) for k, v in rounded.items() if len(v) > 1}
    if colliding:
        raise SystemExit(f"rounded keys would collide: {list(colliding.items())[:3]}")
    if len(rounded) != len(tasks):
        raise SystemExit("key construction is not injective")
    print(f"{len(tasks)} exact-scan supports; rounding would not have collided "
          f"on these data (but exact identity is used)", flush=True)

    results = {}
    duplicates = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, out in enumerate(pool.map(masking_task, list(tasks.values())), 1):
            key = tuple(out["key"])
            if key in results:
                duplicates.append(key)
            results[key] = out
            if i % 10 == 0 or i == len(tasks):
                print(f"  scanned {i}/{len(tasks)} supports "
                      f"({time.time()-started:.0f}s)", flush=True)
    if duplicates:
        raise SystemExit(f"duplicate result keys: {duplicates[:5]}")
    unexpected = set(results) - set(tasks)
    if unexpected:
        raise SystemExit(f"unexpected result keys: {list(unexpected)[:5]}")
    short = set(tasks) - set(results)
    if short:
        raise SystemExit(f"{len(short)} supports not scanned; first: {list(short)[:3]}")

    agreement = c5_agreement(calib)
    agreement_by_cell = {(a["stream"], a["domain"], float(a["budget"])): a
                         for a in agreement}

    rows = []
    for row in calib:
        c, stream, policy = row["c"], row["stream"], row["policy"]
        rec = dict(row)
        if policy == "coal":
            rec.update({
                "measurement": "coverage loss zero by monotonicity; "
                               "episode vulnerability not scanned",
                "max_score_loss": 0, "max_native_loss": 0, "max_labelled_loss": 0,
                "group_vulnerable_episodes": None,
                "not_scanned": ["episode_vulnerability"],
            })
        elif c == 5:
            cell = (stream, row["domain"], float(row["budget"]))
            a = agreement_by_cell.get(cell)
            if a is None:
                raise SystemExit(f"missing c = 5 agreement record: {cell}")
            rec.update({
                "measurement": "c = g agreement control: coverage loss zero by "
                               "Theorem 1; episode vulnerability not scanned",
                "max_score_loss": 0, "max_native_loss": 0, "max_labelled_loss": 0,
                "group_vulnerable_episodes": None,
                "not_scanned": ["episode_vulnerability"],
                "agreement_nominal": a["agreement_nominal"],
                "agreement_attack": a["agreement_attack"],
                "thresholds_coincide": a["thresholds_coincide"],
            })
        else:
            key = support_key(c, stream, row["threshold"], policy)
            found = results.get(key)
            if found is None:
                rec.update({"measurement": "missing"})
            else:
                rec.update({k: v for k, v in found.items() if k != "key"})
                rec["measurement"] = "exact scan"
                if found["evaluated_additions"] != found["admissible_additions"]:
                    raise SystemExit(
                        f"incomplete addition count at {key}: "
                        f"{found['evaluated_additions']} of "
                        f"{found['admissible_additions']}")
        rows.append(rec)

    # ---- completeness gates: nothing is written unless all of these hold
    missing = [(r["c"], r["stream"], r["domain"], r["budget"], r["policy"])
               for r in rows if r.get("measurement") == "missing"]
    if missing:
        raise SystemExit(f"{len(missing)} expected measurements missing, no summary "
                         f"written; first: {missing[:5]}")
    if len(rows) != EXPECTED_ROWS:
        raise SystemExit(f"{len(rows)} rows, expected {EXPECTED_ROWS}")
    scanned = [r for r in rows if r.get("measurement") == "exact scan"]
    if len(scanned) != EXPECTED_SCANS:
        raise SystemExit(f"{len(scanned)} exact-scan rows, expected {EXPECTED_SCANS}")
    width_count = defaultdict(int)
    for r in rows:
        width_count[r["c"]] += 1
    for c in CS:
        if width_count[c] != EXPECTED_PER_WIDTH:
            raise SystemExit(f"c = {c} exported {width_count[c]} rows")

    # ---- profile, with explicit denominators
    profile = []
    for c in CS:
        rs = [r for r in rows if r["c"] == c]
        def mx(policy, field):
            vals = [r.get(field) for r in rs if r["policy"] == policy
                    and isinstance(r.get(field), (int, float))]
            return max(vals) if vals else None
        def vuln_sum(policy, rule):
            vals = [r["group_vulnerable_episodes"][rule] for r in rs
                    if r["policy"] == policy
                    and isinstance(r.get("group_vulnerable_episodes"), dict)]
            return sum(vals) if vals else None
        coal_thr = {(r["stream"], r["domain"], float(r["budget"])): r["threshold"]
                    for r in rs if r["policy"] == "coal"}
        diffs = sum(1 for r in rs if r["policy"] == "tr" and r["threshold"] is not None
                    and coal_thr.get((r["stream"], r["domain"], float(r["budget"])))
                    is not None
                    and abs(coal_thr[(r["stream"], r["domain"], float(r["budget"]))]
                            - r["threshold"]) > 1e-12)
        profile.append({
            "c": c,
            "cells": len(rs),
            "feasible": sum(1 for r in rs if r["feasible"]),
            "selection_differences": diffs,
            "expected_measurements": len(rs),
            "exported_measurements": sum(1 for r in rs
                                         if r.get("measurement") != "missing"),
            "scanned_rows": sum(1 for r in rs
                                if r.get("measurement") == "exact scan"),
            "analytically_zero_rows": sum(1 for r in rs if r["policy"] == "coal"),
            "agreement_rows": sum(1 for r in rs if r["c"] == 5
                                  and r["policy"] in SCANNED_POLICIES),
            "tr_max_score_loss": mx("tr", "max_score_loss"),
            "supp_max_score_loss": mx("supp", "max_score_loss"),
            "tr_max_native_loss": mx("tr", "max_native_loss"),
            "supp_max_native_loss": mx("supp", "max_native_loss"),
            "tr_max_labelled_loss": mx("tr", "max_labelled_loss"),
            "supp_max_labelled_loss": mx("supp", "max_labelled_loss"),
            "tr_vulnerable": {rule: vuln_sum("tr", rule) for rule in RULES},
            "supp_vulnerable": {rule: vuln_sum("supp", rule) for rule in RULES},
            "agreement_nominal": sum(1 for a in agreement if a["agreement_nominal"]),
            "agreement_attack": sum(1 for a in agreement if a["agreement_attack"]),
        })

    out_dir = args.out_dir
    csv_path = out_dir / f"{args.out_prefix}_results.csv"
    fieldnames = sorted({k for r in rows for k in r})
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    out = {
        "protocol": "configs/experiments/experimental_protocol_v1.md §6",
        "params": {"d": D, "g": G, "m": M, "gamma": GAMMA, "budgets": BUDGETS,
                   "cs": CS, "candidate_cap": CAP},
        "key_scheme": "support_key(c, stream, exact threshold float, policy); no rounding",
        "expected_rows": EXPECTED_ROWS,
        "expected_exact_scan_rows": EXPECTED_SCANS,
        "unique_exact_supports": len(tasks),
        "rows": len(rows),
        "scanned_rows": len(scanned),
        "agreement_rows": len(agreement),
        "profile": profile,
        "agreement": agreement,
        "records": rows,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    json_path = out_dir / f"{args.out_prefix}_results.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # CSV/JSON consistency check on the written files
    back = list(csv.DictReader(open(csv_path)))
    if len(back) != len(rows):
        raise SystemExit("CSV row count differs from JSON after writing")
    print(json.dumps({"rows": len(rows), "scanned": len(scanned),
                      "supports": len(tasks), "elapsed": out["elapsed_seconds"]},
                     indent=2))
    print(f"wrote {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
