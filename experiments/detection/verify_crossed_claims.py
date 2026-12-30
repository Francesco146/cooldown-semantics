#!/usr/bin/env python3
"""Independent verification of the 2026-12-27 empirical claims.

Covers:
  * suppression evaluated at TR's independently selected thresholds (c=10, c=6);
  * independence/consistency of the Equal-Selected-Threshold comparison
    (settings where all three policies select the same threshold);
  * exact agreement between the stored crossed-detection tables and a fresh
    recomputation from the frozen score arrays.

Usage:
    python experiments/detection/verify_crossed_claims.py --arrays-dir <arrays-dir> --out <out.json>

The frozen score arrays and cells.json are read-only inputs and are not shipped
in this artifact (see reproducibility/INPUTS.md).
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

from cooldown_semantics import eventizer as evmod
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal
from cooldown_semantics.io.files import load_cells as read_cells

PARAMS = evmod.StageParams(2, 5, 2)
RULES = ("overlap", "strict", "near30")
POLICIES = ("tr", "coal", "supp")
_NATIVE_CACHE: dict[tuple, list[tuple[int, int]]] = {}


def policy_map(c: int):
    return {
        "tr": evmod.author_main_policy(c),
        "coal": evmod.PolicySpec("coalesce_c", "coalesce", c, 1, "comparison"),
        "supp": evmod.PolicySpec("whole_drop_c", "drop", c, 1, "comparison"),
    }


class FrozenData:
    def __init__(self, cells_path: Path, arrays_dir: Path):
        self.cells = {(c["stream"], c["domain"], float(c["budget"])): c
                      for c in read_cells(cells_path)}
        self.arrays_dir = arrays_dir
        self._arrays: dict[tuple[str, str], np.ndarray] = {}

    def array(self, stream: str, which: str) -> np.ndarray:
        key = (stream, which)
        if key not in self._arrays:
            dataset, detector = stream.split("_", 1)
            self._arrays[key] = np.load(self.arrays_dir / f"{dataset}_{which}_{detector}.npy")
        return self._arrays[key]

    def native(self, key, tau: float, c: int, policy: str) -> list[tuple[int, int]]:
        ck = (key, float(tau), c, policy)
        if ck not in _NATIVE_CACHE:
            cell = self.cells[key]
            ev = evmod.eventize(self.array(key[0], "attack"), tau, PARAMS, policy_map(c)[policy])
            _NATIVE_CACHE[ck] = evmod.expand_events(
                ev["events"], int(cell["T_native"]), int(cell["stride"]), int(cell["width"])
            )
        return _NATIVE_CACHE[ck]

    def detection_ids(self, key, tau: float, c: int, policy: str, rule: str) -> set[int]:
        native = self.native(key, tau, c, policy)
        cell = self.cells[key]
        ids = set()
        for ep in cell["episodes"]:
            a, b = int(ep["start"]), int(ep["end"])
            if rule == "overlap":
                hit = any(l <= b and r >= a for l, r in native)
            elif rule == "strict":
                hit = any(l <= b and r >= a and l >= a for l, r in native)
            elif rule == "near30":
                hit = any(l <= b and r >= a - 30 for l, r in native)
            else:
                raise ValueError(rule)
            if hit:
                ids.add(int(ep["episode_id"]))
        return ids


def csv_ids(row: dict, rule: str) -> set[int]:
    return {int(x) for x in str(row.get(f"detected_ids_{rule}", "")).split(";") if x}


def crossed_and_equal_checks(data: FrozenData, detection_dir: Path, masking_dir: Path):
    out = {"crossed": {}, "equal_selected_threshold": {}}
    for c in (10, 6):
        rows = list(csv.DictReader((detection_dir / f"c{c}_crossed_detection.csv").open(newline="")))
        lookup = {(r["stream"], r["domain"], float(r["budget"]), r["threshold_source"], r["policy"]): r for r in rows}
        diag_tau = {}
        diag_tau_str = {}
        for key in data.cells:
            for p in POLICIES:
                row = lookup[(key[0], key[1], key[2], p, p)]
                diag_tau[(key, p)] = float(row["threshold"])
                diag_tau_str[(key, p)] = row["threshold"]
        mismatches = []
        # recompute all stored crossing rows (3 sources x 3 policies per setting)
        for key in data.cells:
            for source in POLICIES:
                tau = diag_tau[(key, source)]
                for p in POLICIES:
                    row = lookup[(key[0], key[1], key[2], source, p)]
                    for rule in RULES:
                        got = data.detection_ids(key, tau, c, p, rule)
                        want = csv_ids(row, rule)
                        if got != want:
                            mismatches.append({"setting": list(key), "source": source, "policy": p,
                                               "rule": rule, "recomputed": sorted(got), "stored": sorted(want)})
        # aggregates: diagonal and TR-threshold source
        agg = {}
        for label, source in (("diagonal", None), ("at_tr_threshold", "tr")):
            agg[label] = {}
            for p in POLICIES:
                agg[label][p] = {}
                for rule in RULES:
                    total = 0
                    for key in data.cells:
                        tau = diag_tau[(key, p)] if source is None else diag_tau[(key, "tr")]
                        total += len(data.detection_ids(key, tau, c, p, rule))
                    agg[label][p][rule] = total
        # suppression nominal feasibility at TR thresholds (diagonal metrics from row)
        feas = {}
        for key in data.cells:
            row = lookup[(key[0], key[1], key[2], "tr", "supp")]
            b = row["budget"]
            feas.setdefault(b, {"total": 0, "feasible": 0})
            feas[b]["total"] += 1
            # use stored nominal_event_rate / nominal_duty (fresh nominal metric check below)
            if str(row["nominal_feasible"]).lower() == "true":
                feas[b]["feasible"] += 1
        # fresh nominal feasibility from frozen nominal arrays for supp at TR threshold
        fresh_feas = {}
        for key in data.cells:
            tau = diag_tau[(key, "tr")]
            cell = data.cells[key]
            m = evaluate_nominal(data.array(key[0], "nominal"), tau, PARAMS, policy_map(c)["supp"],
                                   1.0, int(cell["stride"]), int(cell["width"]))
            b = str(float(key[2]))
            fresh_feas.setdefault(b, {"total": 0, "feasible": 0})
            fresh_feas[b]["total"] += 1
            if m["event_rate_per_hour"] <= float(key[2]) + 1e-12 and m["nominal_duty"] <= 0.25 + 1e-12:
                fresh_feas[b]["feasible"] += 1
        w = {"csv_mismatches": len(mismatches), "mismatch_sample": mismatches[:10],
             "aggregates": agg, "supp_nominal_feasible_at_tr_stored": feas,
             "supp_nominal_feasible_at_tr_fresh": fresh_feas}
        misses_by_stream = {}
        miss_settings = []
        for key in data.cells:
            tr_ids = data.detection_ids(key, diag_tau[(key, "tr")], c, "tr", "overlap")
            su_ids = data.detection_ids(key, diag_tau[(key, "tr")], c, "supp", "overlap")
            n = len(tr_ids - su_ids)
            if n:
                misses_by_stream[key[0]] = misses_by_stream.get(key[0], 0) + n
                miss_settings.append({"setting": list(key), "misses": n,
                                      "supp_threshold": diag_tau[(key, "supp")],
                                      "tr_threshold": diag_tau[(key, "tr")],
                                      "supp_threshold_lower": diag_tau[(key, "supp")] < diag_tau[(key, "tr")]})
        w[f"c{c}_misses_by_stream"] = misses_by_stream
        w[f"c{c}_miss_total"] = sum(misses_by_stream.values())
        w[f"c{c}_miss_settings"] = miss_settings
        if c == 10:
            w["c10_misses_by_stream"] = misses_by_stream
            w["c10_miss_settings"] = miss_settings
        out["crossed"][str(c)] = w

        # equal-selected-threshold comparison: use exact stored threshold identities
        eq_all = []
        for key in data.cells:
            ts = [diag_tau_str[(key, p)] for p in POLICIES]
            if len(set(ts)) == 1:
                eq_all.append(key)
        det_equal = {rule: True for rule in RULES}
        overlap_det = 0
        for key in eq_all:
            tau = diag_tau[(key, "tr")]
            ids = {p: {rule: data.detection_ids(key, tau, c, p, rule) for rule in RULES} for p in POLICIES}
            for rule in RULES:
                if not (ids["tr"][rule] == ids["coal"][rule] == ids["supp"][rule]):
                    det_equal[rule] = False
            overlap_det += len(ids["tr"]["overlap"])
        eq_set = set(eq_all)
        census = json.loads((masking_dir / f"c{c}_suppression_census.json").read_text(encoding="utf-8"))["results"]
        supp_vul = 0
        for row in census:
            for s in row.get("settings", []):
                k = (row["stream"], s["domain"], float(s["budget"]))
                if k in eq_set:
                    supp_vul += len(row["group_vulnerable_episode_ids"]["overlap"])
        tr_rows = json.loads((masking_dir / f"c{c}_tr_vulnerability.json").read_text(encoding="utf-8"))["results"]
        tr_vul = 0
        for row in tr_rows:
            k = (row["stream"], row["domain"], float(row["budget"]))
            if k in eq_set:
                tr_vul += len(row.get("group_vulnerable_episode_ids", {}).get("overlap", []))
        out["equal_selected_threshold"][str(c)] = {
            "settings_all_three_equal": len(eq_all),
            "settings": [list(k) for k in sorted(eq_all)],
            "detection_sets_equal_all_policies": det_equal,
            "overlap_detections_in_these_settings": overlap_det,
            "suppression_vulnerable_episode_settings": supp_vul,
            "tr_vulnerable_episode_settings": tr_vul,
        }
    return out


def preflight_inputs(cells_path: Path, arrays_dir: Path):
    missing = []
    required = [cells_path]
    for stream in ("swat_pointwise", "swat_windowed", "swat_pca_spe_corr",
                   "wadi_pointwise", "wadi_windowed", "wadi_pca_spe_corr"):
        dataset, detector = stream.split("_", 1)
        for which in ("nominal", "attack"):
            required.append(arrays_dir / f"{dataset}_{which}_{detector}.npy")
    for p in required:
        if not p.exists():
            missing.append(str(p))
    if missing:
        print("NOT RUN: missing frozen inputs:")
        for m in missing:
            print("  -", m)
        print("This verifier requires the frozen score arrays and cells.json (see docs/DATA.md).")
        return False
    return True


def expected_claim_failures(result):
    failures = []
    for c in ("10", "6"):
        w = result["crossed"][c]
        if w["csv_mismatches"]:
            failures.append(f"c={c}: {w['csv_mismatches']} crossed-table mismatches")
        e = result["equal_selected_threshold"][c]
        if not all(e["detection_sets_equal_all_policies"].values()):
            failures.append(f"c={c}: equal-threshold detection sets differ across policies")
        expected_equal = {"10": (18, 159, 120, 0), "6": (28, 279, 198, 0)}[c]
        got_equal = (e["settings_all_three_equal"], e["overlap_detections_in_these_settings"],
                     e["suppression_vulnerable_episode_settings"], e["tr_vulnerable_episode_settings"])
        if got_equal != expected_equal:
            failures.append(f"c={c}: equal-threshold aggregation {got_equal} != expected {expected_equal}")
        expected_at_tr = {"10": {"tr": (606, 156, 606), "supp": (492, 151, 492)},
                          "6": {"tr": (606, 156, 606), "supp": (562, 156, 562)}}[c]
        for pol, exp in expected_at_tr.items():
            got = tuple(w["aggregates"]["at_tr_threshold"][pol][r] for r in ("overlap", "strict", "near30"))
            if got != exp:
                failures.append(f"c={c}: {pol} at TR thresholds {got} != expected {exp}")
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arrays-dir", type=Path, required=True,
                    help="directory containing the twelve frozen score arrays")
    ap.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    ap.add_argument("--detection-dir", type=Path, default=ROOT / "results" / "detection")
    ap.add_argument("--masking-dir", type=Path, default=ROOT / "results" / "masking")
    ap.add_argument("--out", type=Path, required=True,
                    help="output JSON path (write outside results/ to keep reference evidence immutable)")
    args = ap.parse_args()
    if not preflight_inputs(args.cells, args.arrays_dir):
        return 2
    data = FrozenData(args.cells, args.arrays_dir)
    result = crossed_and_equal_checks(data, args.detection_dir, args.masking_dir)
    failures = expected_claim_failures(result)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS: crossed-threshold and equal-selected-threshold checks match stored results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
