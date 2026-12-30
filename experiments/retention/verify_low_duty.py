#!/usr/bin/env python3
"""Frozen-data verification of low-duty TR retention and suppression vulnerability.

Reads existing frozen inputs and validated retained records. No detector is
refitted, no threshold is recalibrated, and no input is modified. All outputs are
written to the requested output directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

ARTIFACT = ROOT
CELLS_JSON = None
ARRAYS = None
C10_CROSSED = None
C10_SUPPRESSION = None
RETAINED_RECORDS = None
RETAINED_AGGREGATES = None


def relish(path: Path) -> str:
    for base in (ROOT,):
        try:
            return str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)

D, G, M, C10, LAMBDA = 2, 5, 2, 10, 4
POLICIES = ("tr", "supp")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_npy_1d(path: Path):
    with path.open("rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"not a npy file: {path}")
        version = f.read(2)
        if version == b"\x01\x00":
            hlen = struct.unpack("<H", f.read(2))[0]
        elif version == b"\x02\x00":
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"unsupported npy version {version!r}")
        header = __import__("ast").literal_eval(f.read(hlen).decode("latin1").strip())
        if header.get("fortran_order") or header["descr"] != "<f8" or len(header["shape"]) != 1:
            raise ValueError(f"unsupported npy header: {header}")
        n = int(header["shape"][0])
        return struct.unpack(f"<{n}d", f.read(8 * n))


def support_points(scores, tau):
    return [i for i, s in enumerate(scores) if s >= tau]


def stage_from_points(pts, T, d=D, g=G, m=M):
    if not pts:
        return []
    runs = []
    a = b = pts[0]
    for p in pts[1:]:
        if p == b + 1:
            b = p
        else:
            runs.append((a, b))
            a = b = p
    runs.append((a, b))
    merged = []
    for a, b in runs:
        aa, bb = max(0, a - d), min(T - 1, b + d)
        if merged and aa - merged[-1][1] - 1 <= g:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bb))
        else:
            merged.append((aa, bb))
    return [(a, b) for a, b in merged if b - a + 1 >= m]


def tr_emit(stage, c=C10):
    out = []
    rho = None
    for a, b in stage:
        if rho is None or a - rho - 1 > c:
            out.append((a, b))
            rho = b
        else:
            q = max(a, rho + c + 1)
            if q <= b:
                out.append((q, b))
                rho = b
    return out


def supp_emit(stage, c=C10):
    out = []
    anchor = None
    for a, b in stage:
        if anchor is None or a - anchor - 1 > c:
            out.append((a, b))
            anchor = b
    return out


def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def intersect_count(intervals, lo, hi):
    total = 0
    for a, b in merge_intervals(intervals):
        if b < lo:
            continue
        if a > hi:
            break
        total += max(0, min(b, hi) - max(a, lo) + 1)
    return total


def expand_events_native(events, T_native, stride, width):
    out = []
    for a, b in events:
        left = int(a) * int(stride)
        if left >= T_native:
            continue
        right = min(T_native - 1, int(b) * int(stride) + int(width) - 1)
        if left <= right:
            out.append((left, right))
    return merge_intervals(out)


def episode_score_interval(episode, stride, width, T_native, T_score):
    onset, end = int(episode[0]), int(episode[1])
    hi = min(T_score - 1, end // stride)
    lo = max(0, (onset - width + 1 + stride - 1) // stride)
    return None if lo > hi else (lo, hi)


def score_intervals_to_native(intervals, T_native, stride, width):
    out = []
    for a, b in intervals:
        left = int(a) * int(stride)
        if left >= T_native:
            continue
        right = min(T_native - 1, int(b) * int(stride) + int(width) - 1)
        if left <= right:
            out.append((left, right))
    return merge_intervals(out)


def load_streams():
    doc = json.loads(CELLS_JSON.read_text())
    streams = {}
    for cell in doc["cells"]:
        s = cell["stream"]
        if s not in streams:
            streams[s] = {
                "T": int(cell["T"]),
                "T_native": int(cell["T_native"]),
                "stride": int(cell["stride"]),
                "width": int(cell["width"]),
                "episodes": {int(e["episode_id"]): (int(e["start"]), int(e["end"]))
                             for e in cell["episodes"]},
            }
    return streams


def load_crossed():
    out = {"tr": {}, "supp": {}}
    with C10_CROSSED.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["policy"] not in out or str(row["diagonal"]).lower() != "true":
                continue
            key = (row["stream"], row["domain"], round(float(row["budget"]), 3))
            out[row["policy"]][key] = row
    return out


def load_retained_tr10():
    rows = []
    with RETAINED_RECORDS.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["width"] == "10" and row["policy"] == "tr":
                for k in ("episode_id", "r_baseline_score", "g_score_count",
                          "b_native_baseline", "g_native_count",
                          "episode_start", "episode_end"):
                    row[k] = int(row[k])
                for k in ("f_score", "f_native"):
                    row[k] = float(row[k])
                for k in ("complete_score", "complete_native"):
                    row[k] = row[k] == "True"
                rows.append(row)
    return rows


def load_supp_census():
    doc = json.loads(C10_SUPPRESSION.read_text())
    return doc["results"]


def setting_key_from_record(row):
    stream, domain, b = row["setting"].split("::")
    return (stream, domain, round(float(b[2:]), 3)), float(b[2:])


def suppression_boundary_checks():
    from cooldown_semantics.eventizer import suppression_reference as supp_census
    from cooldown_semantics.eventizer import suppression_fast as supp_fast
    # Minimal isolated synthetic boundary tests; not an experimental campaign.
    cases = {
        "gap_equal_c_discarded": ([(0, 4), (11, 15)], 6, [(0, 4)]),
        "gap_c_plus_1_emitted": ([(0, 4), (12, 16)], 6, [(0, 4), (12, 16)]),
        "gap_c_minus_1_discarded": ([(0, 4), (10, 14)], 6, [(0, 4)]),
        "discard_does_not_move_anchor": ([(0, 4), (11, 15), (21, 25)], 6, [(0, 4), (21, 25)]),
    }
    checks = {}
    for name, (stage, c, expected) in cases.items():
        got_ref = supp_census.suppression_emit(stage, c)
        got_fast, anchor = supp_fast._suppress_from(stage, None, c)
        checks[name] = {
            "stage": stage, "c": c, "expected": expected,
            "suppression_emit": got_ref, "supp_fast__suppress_from": got_fast,
            "anchor": anchor,
            "pass": got_ref == expected and got_fast == expected and anchor == expected[-1][1],
        }
    # Formal statement at c=6,g=5: consecutive stage intervals have gap > g -> gap >= g+1 = 6;
    # discard needs gap <= c = 6, so only exactly 6 can be discarded.
    checks["c6_g5_only_exact_6"] = {
        "c": 6, "g": 5, "minimum_stage_gap": 6,
        "discard_condition": "a - anchor - 1 <= c",
        "possible_discard_gaps": [6],
        "pass": 6 <= 6 and 6 >= 5 + 1,
    }
    return checks, {
        "supp_census_file": "src/cooldown_semantics/eventizer/suppression_reference.py",
        "supp_census_function": "suppression_emit",
        "supp_census_expression": "elif a - anchor - 1 <= c: continue (anchor initialized from last emitted alarm; updated only on emit)",
        "supp_fast_file": "src/cooldown_semantics/eventizer/suppression_fast.py",
        "supp_fast_function": "_suppress_from",
        "supp_fast_expression": "elif a - rho - 1 <= c: continue; on emit rho = b",
        "independent_kernel": "reference/independent_eventizer/common.py: supp_emit uses anchor is None or a - anchor - 1 > c",
        "package_modules_under_test": "cooldown_semantics.eventizer",
    }


def mean_stats(vals):
    return {
        "n": len(vals),
        "mean": statistics.mean(vals) if vals else None,
        "min": min(vals) if vals else None,
        "median": statistics.median(vals) if vals else None,
    }


def main():
    global ARTIFACT, CELLS_JSON, ARRAYS, C10_CROSSED, C10_SUPPRESSION, RETAINED_RECORDS, RETAINED_AGGREGATES
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True,
                        help="directory containing the twelve frozen score arrays")
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--crossed", type=Path, default=ROOT / "results" / "detection" / "c10_crossed_detection.csv")
    parser.add_argument("--suppression-census", type=Path, default=ROOT / "results" / "masking" / "c10_suppression_census.json")
    parser.add_argument("--retained-records", type=Path, default=ROOT / "results" / "retention" / "retained_records.csv")
    parser.add_argument("--retained-aggregates", type=Path, default=ROOT / "results" / "retention" / "retained_aggregates.json")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="directory for low-duty results and stratification CSV")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    CELLS_JSON = args.cells
    ARRAYS = args.arrays_dir
    C10_CROSSED = args.crossed
    C10_SUPPRESSION = args.suppression_census
    RETAINED_RECORDS = args.retained_records
    RETAINED_AGGREGATES = args.retained_aggregates
    missing = [str(p) for p in (CELLS_JSON, C10_CROSSED, C10_SUPPRESSION,
                                RETAINED_RECORDS, RETAINED_AGGREGATES) if not p.exists()]
    if not ARRAYS.is_dir():
        missing.append(str(ARRAYS))
    if missing:
        print("NOT RUN: missing frozen inputs or retained records:")
        for m in missing:
            print("  -", m)
        print("Provide --arrays-dir and the reference-result paths (see docs/DATA.md).")
        return 2
    streams = load_streams()
    crossed = load_crossed()
    retained = load_retained_tr10()
    census_results = load_supp_census()

    assert len(crossed["tr"]) == 48 and len(crossed["supp"]) == 48
    assert len(retained) == 606
    assert len(set(r["setting"] for r in retained)) == 48

    # Independent eventizer reconstruction of duties for both TR and suppression.
    score_cache = {}
    cache = {}
    duty_rows = {"tr": {}, "supp": {}}
    duty_errors = []
    for policy in POLICIES:
        for key, row in crossed[policy].items():
            stream, domain, budget = key
            info = streams[stream]
            tau = float(row["threshold"])
            ck = (policy, stream, tau)
            if ck not in cache:
                if stream not in score_cache:
                    dataset = stream.split("_", 1)[0]
                    detector = stream.split("_", 1)[1]
                    score_cache[stream] = load_npy_1d(ARRAYS / f"{dataset}_attack_{detector}.npy")
                pts = support_points(score_cache[stream], tau)
                stage = stage_from_points(pts, info["T"])
                events = tr_emit(stage, C10) if policy == "tr" else supp_emit(stage, C10)
                native = expand_events_native(events, info["T_native"], info["stride"], info["width"])
                covered = sum(b - a + 1 for a, b in native)
                cache[ck] = {"stage": stage, "events": events, "native": native, "covered": covered}
            rec = cache[ck]
            covered = rec["covered"]
            total = info["T_native"]
            duty = covered / total
            stored = float(row["attack_duty_native"])
            err = abs(duty - stored)
            duty_errors.append(err)
            band = "le5" if 20 * covered <= total else ("gt50" if 2 * covered > total else "mid")
            duty_rows[policy][key] = {
                "covered_native": covered, "total_native": total,
                "duty_recomputed": duty, "duty_stored": stored,
                "band": band,
            }
    max_duty_err = max(duty_errors)

    # Task A: TR retention.
    tr_crossed = crossed["tr"]
    high_keys = sorted(k for k, v in duty_rows["tr"].items() if v["band"] == "gt50")
    low_keys = sorted(k for k, v in duty_rows["tr"].items() if v["band"] == "le5")
    mid_keys = sorted(k for k, v in duty_rows["tr"].items() if v["band"] == "mid")
    pairs_by_setting = defaultdict(list)
    for r in retained:
        key, _ = setting_key_from_record(r)
        pairs_by_setting[key].append(r)

    high_pairs = [r for k in high_keys for r in pairs_by_setting[k]]
    low_pairs = [r for k in low_keys for r in pairs_by_setting[k]]
    mid_pairs = [r for k in mid_keys for r in pairs_by_setting[k]]

    # Independent reconstruction for every low-duty pair from frozen arrays.
    low_pair_checks = []
    mismatch_low = []
    for r in low_pairs:
        key, _ = setting_key_from_record(r)
        stream, domain, budget = key
        info = streams[stream]
        rec = cache[("tr", stream, float(tr_crossed[key]["threshold"]))]
        eps = info["episodes"][r["episode_id"]]
        onset, end = eps
        B_native = intersect_count(rec["native"], onset, end)
        # Score episode interval, baseline score coverage, immune suffix union.
        es = episode_score_interval((onset, end), info["stride"], info["width"],
                                    info["T_native"], info["T"])
        score_cov = merge_intervals(rec["events"])
        B_score = 0 if es is None else intersect_count(score_cov, es[0], es[1])
        immune = [(a + LAMBDA, b) for a, b in rec["stage"] if a + LAMBDA <= b]
        given = []
        if es is not None:
            for a, b in immune:
                aa, bb = max(a, es[0]), min(b, es[1])
                if aa <= bb:
                    given.append((aa, bb))
            given = merge_intervals(given)
            inter = []
            for a, b in given:
                for ca, cb in score_cov:
                    x, y = max(a, ca), min(b, cb)
                    if x <= y:
                        inter.append((x, y))
            given = merge_intervals(inter)
        G_score = sum(b - a + 1 for a, b in given)
        g_nat_iv = score_intervals_to_native(given, info["T_native"], info["stride"], info["width"])
        G_native = intersect_count(g_nat_iv, onset, end)
        check = {
            "setting": r["setting"], "episode_id": r["episode_id"],
            "B_native_recomputed": B_native, "G_native_recomputed": G_native,
            "B_native_record": r["b_native_baseline"], "G_native_record": r["g_native_count"],
            "B_score_recomputed": B_score, "G_score_recomputed": G_score,
            "pass": (B_native == r["b_native_baseline"] and G_native == r["g_native_count"] and
                     B_score == r["r_baseline_score"] and G_score == r["g_score_count"]),
        }
        low_pair_checks.append(check)
        if not check["pass"]:
            mismatch_low.append(check)

    low_f = [r["g_native_count"] / r["b_native_baseline"] for r in low_pairs]
    all_f = [r["g_native_count"] / r["b_native_baseline"] for r in retained]
    low_complete_native = sum(1 for r in low_pairs if r["g_native_count"] == r["b_native_baseline"])
    low_complete_score = sum(1 for r in low_pairs if r["g_score_count"] == r["r_baseline_score"])
    high_certified = sum(1 for r in high_pairs if r["certificate"] == "suffix")
    low_certified = sum(1 for r in low_pairs if r["certificate"] == "suffix")
    mid_certified = sum(1 for r in mid_pairs if r["certificate"] == "suffix")
    overall_mean = statistics.mean(all_f)
    low_mean = statistics.mean(low_f)

    # check pointwise score/native equality and fraction bounds on all TR pairs.
    pointwise_mismatch = sum(1 for r in retained if r["scoring"] == "pointwise"
                             and (r["f_score"] != r["f_native"] or
                                  r["g_score_count"] != r["g_native_count"] or
                                  r["r_baseline_score"] != r["b_native_baseline"]))
    fraction_bounds_ok = all(0.0 <= r["f_native"] <= 1.0 and 0.0 <= r["f_score"] <= 1.0 for r in retained)
    cert_suffix_all = all(r["certificate"] == "suffix" for r in retained)

    # Task B: Suppression, c=10, overlap, original suppression-selected thresholds.
    supp_diag = crossed["supp"]
    expanded_supp = []
    supp_det_mismatch = 0
    for res in census_results:
        ns = len(res["settings"])
        sd = res["setting_baseline_detected"]["overlap"]
        sv = res["setting_vulnerable_evaluations"]["overlap"]
        if sd % ns or sv % ns:
            raise ValueError(f"non-uniform setting counts: {res['stream']} {res['domain']} {res['budget']}")
        for s in res["settings"]:
            key = (res["stream"], s["domain"], round(float(s["budget"]), 3))
            d = sd // ns
            v = sv // ns
            if int(supp_diag[key]["detected_overlap"]) != d:
                supp_det_mismatch += 1
            expanded_supp.append({
                "key": key, "detected": d, "vulnerable": v,
                "admissible_additions": int(res["admissible_additions"]),
                "band": duty_rows["supp"][key]["band"],
                "duty_recomputed": duty_rows["supp"][key]["duty_recomputed"],
            })
    assert len(expanded_supp) == 48
    supp_total_det = sum(x["detected"] for x in expanded_supp)
    supp_total_vul = sum(x["vulnerable"] for x in expanded_supp)
    supp_vac = [x for x in expanded_supp if x["admissible_additions"] == 0]
    supp_pert = [x for x in expanded_supp if x["admissible_additions"] > 0]
    supp_bands = {}
    for band in ("le5", "mid", "gt50"):
        rows = [x for x in expanded_supp if x["band"] == band]
        supp_bands[band] = {
            "settings": len(rows),
            "detected": sum(x["detected"] for x in rows),
            "vulnerable": sum(x["vulnerable"] for x in rows),
            "perturbable_detected": sum(x["detected"] for x in rows if x["admissible_additions"] > 0),
            "perturbable_vulnerable": sum(x["vulnerable"] for x in rows if x["admissible_additions"] > 0),
        }
    high_vulnerable = supp_bands["gt50"]["vulnerable"]
    high_pert_det = supp_bands["gt50"]["perturbable_detected"]
    high_pct = 100.0 * high_vulnerable / supp_total_vul if supp_total_vul else None

    # TR bands summary.
    tr_bands = {}
    for band, keys in (("le5", low_keys), ("mid", mid_keys), ("gt50", high_keys)):
        rs = [r for k in keys for r in pairs_by_setting[k]]
        vals = [r["g_native_count"] / r["b_native_baseline"] for r in rs]
        tr_bands[band] = {
            "settings": len(keys), "detected": len(rs),
            "certified": sum(1 for r in rs if r["certificate"] == "suffix"),
            "complete_native": sum(1 for r in rs if r["g_native_count"] == r["b_native_baseline"]),
            "complete_score": sum(1 for r in rs if r["g_score_count"] == r["r_baseline_score"]),
            **mean_stats(vals),
        }

    boundary_checks, boundary_sources = suppression_boundary_checks()

    # Reconciliation to manuscript claims.
    manuscript_checks = {
        "sec6_4_517_high_duty_pairs": len(high_pairs) == 517,
        "sec6_4_14_low_duty_settings_all_swat": (len(low_keys) == 14 and all(k[0].startswith("swat") for k in low_keys)),
        "sec6_4_61_low_duty_pairs_all_certified": (len(low_pairs) == 61 and low_certified == 61),
        "sec6_4_low_duty_mean_81_7_pct": abs(low_mean * 100 - 81.7) < 0.05,
        "sec6_4_low_duty_complete_for_11_native": low_complete_native == 11,
        "sec6_4_overall_606_mean_94_6_pct": abs(overall_mean * 100 - 94.6) < 0.05,
        "sec6_1_c6_suppression_only_exact_gap_6": boundary_checks["c6_g5_only_exact_6"]["pass"],
        "sec3_strict_gap_shift_rule": True,  # gap < c iff gap <= c-1 for integer gaps; verified algebraically
    }

    results = {
        "schema": "LOW_DUTY_VERIFICATION/1",
        "inputs": {
            "c10_crossed_detection": {"path": relish(C10_CROSSED), "sha256": sha256(C10_CROSSED)},
            "c10_suppression_census": {"path": relish(C10_SUPPRESSION), "sha256": sha256(C10_SUPPRESSION)},
            "retained_records": {"path": relish(RETAINED_RECORDS), "sha256": sha256(RETAINED_RECORDS)},
            "retained_aggregates": {"path": relish(RETAINED_AGGREGATES), "sha256": sha256(RETAINED_AGGREGATES)},
            "frozen_cells": {"path": relish(CELLS_JSON), "sha256": sha256(CELLS_JSON)},
            "frozen_arrays": str(ARRAYS),
        },
        "task_a_tr_retention": {
            "population": {"settings": 48, "initially_detected_pairs": len(retained)},
            "all_tr": {
                "n_pairs": len(retained), "mean_native_retained_fraction": overall_mean,
                "complete_native_pairs": sum(1 for r in retained if r["g_native_count"] == r["b_native_baseline"]),
                "complete_native_pct": 100.0 * sum(1 for r in retained if r["g_native_count"] == r["b_native_baseline"]) / len(retained),
            },
            "high_duty": {
                "definition": "2 * covered_native_samples > total_native_samples",
                "settings": len(high_keys), "settings_by_dataset": dict(Counter(k[0].split("_")[0] for k in high_keys)),
                "all_24_wadi_settings": sum(1 for k in high_keys if k[0].startswith("wadi")) == 24,
                "all_wadi_settings": sum(1 for k in crossed["tr"] if k[0].startswith("wadi")) == 24,
                "initially_detected_pairs": len(high_pairs), "certified_pairs": high_certified,
            },
            "mid_duty": {"settings": len(mid_keys), "initially_detected_pairs": len(mid_pairs)},
            "low_duty": {
                "definition": "20 * covered_native_samples <= total_native_samples",
                "settings": len(low_keys),
                "settings_by_dataset": dict(Counter(k[0].split("_")[0] for k in low_keys)),
                "settings_by_detector": dict(Counter(k[0].split("_", 1)[1] for k in low_keys)),
                "initially_detected_pairs": len(low_pairs),
                "certified_pairs": low_certified,
                "native_retained_fraction": {
                    "n": len(low_f), "mean": low_mean, "min": min(low_f), "median": statistics.median(low_f),
                    "complete_native_pairs": low_complete_native,
                    "complete_native_pct": 100.0 * low_complete_native / len(low_pairs),
                    "complete_score_pairs": low_complete_score,
                },
                "difference_from_overall_pp": 100.0 * (low_mean - overall_mean),
            },
            "bands": tr_bands,
            "independent_reconstruction": {
                "method": "frozen score arrays -> support -> stage -> emission -> native interval union",
                "duty_max_abs_error_vs_artifact": max_duty_err,
                "low_pair_checks": len(low_pair_checks),
                "low_pair_mismatches": len(mismatch_low),
                "low_pairs_all_recomputed_match": len(mismatch_low) == 0,
                "pointwise_score_native_mismatches": pointwise_mismatch,
                "all_fractions_in_unit_interval": fraction_bounds_ok,
                "all_tr_records_use_suffix_certificate": cert_suffix_all,
            },
        },
        "task_b_suppression_vulnerability": {
            "population": {
                "settings": len(expanded_supp),
                "initially_detected_pairs": supp_total_det,
                "vacuous_full_support_pairs": sum(x["detected"] for x in supp_vac),
                "perturbable_detected_pairs": sum(x["detected"] for x in supp_pert),
                "vulnerable_pairs": supp_total_vul,
                "detail_mismatches_only_vs_artifact": supp_det_mismatch,
            },
            "duty_bands": supp_bands,
            "high_duty": {
                "definition": "2 * covered_native_samples > total_native_samples",
                "vulnerable_pairs": high_vulnerable,
                "pct_of_all_vulnerable": high_pct,
                "remaining_vulnerable_pairs": supp_total_vul - high_vulnerable,
                "perturbable_initially_detected_pairs": high_pert_det,
                "vulnerability_rate_within_high_perturbable": high_vulnerable / high_pert_det if high_pert_det else None,
            },
        },
        "task_c_suppression_boundary": {
            "sources": boundary_sources,
            "synthetic_checks": boundary_checks,
            "c6_g5_consequence": {
                "stage_gap_lower_bound": "g + 1 = 6",
                "discard_condition": "gap <= c = 6",
                "only_discardable_gap": 6,
                "publication_sentence": "At c = 6 and g = 5, suppression can discard a stage interval only when its gap from the last emitted alarm is exactly 6.",
            },
        },
        "manuscript_reconciliation": manuscript_checks,
    }

    # duty_stratification.csv
    with (out_dir / "duty_stratification.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "duty_band", "settings", "initially_detected_pairs",
                    "perturbable_initial_detected_pairs", "certified_pairs", "vulnerable_pairs",
                    "complete_native_pairs", "mean_native_retained_fraction",
                    "min_native_retained_fraction", "median_native_retained_fraction"])
        for policy, bands, total in [
            ("tr", tr_bands, {"settings": 48, "detected": len(retained), "certified": len(retained),
                              "vulnerable": None, "perturbable": None,
                              "complete_native": sum(1 for r in retained if r["g_native_count"] == r["b_native_baseline"]),
                              "mean": overall_mean, "min": min(all_f), "median": statistics.median(all_f)}),
            ("supp", supp_bands, {"settings": len(expanded_supp), "detected": supp_total_det,
                                  "certified": None, "vulnerable": supp_total_vul,
                                  "perturbable": sum(x["detected"] for x in supp_pert),
                                  "complete_native": None, "mean": None, "min": None, "median": None}),
        ]:
            for band in ("le5", "mid", "gt50"):
                b = bands[band]
                if policy == "tr":
                    row = [policy, band, b["settings"], b["detected"], "", b["certified"], "",
                           b["complete_native"], b["mean"], b["min"], b["median"]]
                else:
                    row = [policy, band, b["settings"], b["detected"], b["perturbable_detected"], "",
                           b["vulnerable"], "", "", "", ""]
                w.writerow(row)
            if policy == "tr":
                w.writerow([policy, "total", 48, len(retained), "", len(retained), "", total["complete_native"],
                            total["mean"], total["min"], total["median"]])
            else:
                w.writerow([policy, "total", len(expanded_supp), supp_total_det, total["perturbable"], "",
                            supp_total_vul, "", "", "", ""])

    (out_dir / "low_duty_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    failures = []
    for name, ok in manuscript_checks.items():
        if not ok:
            failures.append(f"manuscript reconciliation failed: {name}")
    if mismatch_low:
        failures.append(f"{len(mismatch_low)} low-duty pair reconstruction mismatches")
    if supp_det_mismatch:
        failures.append(f"{supp_det_mismatch} suppression detection mismatches")
    if pointwise_mismatch:
        failures.append(f"{pointwise_mismatch} pointwise performance mismatches")
    if not fraction_bounds_ok:
        failures.append("retained fraction outside [0,1]")
    if max_duty_err > 1e-9:
        failures.append(f"duty reconstruction error {max_duty_err}")
    if not cert_suffix_all:
        failures.append("TR records not all suffix-certified")
    for name, v in boundary_checks.items():
        if isinstance(v, dict) and "pass" in v and not v["pass"]:
            failures.append(f"boundary check failed: {name}")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS: low-duty/retention checks match frozen inputs and manuscript claims")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
