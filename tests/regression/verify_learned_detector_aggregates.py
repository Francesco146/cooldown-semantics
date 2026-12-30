#!/usr/bin/env python3
"""Dataset-free aggregate checks for the learned-detector reproduction.

Reads only the distributed per-setting CSVs (no TensorFlow, raw iTrust records,
frozen score arrays, or trained weights).  It checks that the independently
reproduced AE/CNN runs and the supplied reference CSV aggregate to the reported
architecture-specific populations and that no denominator is incomplete.

Exit status: 0 = PASS, 1 = discrepancy, 2 = NOT RUN (distributed CSVs absent).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "results" / "learned_detectors" / "learned_detector_reproduction.csv"
REF = ROOT / "results" / "learned_detectors" / "learned_detector_reference.csv"
if not REPRO.exists():
    print("NOT RUN: results/learned_detectors/learned_detector_reproduction.csv not found")
    raise SystemExit(2)
if not REF.exists():
    print("NOT RUN: results/learned_detectors/learned_detector_reference.csv not found")
    raise SystemExit(2)

# Expected aggregates: (tr_detected_overlap, tr_certified,
# suppression vulnerable overlap, settings admitting additions,
# suppression detected overlap in admitting settings).
EXPECTED_REPRO = {
    "AE::2021::10": (275, 275, 74, 8, 89),
    "AE::2021::6": (275, 275, 103, 8, 119),
    "AE::2022::10": (308, 308, 116, 7, 140),
    "AE::2022::6": (308, 308, 92, 7, 118),
    "AE::2023::10": (313, 313, 92, 7, 118),
    "AE::2023::6": (313, 313, 94, 8, 149),
    "CNN::2021::10": (267, 267, 74, 6, 91),
    "CNN::2021::6": (267, 267, 96, 6, 114),
}
EXPECTED_REF = {
    "AE::10": (259, 259, 83, 7, 117),
    "AE::6": (259, 259, 104, 7, 117),
    "CNN::10": (278, 278, 51, 5, 65),
    "CNN::6": (278, 278, 60, 6, 74),
    "COMBINED::10": (537, 537, 134, 12, 182),
    "COMBINED::6": (537, 537, 164, 13, 191),
}

DOMAINS = {"exhaustive", "published_grid"}
BUDGETS = {"0.1", "0.2", "0.5", "1.0"}
SETTINGS_PER_RUN = 8


def I(value):
    s = "" if value is None else str(value).strip()
    if s in ("", "None"):
        return 0
    if "?" in s:
        raise ValueError(f"incomplete denominator: {value!r}")
    return int(float(s))


def aggregate(rows, with_seed: bool):
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        det = r["detector"]
        c = int(float(r["cooldown"]))
        if with_seed:
            key = (det, int(float(r["seed"])), c)
        else:
            key = (det, c)
        g = out[key]
        g["settings"] += 1
        g["tr_detected_overlap"] += I(r.get("tr_detected_overlap"))
        g["tr_certified"] += I(r.get("tr_certified"))
        g["supp_vulnerable_overlap"] += I(r.get("supp_vulnerable_overlap"))
        if I(r.get("supp_admissible")) > 0:
            g["settings_supp_admitting"] += 1
            g["supp_detected_overlap_admitting"] += I(r.get("supp_detected_overlap"))
    result = {}
    for k, g in sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))):
        result["::".join(map(str, k))] = g
    if not with_seed:
        comb = defaultdict(lambda: defaultdict(int))
        for (det, c), g in out.items():
            for field, value in g.items():
                comb[c][field] += value
        for c, g in comb.items():
            result[f"COMBINED::{c}"] = g
    return result


def tuple_of(g):
    return (
        g["tr_detected_overlap"],
        g["tr_certified"],
        g["supp_vulnerable_overlap"],
        g["settings_supp_admitting"],
        g["supp_detected_overlap_admitting"],
    )


failures = []
audit = {}

repro = list(csv.DictReader(REPRO.open()))
ref = list(csv.DictReader(REF.open()))

# --- structural checks on the reproduction CSV ---
if len(repro) != 128:
    failures.append(f"reproduction CSV has {len(repro)} rows, expected 128")
exp_runs = {
    (det, seed, c, ds)
    for det, seeds in (("AE", ("2021", "2022", "2023")), ("CNN", ("2021",)))
    for seed in seeds
    for c in ("10", "6")
    for ds in ("swat", "wadi")
}
seen_runs = defaultdict(int)
keys = set()
for r in repro:
    if r.get("seed") != "2021" and r["detector"] == "CNN":
        failures.append(f"unexpected non-primary CNN seed: {r['seed']}")
    k = (r["detector"], r["seed"], r["cooldown"], r["dataset"], r["domain"], r["budget"])
    if k in keys:
        failures.append(f"duplicate setting row: {k}")
    keys.add(k)
    seen_runs[(r["detector"], r["seed"], r["cooldown"], r["dataset"])] += 1
    if r["domain"] not in DOMAINS or r["budget"] not in BUDGETS:
        failures.append(f"unexpected domain/budget: {k}")
    if r["feasible"] == "True":
        for f in ("tr_detected_overlap", "tr_certified", "supp_vulnerable_overlap",
                  "supp_admissible", "supp_detected_overlap"):
            if str(r.get(f, "")).strip() in ("", "None"):
                failures.append(f"missing {f} in feasible row {k}")
    if I(r.get("tr_certified")) > I(r.get("tr_detected_overlap")):
        failures.append(f"TR certified exceeds detected in {k}")
    if I(r.get("supp_admissible")) > 0:
        if I(r.get("supp_vulnerable_overlap")) > I(r.get("supp_detected_overlap")):
            failures.append(f"suppression vulnerable exceeds detected in {k}")
    if "?" in str(r.get("supp_vulnerable_overlap", "")) or "?" in str(r.get("supp_detected_overlap", "")):
        failures.append(f"incomplete denominator in {k}")
if seen_runs != {k: SETTINGS_PER_RUN for k in exp_runs}:
    missing = sorted(set(exp_runs) - set(seen_runs))
    bad_counts = {k: v for k, v in seen_runs.items() if v != SETTINGS_PER_RUN}
    if missing:
        failures.append(f"missing runs: {missing}")
    if bad_counts:
        failures.append(f"runs without {SETTINGS_PER_RUN} settings: {bad_counts}")

# --- structural checks on the reference CSV ---
if len(ref) != 64:
    failures.append(f"reference CSV has {len(ref)} rows, expected 64")
ref_keys = set()
ref_runs = defaultdict(int)
for r in ref:
    k = (r["detector"], r["cooldown"], r["dataset"], r["domain"], r["budget"])
    if k in ref_keys:
        failures.append(f"duplicate reference setting row: {k}")
    ref_keys.add(k)
    ref_runs[(r["detector"], r["cooldown"], r["dataset"])] += 1
if len(ref_runs) != 8 or any(v != SETTINGS_PER_RUN for v in ref_runs.values()):
    failures.append(f"reference run layout unexpected: {dict(ref_runs)}")

# --- aggregate comparisons ---
ours = aggregate(repro, with_seed=True)
audit["reproduction"] = {}
for key, exp in EXPECTED_REPRO.items():
    if key not in ours:
        failures.append(f"missing reproduction aggregate {key}")
        continue
    got = tuple_of(ours[key])
    audit["reproduction"][key] = got
    if got != exp:
        failures.append(f"reproduction {key}: {got} != expected {exp}")

refagg = aggregate(ref, with_seed=False)
audit["reference"] = {}
for key, exp in EXPECTED_REF.items():
    if key not in refagg:
        failures.append(f"missing reference aggregate {key}")
        continue
    got = tuple_of(refagg[key])
    audit["reference"][key] = got
    if got != exp:
        failures.append(f"reference {key}: {got} != expected {exp}")

# --- combined equals sum of architecture rows ---
for c in (10, 6):
    ae = tuple_of(refagg[f"AE::{c}"])
    cnn = tuple_of(refagg[f"CNN::{c}"])
    comb = tuple_of(refagg[f"COMBINED::{c}"])
    if comb != tuple(a + b for a, b in zip(ae, cnn)):
        failures.append(f"COMBINED::{c} != AE::{c} + CNN::{c}")

print("Learned-detector aggregate audit")
print("  reproduction runs:", len(seen_runs), "settings:", len(repro))
for k in sorted(audit.get("reproduction", {})):
    print(f"    {k}: TR {audit['reproduction'][k][0]}/{audit['reproduction'][k][1]}, "
          f"suppression {audit['reproduction'][k][2]}/{audit['reproduction'][k][4]} "
          f"({audit['reproduction'][k][3]} admitting settings)")
print("  reference runs:", len(ref_runs), "settings:", len(ref))
for k in sorted(audit.get("reference", {})):
    print(f"    {k}: TR {audit['reference'][k][0]}/{audit['reference'][k][1]}, "
          f"suppression {audit['reference'][k][2]}/{audit['reference'][k][4]} "
          f"({audit['reference'][k][3]} admitting settings)")

if failures:
    print("FAIL:")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("PASS: learned-detector reproduction and reference aggregates match the reported populations")
