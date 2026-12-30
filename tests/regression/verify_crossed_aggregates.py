#!/usr/bin/env python3
"""Dataset-free aggregate checks for the December 2026 verification results.

This script does not read raw iTrust data, frozen score arrays, or TensorFlow.
It only cross-checks the distributed CSV/JSON evidence against the reported
aggregate counts. It is an aggregation audit, not an independent recomputation
(the independent recomputation is experiments/detection/verify_crossed_claims.py and
experiments/retention/verify_low_duty.py, both requiring authorized frozen inputs).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RULES = ("overlap", "strict", "near30")
POLICIES = ("tr", "coal", "supp")
EXPECTED = {
    "diagonal": {
        10: {"tr": (606, 156, 606), "coal": (611, 142, 611), "supp": (850, 73, 850)},
        6: {"tr": (606, 156, 606), "coal": (611, 155, 611), "supp": (779, 99, 780)},
    },
    "at_tr_threshold": {
        10: {"tr": (606, 156, 606), "coal": (606, 150, 606), "supp": (492, 151, 492)},
        6: {"tr": (606, 156, 606), "coal": (606, 156, 606), "supp": (562, 156, 562)},
    },
    "equal": {10: (18, 159, 120, 0), 6: (28, 279, 198, 0)},
}

failures = []
audit = {}

for c in (10, 6):
    rows = list(csv.DictReader(open(ROOT / "results" / "detection" / f"c{c}_crossed_detection.csv")))
    lookup = {(r["stream"], r["domain"], float(r["budget"]), r["threshold_source"], r["policy"]): r for r in rows}

    for label, source in (("diagonal", None), ("at_tr_threshold", "tr")):
        got = {}
        for pol in POLICIES:
            vals = []
            for rule in RULES:
                total = 0
                for r in rows:
                    if source is None:
                        if r["threshold_source"] != pol or r["policy"] != pol:
                            continue
                    else:
                        if r["threshold_source"] != source or r["policy"] != pol:
                            continue
                    total += int(r.get(f"detected_{rule}") or 0)
                vals.append(total)
            got[pol] = tuple(vals)
            if got[pol] != EXPECTED[label][c][pol]:
                failures.append(f"c={c} {label} {pol}: {got[pol]} != expected {EXPECTED[label][c][pol]}")
        audit[f"c{c}_{label}"] = got

    # exact threshold equality from stored diagonal rows
    eq_keys = []
    for key in sorted({(r["stream"], r["domain"], float(r["budget"])) for r in rows}):
        rows_diag = [next((r for r in rows if (r["stream"], r["domain"], float(r["budget"])) == key
                           and r["threshold_source"] == pol and r["policy"] == pol), None)
                     for pol in POLICIES]
        if any(r is None for r in rows_diag):
            failures.append(f"c={c} {key}: missing diagonal row")
            continue
        ts = [r["threshold"] for r in rows_diag]
        if len(set(ts)) == 1:
            eq_keys.append(key)
            for rule in RULES:
                ids = [r.get(f"detected_ids_{rule}", "") for r in rows_diag]
                if len(set(ids)) != 1:
                    failures.append(f"c={c} {key} {rule}: detected IDs differ at equal threshold")
    overlap_det = 0
    for key in eq_keys:
        r = next(r for r in rows if (r["stream"], r["domain"], float(r["budget"])) == key
                 and r["threshold_source"] == "tr" and r["policy"] == "tr")
        overlap_det += len([x for x in r.get("detected_ids_overlap", "").split(";") if x])
    eq_set = set(eq_keys)
    census = json.loads((ROOT / "results" / "masking" / f"c{c}_suppression_census.json").read_text())["results"]
    supp_vul = 0
    for row in census:
        for setting in row.get("settings", []):
            k = (row["stream"], setting["domain"], float(setting["budget"]))
            if k in eq_set:
                supp_vul += len(row["group_vulnerable_episode_ids"]["overlap"])
    tr_rows = json.loads((ROOT / "results" / "masking" / f"c{c}_tr_vulnerability.json").read_text())["results"]
    tr_vul = 0
    for row in tr_rows:
        k = (row["stream"], row["domain"], float(row["budget"]))
        if k in eq_set:
            tr_vul += len(row.get("group_vulnerable_episode_ids", {}).get("overlap", []))
    got_eq = (len(eq_keys), overlap_det, supp_vul, tr_vul)
    if got_eq != EXPECTED["equal"][c]:
        failures.append(f"c={c} equal-threshold aggregate {got_eq} != expected {EXPECTED['equal'][c]}")
    audit[f"c{c}_equal"] = {"settings": len(eq_keys), "overlap_detected": overlap_det,
                             "suppression_vulnerable": supp_vul, "tr_vulnerable": tr_vul}

# Low-duty distributed aggregate file (if present in this layout)
ld_path = ROOT / "results" / "retention" / "low_duty_results.json"
if ld_path.exists():
    ld = json.loads(ld_path.read_text())
    checks = {
        "low_duty_settings": ld.get("task_a_tr_retention", {}).get("low_duty", {}).get("settings") == 14,
        "low_duty_pairs": ld.get("task_a_tr_retention", {}).get("low_duty", {}).get("initially_detected_pairs") == 61,
        "low_duty_mean": abs(ld.get("task_a_tr_retention", {}).get("low_duty", {}).get("native_retained_fraction", {}).get("mean", 0) - 0.8174071190014706) < 1e-12,
        "overall_pairs": ld.get("task_a_tr_retention", {}).get("all_tr", {}).get("n_pairs") == 606,
        "overall_complete_native": ld.get("task_a_tr_retention", {}).get("all_tr", {}).get("complete_native_pairs") == 440,
        "overall_mean": abs(ld.get("task_a_tr_retention", {}).get("all_tr", {}).get("mean_native_retained_fraction", 0) - 0.9458382388036617) < 1e-12,
        "supp_le5": ld.get("task_b_suppression_vulnerability", {}).get("duty_bands", {}).get("le5", {}).get("vulnerable") == 8,
        "supp_le5_detected": ld.get("task_b_suppression_vulnerability", {}).get("duty_bands", {}).get("le5", {}).get("detected") == 30,
        "all_manuscript_reconciliation": all(ld.get("manuscript_reconciliation", {}).values()),
    }
    for k, v in checks.items():
        if not v:
            failures.append(f"low-duty aggregate check failed: {k}")
    audit["low_duty"] = checks
else:
    audit["low_duty"] = "NOT RUN: results/retention/low_duty_results.json not found"
    print("NOT RUN: results/retention/low_duty_results.json not found")

# Selective nominal support density (<1%) and the separate attack-side duty grouping.
for c, cal_name, expected_sel, expected_duty in (
    (10, "c10_common_three_policy_calibration.json", (20, 204, 153), (7, 30, 8)),
    (6, "c6_three_policy_calibration.json", (28, 301, 223), (9, 35, 6)),
):
    cal = json.loads((ROOT / "results" / "calibration" / cal_name).read_text())["records"]
    densities = {
        (r["stream"], r["domain"], float(r["budget"])): float(r["support_density"])
        for r in cal if r["policy"] == "supp"
    }
    census_c = json.loads(
        (ROOT / "results" / "masking" / f"c{c}_suppression_census.json").read_text()
    )["results"]

    def aggregate(predicate):
        selected = []
        for rec in census_c:
            keys = [(rec["stream"], s["domain"], float(s["budget"]))
                    for s in rec.get("settings", [])]
            flags = [predicate(rec, key) for key in keys]
            if any(flags) and not all(flags):
                failures.append(f"c={c}: partial threshold group selection")
            if flags and all(flags):
                selected.append(rec)
        return (
            sum(len(r.get("settings", [])) for r in selected),
            sum(int(r["setting_baseline_detected"]["overlap"]) for r in selected),
            sum(int(r["setting_vulnerable_evaluations"]["overlap"]) for r in selected),
        )

    got_sel = aggregate(lambda _r, key: key in densities and densities[key] < 0.01)
    if got_sel != expected_sel:
        failures.append(f"c={c} selective nominal-support-density aggregate {got_sel} != expected {expected_sel}")
    got_duty = aggregate(lambda r, _key: float(r["baseline_duty_native"]) <= 0.05)
    if got_duty != expected_duty:
        failures.append(f"c={c} attack-side-duty aggregate {got_duty} != expected {expected_duty}")
    audit[f"c{c}_selective"] = {
        "nominal_support_density_lt_1pct": got_sel,
        "attack_side_duty_le_5pct": got_duty,
    }

selective_record_path = ROOT / "results" / "masking" / "selective_support_vulnerability.json"
if selective_record_path.exists():
    selective_record = json.loads(selective_record_path.read_text())
    for c, want in ((10, (20, 204, 153)), (6, (28, 301, 223))):
        block = selective_record["widths"][str(c)]["selective"]
        got = (block["settings"], block["detected_overlap_pairs"], block["vulnerable_overlap_pairs"])
        if got != want:
            failures.append(f"c={c} selective_support_vulnerability.json {got} != expected {want}")
    audit["selective_record"] = selective_record.get("schema")
else:
    failures.append("results/masking/selective_support_vulnerability.json missing")

print(json.dumps(audit, indent=2))
if failures:
    print("FAIL:")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("PASS: distributed December 2026 aggregates match the reported counts")
