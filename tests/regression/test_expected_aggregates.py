#!/usr/bin/env python3
"""Regression check: derived paper aggregates equal the recorded reference values."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.summary import derive

expected = json.loads((ROOT / "tests/regression/expected_aggregates.json").read_text())
doc = derive(ROOT / "results")


def stringify_keys(value):
    if isinstance(value, dict):
        return {str(k): stringify_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [stringify_keys(v) for v in value]
    return value


checks = {
    "threshold_order": stringify_keys(doc["threshold_order"]) == expected["threshold_order"],
    "detection_diagonal": {str(c): doc["detection_totals"][c]["diagonal"] for c in (10, 6)} == expected["detection_diagonal"],
    "detection_at_tr_threshold": {str(c): doc["detection_totals"][c]["at_tr_threshold"] for c in (10, 6)} == expected["detection_at_tr_threshold"],
    "suppression_misses": {str(c): doc["detection_totals"][c]["suppression_misses_at_tr_threshold_overlap"] for c in (10, 6)} == expected["suppression_misses_at_tr_threshold_overlap"],
    "suppression_vulnerability": stringify_keys(doc["suppression_vulnerability"]) == expected["suppression_vulnerability"],
    "equal_threshold": stringify_keys(doc["equal_threshold"]) == expected["equal_threshold"],
    "retention_overall": {
        w: {"tr_n_pairs": doc["retention"]["overall"][w]["tr"]["n_pairs"],
            "tr_mean_f_native": doc["retention"]["overall"][w]["tr"]["mean_f_native"],
            "tr_complete_native": doc["retention"]["overall"][w]["tr"]["complete_native"],
            "coal_complete_native": doc["retention"]["overall"][w]["coal"]["complete_native"],
            "coal_n_pairs": doc["retention"]["overall"][w]["coal"]["n_pairs"]}
        for w in ("10", "6")} == expected["retention_overall"],
    "low_duty": doc["retention"]["low_duty"] == expected["low_duty"],
    "learned_primary": {
        "tr_detected_c10": doc["learned_detectors"]["primary_c10_tr_detected"],
        "tr_certified_c10": doc["learned_detectors"]["primary_c10_tr_certified"],
        "reproduction": doc["learned_detectors"]["reproduction"],
        "reference": doc["learned_detectors"]["reference"],
    } == expected["learned_primary"],
    "sensitivity": doc["sensitivity"] == expected["sensitivity"],
    "realizability": doc["realizability"] == expected["realizability"],
}

failed = [k for k, ok in checks.items() if not ok]
for k, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}  {k}")
if failed:
    print("FAILED:", failed)
    raise SystemExit(1)
print("EXPECTED AGGREGATES: PASS")
