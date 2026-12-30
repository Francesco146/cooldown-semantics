#!/usr/bin/env python3
"""Check the documented input, metadata, documentation, and script contract."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from cooldown_semantics.io.frozen import ARRAY_NAMES
failures = []
def expect(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f" ({detail})" if detail else ""))
    if not ok: failures.append(label)
required = json.loads((ROOT / "configs/datasets/required_inputs.json").read_text())["source_regeneration"]
contract = json.loads((ROOT / "configs/datasets/expected_empirical_artifacts.json").read_text())
sources = contract["source_datasets"]
expect("required source digests match the generator contract", all(any(v["sha256"] == sources[k]["sha256"] and v["size_bytes"] == sources[k]["size_bytes"] for v in required.values()) for k in ("swat_normal", "swat_attack", "wadi_normal", "wadi_attack")))
contract_streams = {Path(s["nominal_file"]).name for s in contract["streams"]} | {Path(s["attack_file"]).name for s in contract["streams"]}
expect("contract lists the twelve score arrays", contract_streams == set(ARRAY_NAMES), f"{len(contract_streams)} names")
expect("generator and frozen configs exist", all((ROOT / p).is_file() for p in ["src/cooldown_semantics/detectors/baseline_scores.py", "configs/datasets/swat_config_frozen_v7.json", "configs/datasets/wadi_config_frozen_v1_1.json"]))
meta = ROOT / "results" / "metadata"
for name in ("cells.json", "matching_cell_summary.csv", "STRICT_FLIP_CLASSIFICATION.csv", "PRE_SWEEP_FIX_CHECKSUMS.json", "field_units.json"):
    expect(f"reference metadata present: {name}", (meta / name).is_file())
cells = json.loads((meta / "cells.json").read_text())
expect("cells.json has 48 cells and frozen parameters", len(cells["cells"]) == 48 and cells["params"] == {"d": 2, "g": 5, "m": 2, "c": 10, "mu": 1})
expect("cells.json covers 6 streams x 2 domains x 4 budgets", len({(c["stream"], c["domain"], float(c["budget"])) for c in cells["cells"]}) == 48)
required_docs = ["README.md", "LICENSE", "CITATION.cff", "pyproject.toml", "docs/REPRODUCE.md", "docs/DATA.md", "docs/METHODOLOGY.md", "docs/RESULTS.md", "docs/VALIDATION.md", "docs/ENVIRONMENT.md", "docs/PROVENANCE.md", "docs/LEARNED_DETECTORS.md", "docs/REALIZABILITY.md"]
missing_docs = [d for d in required_docs if not (ROOT / d).is_file()]
expect("required reviewer documentation present", not missing_docs, ", ".join(missing_docs))
required_scripts = ["scripts/verify.sh", "scripts/paper_summary.py", "scripts/generate_scores.py", "scripts/check_manifest.py", "experiments/calibration/calibrate_suppression_c10.py", "experiments/calibration/calibrate_three_policies_c6.py", "experiments/detection/crossed_detection_c10.py", "experiments/masking/census_suppression.py", "experiments/retention/compute_retained_fractions.py", "experiments/retention/verify_low_duty.py", "experiments/realizability/verify_realizability_extended.py", "experiments/sensitivity/cooldown_sweep.py", "experiments/learned_detectors/evaluate_all.py"]
missing_scripts = [s for s in required_scripts if not (ROOT / s).is_file()]
expect("documented workflow scripts exist", not missing_scripts, ", ".join(missing_scripts))
absolute_markers = ["/Users/", "~/Downloads", "C:\\"]
offenders = []
for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "experiments").rglob("*.py")) + list((ROOT / "tests").rglob("*.py")) + list((ROOT / "docs").glob("*.md")):
    if path == Path(__file__).resolve():
        continue
    text = path.read_text(errors="ignore")
    for token in absolute_markers:
        if token in text: offenders.append((path.relative_to(ROOT).as_posix(), token))
expect("no absolute local paths in public code/docs", not offenders, str(offenders[:4]))
if failures:
    print("INPUT CONTRACT: FAIL"); raise SystemExit(1)
print("INPUT CONTRACT: PASS")
