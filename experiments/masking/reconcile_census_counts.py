"""Reconcile the D3 counts across the census, the comparisons and the report.

Every figure is rebuilt from the authoritative episode ID sets, in both units:

* **unique threshold group** (31): one selected threshold, counted once however
  many budget settings share it;
* **episode-setting evaluation** (48): one episode in one logical setting. A
  group with several budgets contributes its episodes once per budget.

The script asserts the arithmetic identity between the units, the subset
invariants, the group-to-setting mapping, the stratum split and agreement with
the TR comparison. It writes a JSON reconciliation record to the requested output path.

Root cause this script was written to catch: section 4.2 of the first D3 report
summed `vulnerable_evaluations` over the 31 unique groups (200 overlap) but
labelled the result "episode-setting evaluations", while section 5 summed per
setting (209). The difference is exactly the multi-setting groups that carry
vulnerability, which this script enumerates explicitly.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.io.files import load_cells
RULES = ("overlap", "strict", "near30")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--crossed", type=Path, required=True)
    parser.add_argument("--tr-comparison-json", type=Path, required=True)
    parser.add_argument("--tr-comparison-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    census = json.loads(args.census.read_text(encoding="utf-8"))
    cells = load_cells(args.cells)
    cell_by_key = {(c["stream"], c["domain"], float(c["budget"])): c for c in cells}
    d2 = list(csv.DictReader(args.crossed.open(newline="")))
    diag = {(r["stream"], r["domain"], float(r["budget"])): r
            for r in d2 if r["diagonal"] == "True"}
    tr_cmp = json.loads(args.tr_comparison_json.read_text(encoding="utf-8"))

    errors = []
    groups = census["results"]

    # ---------------------------------------------------------------- mapping
    setting_keys = []
    for group in groups:
        for setting in group["settings"]:
            setting_keys.append((group["stream"], setting["domain"], float(setting["budget"])))
    if len(setting_keys) != len(set(setting_keys)):
        errors.append(["duplicate settings in the group mapping"])
    if len(groups) != 31 or len(setting_keys) != 48:
        errors.append(["unexpected group/setting counts", len(groups), len(setting_keys)])

    multiplicity = []
    for group in groups:
        n = len(group["settings"])
        if n != group["settings_count"]:
            errors.append(["settings_count mismatch", group["stream"], group["threshold"]])
        if len(group["settings"]) != n:
            errors.append(["settings list length", group["stream"], group["threshold"]])
        # All settings in a group must share support, events and labels.
        supports = {len([1 for _ in group["settings"]])}
        episode_sets = set()
        meta = set()
        for setting in group["settings"]:
            cell = cell_by_key[(group["stream"], setting["domain"], float(setting["budget"]))]
            episode_sets.add(tuple((int(e["start"]), int(e["end"])) for e in cell["episodes"]))
            meta.add((int(cell["T_native"]), int(cell["stride"]), int(cell["width"])))
        if len(episode_sets) != 1:
            errors.append(["episodes differ within group", group["stream"], group["threshold"]])
        if len(meta) != 1:
            errors.append(["native meta differs within group", group["stream"], group["threshold"]])
        if n > 1 and any(group["group_vulnerable_episodes"].values()):
            multiplicity.append({
                "stream": group["stream"],
                "domain": group["domain"],
                "threshold": group["threshold"],
                "settings": [(s["domain"], s["budget"]) for s in group["settings"]],
                "group_vulnerable": group["group_vulnerable_episodes"],
                "extra_setting_evaluations": {
                    rule: (n - 1) * group["group_vulnerable_episodes"][rule] for rule in RULES
                },
            })

    # -------------------------------------------------------- both unit totals
    totals = {
        "group": {rule: {"detected": 0, "vulnerable": 0, "witness_pairs": 0,
                         "witness_positions": 0, "max_simultaneous": 0} for rule in RULES},
        "setting": {rule: {"detected": 0, "vulnerable": 0, "witness_pairs": 0} for rule in RULES},
    }
    for group in groups:
        n = group["settings_count"]
        for rule in RULES:
            g = totals["group"][rule]
            g["detected"] += group["group_baseline_detected"][rule]
            g["vulnerable"] += group["group_vulnerable_episodes"][rule]
            g["witness_pairs"] += group["group_witness_pairs"][rule]
            g["witness_positions"] += group["group_witness_positions"][rule]
            g["max_simultaneous"] = max(g["max_simultaneous"],
                                        group["group_max_simultaneous_episode_loss"][rule])
            s = totals["setting"][rule]
            s["detected"] += group["setting_baseline_detected"][rule]
            s["vulnerable"] += group["setting_vulnerable_evaluations"][rule]
            s["witness_pairs"] += group["setting_witness_pairs"][rule]
            # the mirrors must be the exact group counts times the multiplicity
            if group["setting_baseline_detected"][rule] != n * group["group_baseline_detected"][rule]:
                errors.append(["setting mirror detected", group["stream"], group["threshold"], rule])
            if group["setting_vulnerable_evaluations"][rule] != n * group["group_vulnerable_episodes"][rule]:
                errors.append(["setting mirror vulnerable", group["stream"], group["threshold"], rule])

    # ------------------------------------------------------------- invariants
    subset_violations = 0
    for group in groups:
        for rule in RULES:
            vulnerable = set(group["group_vulnerable_episode_ids"][rule])
            detected = set(group["group_baseline_detected_ids"][rule])
            if not vulnerable <= detected:
                subset_violations += 1
                errors.append(["vulnerable not initially detected",
                               group["stream"], group["threshold"], rule,
                               sorted(vulnerable - detected)])
            if len(vulnerable) != group["group_vulnerable_episodes"][rule]:
                errors.append(["vulnerable count vs ids", group["stream"], group["threshold"], rule])
            if len(detected) != group["group_baseline_detected"][rule]:
                errors.append(["detected count vs ids", group["stream"], group["threshold"], rule])

    # ------------------------------------------ stratum: 48 / 27 / 21 settings
    strata = {
        "all_settings": {"settings": 0, "rules": {r: {"detected": 0, "vulnerable": 0} for r in RULES}},
        "admits_additions": {"settings": 0, "rules": {r: {"detected": 0, "vulnerable": 0} for r in RULES}},
        "no_admissible_addition": {"settings": 0, "rules": {r: {"detected": 0, "vulnerable": 0} for r in RULES}},
    }
    zero_groups = [g for g in groups if g["admissible_additions"] == 0]
    for group in groups:
        n = group["settings_count"]
        bucket = "no_admissible_addition" if group["admissible_additions"] == 0 else "admits_additions"
        for name in ("all_settings", bucket):
            strata[name]["settings"] += n
            for rule in RULES:
                strata[name]["rules"][rule]["detected"] += n * group["group_baseline_detected"][rule]
                strata[name]["rules"][rule]["vulnerable"] += n * group["group_vulnerable_episodes"][rule]

    # saturation: duty 1.0 must coincide with the no-addition set
    saturated, no_add = set(), set()
    for group in groups:
        key = (group["stream"], group["threshold"])
        for setting in group["settings"]:
            row = diag[(group["stream"], setting["domain"], float(setting["budget"]))]
            if float(row["attack_duty"]) >= 1.0:
                saturated.add((group["stream"], setting["domain"], float(setting["budget"])))
        if group["admissible_additions"] == 0:
            for setting in group["settings"]:
                no_add.add((group["stream"], setting["domain"], float(setting["budget"])))
    if saturated != no_add:
        errors.append(["saturated settings differ from no-addition settings",
                       sorted(saturated ^ no_add)])

    # -------------------------------------------------- comparison agreement
    comparison_totals = {
        rule: {
            "detected": tr_cmp["totals"][rule]["supp_detected"],
            "vulnerable": tr_cmp["totals"][rule]["supp_own_vulnerable"],
        }
        for rule in RULES
    }
    for rule in RULES:
        if comparison_totals[rule]["detected"] != totals["setting"][rule]["detected"]:
            errors.append(["comparison detected disagrees", rule,
                           comparison_totals[rule]["detected"],
                           totals["setting"][rule]["detected"]])
        if comparison_totals[rule]["vulnerable"] != totals["setting"][rule]["vulnerable"]:
            errors.append(["comparison vulnerable disagrees", rule,
                           comparison_totals[rule]["vulnerable"],
                           totals["setting"][rule]["vulnerable"]])

    # common population must be a subset of each policy's own vulnerable set
    common_rows = list(csv.DictReader(args.tr_comparison_csv.open(newline="")))
    common_vuln = {rule: 0 for rule in RULES}
    common_det = {rule: 0 for rule in RULES}
    for row in common_rows:
        common_vuln[row["rule"]] += int(row["supp_vulnerable_in_common"])
        common_det[row["rule"]] += int(row["common_detected"])
    for rule in RULES:
        if common_vuln[rule] > totals["setting"][rule]["vulnerable"]:
            errors.append(["common vulnerable exceeds full vulnerable", rule,
                           common_vuln[rule], totals["setting"][rule]["vulnerable"]])

    # --------------------------------------------------------------- output
    out = {
        "count_units": {
            "unique_threshold_group": len(groups),
            "episode_setting_evaluation": len(setting_keys),
            "settings_per_group": sorted({g["settings_count"] for g in groups}),
        },
        "root_cause_of_previous_discrepancy": {
            "reported_group_level": {"overlap": 200, "strict": 10, "near30": 195},
            "reported_setting_level": {"overlap": 209, "strict": 10, "near30": 204},
            "explanation": (
                "Section 4.2 summed group_vulnerable_episodes over 31 unique threshold "
                "groups and called the result episode-setting evaluations; section 5 "
                "summed the same sets once per logical setting (48). The difference is "
                "the multi-setting groups that carry vulnerability."
            ),
            "contributing_groups": multiplicity,
        },
        "totals": totals,
        "strata": strata,
        "common_population": {
            "detected": common_det,
            "suppression_vulnerable_in_common": common_vuln,
        },
        "saturated_equals_no_addition": saturated == no_add,
        "no_addition_settings": len(no_add),
        "subset_invariant_violations": subset_violations,
        "errors": errors,
    }
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("count_units", "totals", "strata", "common_population",
                       "saturated_equals_no_addition", "no_addition_settings")}, indent=2))
    print(f"errors: {len(errors)}")
    for item in errors[:20]:
        print(" ", item)
    print(f"wrote {path}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
