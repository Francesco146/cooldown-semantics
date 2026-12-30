"""c = 6 comparison: suppression versus TR at their own independently selected thresholds.

Both policies are recalibrated at c = 6 (no c = 10 threshold is reused). The TR
figures here are **measured at c = 6** with `run_c6_tr_vulnerability.py`, not
inherited from the c = 10 B1 flip classification, which does not apply at a
different cooldown width.

Two populations are reported, as at c = 10:

* **own population** — each policy's baseline-detected episode-setting
  evaluations at its own selected threshold;
* **common population** — evaluations detected by both policies at their
  respective selected thresholds.

Strata: all 48 settings, the settings that admit at least one addition, and the
settings that admit none (vacuous for single additions).

The threshold source for each policy is its own c = 6 calibration row, so a
setting appears once per policy with that policy's own threshold. Comparisons
across the two policies are therefore exposure comparisons between different
operating points, not controlled fixed-threshold policy effects.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

RULES = ("overlap", "strict", "near30")
STRATA = ("all_settings", "admits_additions", "no_admissible_addition")


def load_treatment(path, c):
    """Load a treatment artifact, checking its recorded cooldown width.

    The census records `c` once in `params`; the TR scan records it per row. Both
    are accepted, and a mismatch is an error rather than a silent filter.
    """
    doc = json.loads(Path(path).read_text())
    recorded = doc.get("c", doc.get("params", {}).get("c"))
    if recorded != c:
        raise SystemExit(f"{path} records c={recorded}, expected {c}")
    rows = doc["results"]
    for row in rows:
        if "c" in row and row["c"] != c:
            raise SystemExit(f"{path} mixes cooldown widths")
    return doc, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=int, default=6)
    parser.add_argument("--supp", type=Path, required=True)
    parser.add_argument("--tr", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-prefix", default="c6_tr_comparison")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    c = args.c

    supp_doc, supp_rows = load_treatment(args.supp, c)
    tr_doc, tr_rows = load_treatment(args.tr, c)

    # A census row is one unique threshold group; every logical setting in
    # `settings` shares its support, alarms and episode verdicts, so each
    # setting carries the group's figures (episode-setting unit).
    supp = {}
    for g in supp_rows:
        for st in g["settings"]:
            supp[(g["stream"], st["domain"], float(st["budget"]))] = g
    tr = {(g["stream"], g["domain"], float(g["budget"])): g for g in tr_rows}
    if set(supp) != set(tr):
        raise SystemExit(f"setting mismatch: {sorted(set(supp) ^ set(tr))[:5]}")

    blank = dict.fromkeys(
        ("tr_detected", "supp_detected", "common_detected", "tr_own_vulnerable",
         "supp_own_vulnerable", "tr_vulnerable_in_common", "supp_vulnerable_in_common"), 0)
    totals = {rule: dict(blank) for rule in RULES}
    stratified = {s: {rule: dict(blank) for rule in RULES} for s in STRATA}
    stratum_settings = {s: 0 for s in STRATA}

    out_rows = []
    for key in sorted(supp):
        s, t = supp[key], tr[key]
        stratum = ("no_admissible_addition" if s["admissible_additions"] == 0
                   else "admits_additions")
        stratum_settings["all_settings"] += 1
        stratum_settings[stratum] += 1
        for rule in RULES:
            tr_det = set(t["group_baseline_detected_ids"][rule])
            supp_det = set(s["group_baseline_detected_ids"][rule])
            tr_v = set(t["group_vulnerable_episode_ids"][rule])
            supp_v = set(s["group_vulnerable_episode_ids"][rule])
            if not tr_v <= tr_det or not supp_v <= supp_det:
                raise SystemExit(f"vulnerable not detected at {key} {rule}")
            common = tr_det & supp_det
            out_rows.append({
                "stream": key[0], "domain": key[1], "budget": key[2], "rule": rule,
                "stratum": stratum,
                "supp_admissible_additions": s["admissible_additions"],
                "tr_threshold": t["threshold"], "supp_threshold": s["threshold"],
                "tr_detected": len(tr_det), "supp_detected": len(supp_det),
                "common_detected": len(common),
                "tr_own_vulnerable": len(tr_v), "supp_own_vulnerable": len(supp_v),
                "tr_vulnerable_in_common": len(tr_v & common),
                "supp_vulnerable_in_common": len(supp_v & common),
                "tr_max_simultaneous_loss": t["group_max_simultaneous_episode_loss"][rule],
                "supp_max_simultaneous_loss": s["group_max_simultaneous_episode_loss"][rule],
            })
            for bucket in (totals[rule], stratified["all_settings"][rule],
                           stratified[stratum][rule]):
                bucket["tr_detected"] += len(tr_det)
                bucket["supp_detected"] += len(supp_det)
                bucket["common_detected"] += len(common)
                bucket["tr_own_vulnerable"] += len(tr_v)
                bucket["supp_own_vulnerable"] += len(supp_v)
                bucket["tr_vulnerable_in_common"] += len(tr_v & common)
                bucket["supp_vulnerable_in_common"] += len(supp_v & common)

    out_dir = args.out_dir
    csv_path = out_dir / f"{args.out_prefix}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "c": c,
        "rows": len(out_rows),
        "settings": len(supp),
        "count_unit": "episode_setting_evaluation",
        "stratum_settings": stratum_settings,
        "thresholds": "each policy at its own independently selected c = 6 threshold",
        "tr_source": "measured at c = 6 by run_c6_tr_vulnerability.py (not the c = 10 record)",
        "empty_support_groups": sum(1 for g in supp_rows if g["admissible_additions"] == 0),
        "totals": totals,
        "stratified": stratified,
    }
    json_path = out_dir / f"{args.out_prefix}.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
