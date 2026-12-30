#!/usr/bin/env python3
"""Reconcile TR/coalescing strict-matching disagreements at selected thresholds.

Reads the authoritative crossed-detection records
(``results/detection/c10_crossed_detection.csv`` and
``results/detection/c6_crossed_detection.csv``)
and computes aggregate counts for settings with different vs coincident
selected thresholds and for all settings. Each policy is evaluated at each
distinct selected threshold; no recalibration is performed.

No raw arrays or instance-level perturbation data are needed: the script uses
the recorded ``detected_ids_strict`` columns. Output contains aggregate counts
only.
"""
from __future__ import annotations

import argparse
import csv
import sys
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
POPULATIONS = (
    ("different_selected_thresholds", False),
    ("coincident_selected_thresholds", True),
)


def parse_ids(value):
    return {int(x) for x in (value or "").split(";") if x}


def load_rows(path):
    rows = list(csv.DictReader(path.open(newline="")))
    by_setting = defaultdict(dict)
    for row in rows:
        key = (row["stream"], row["domain"], float(row["budget"]))
        by_setting[key][(row["threshold_source"], row["policy"])] = row
    return by_setting


def analyze_width(c, results_dir):
    by_setting = load_rows(results_dir / f"c{c}_crossed_detection.csv")
    stats = {}
    pairs_by_population = {}
    pairs_all = set()
    for name, want_same in POPULATIONS:
        settings = 0
        comparisons = 0
        episode_comparisons = 0
        tr_only = 0
        coal_only = 0
        triples = 0
        pairs = set()
        for key, row_map in sorted(by_setting.items()):
            t_tr = float(row_map[("tr", "tr")]["threshold"])
            t_coal = float(row_map[("coal", "coal")]["threshold"])
            same = abs(t_tr - t_coal) <= 1e-12
            if same != want_same:
                continue
            settings += 1
            sources = ["tr"] if same else ["tr", "coal"]
            for source in sources:
                r_tr = row_map[(source, "tr")]
                r_coal = row_map[(source, "coal")]
                if abs(float(r_tr["threshold"]) - float(r_coal["threshold"])) > 1e-12:
                    raise ValueError(f"threshold mismatch for {key}, source {source}")
                comparisons += 1
                episode_comparisons += int(r_tr["episode_count"])
                tr_ids = parse_ids(r_tr["detected_ids_strict"])
                coal_ids = parse_ids(r_coal["detected_ids_strict"])
                only_tr = tr_ids - coal_ids
                only_coal = coal_ids - tr_ids
                tr_only += len(only_tr)
                coal_only += len(only_coal)
                triples += len(only_tr) + len(only_coal)
                for episode in only_tr | only_coal:
                    pair = (c,) + key + (episode,)
                    pairs.add(pair)
                    pairs_all.add(pair)
        stats[name] = {
            "settings": settings,
            "distinct_threshold_comparisons": comparisons,
            "episode_setting_threshold_comparisons": episode_comparisons,
            "tr_only_strict": tr_only,
            "coalescing_only_strict": coal_only,
            "distinct_disagreeing_episode_setting_pairs": len(pairs),
            "disagreeing_episode_setting_threshold_triples": triples,
        }
        pairs_by_population[name] = pairs

    stats["all_settings"] = {
        "settings": sum(stats[name]["settings"] for name, _ in POPULATIONS),
        "distinct_threshold_comparisons": sum(
            stats[name]["distinct_threshold_comparisons"] for name, _ in POPULATIONS
        ),
        "episode_setting_threshold_comparisons": sum(
            stats[name]["episode_setting_threshold_comparisons"] for name, _ in POPULATIONS
        ),
        "tr_only_strict": sum(stats[name]["tr_only_strict"] for name, _ in POPULATIONS),
        "coalescing_only_strict": sum(
            stats[name]["coalescing_only_strict"] for name, _ in POPULATIONS
        ),
        "distinct_disagreeing_episode_setting_pairs": len(pairs_all),
        "disagreeing_episode_setting_threshold_triples": sum(
            stats[name]["disagreeing_episode_setting_threshold_triples"] for name, _ in POPULATIONS
        ),
    }
    return stats, pairs_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "detection",
                        help="directory containing c10_crossed_detection.csv and c6_crossed_detection.csv")
    parser.add_argument("--out", type=Path, default=None,
                        help="optional output JSON path; nothing is written if omitted")
    args = parser.parse_args()

    per_width = {}
    all_pairs = set()
    for c in (10, 6):
        per_width[str(c)], pairs = analyze_width(c, args.results_dir)
        all_pairs |= pairs

    combined = {}
    for name in (
        "different_selected_thresholds",
        "coincident_selected_thresholds",
        "all_settings",
    ):
        combined[name] = {
            key: sum(per_width[str(c)][name][key] for c in (10, 6))
            for key in per_width["10"][name]
            if not key.startswith("distinct_disagreeing_")
        }
        combined[name]["distinct_disagreeing_episode_setting_pairs"] = (
            sum(
                1
                for pair in all_pairs
                if (pair[0] == 10 and name == "all_settings")
                or (pair[0] == 6 and name == "all_settings")
            )
            if name == "all_settings"
            else sum(
                per_width[str(c)][name]["distinct_disagreeing_episode_setting_pairs"]
                for c in (10, 6)
            )
        )

    result = {
        "provenance": {
            "script": "experiments/detection/reconcile_strict_matching.py",
            "sources": [
                "c10_crossed_detection.csv",
                "c6_crossed_detection.csv",
            ],
            "selected_thresholds": "diagonal rows (threshold_source == policy) in the crossed-detection records",
            "strict_rule": "strict post-onset matching: alarm start at or after episode onset",
            "definitions": {
                "setting": "score stream + candidate domain + event budget (and cooldown width c)",
                "distinct_threshold_comparison": "one distinct selected threshold per setting; when TR and coalescing select the same threshold, counted once",
                "episode_setting_pair": "episode in a setting, counted once even if it disagrees at both thresholds",
                "episode_setting_threshold_triple": "episode in a setting at one distinct selected threshold",
            },
        },
        "by_width": per_width,
        "both_widths": combined,
    }
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
