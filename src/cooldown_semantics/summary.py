#!/usr/bin/env python3
"""Derive paper-facing summaries from the distributed reference results.

Every displayed number is computed from the authoritative CSV/JSON records under
the results directory; the script contains no hard-coded results. Expected values
for regression testing are stored separately in ``tests/regression``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from cooldown_semantics.io.paths import locate_results_dir
RULES = ("overlap", "strict", "near30")
POLICIES = ("tr", "coal", "supp")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _crossed(results_dir, c):
    return _rows(Path(results_dir) / "detection" / f"c{c}_crossed_detection.csv")


def threshold_order(results_dir):
    out = {}
    for c in (10, 6):
        rows = _crossed(results_dir, c)
        diag = {}
        for r in rows:
            if r["policy"] == r["threshold_source"] and str(r.get("diagonal", "")).lower() == "true":
                diag[(r["stream"], r["domain"], float(r["budget"]), r["policy"])] = float(r["threshold"])
        settings = sorted({(k[0], k[1], k[2]) for k in diag})
        pairs = {"tr_vs_coal": [0, 0, 0], "supp_vs_tr": [0, 0, 0], "supp_vs_coal": [0, 0, 0]}
        for stream, domain, budget in settings:
            t = {p: diag[(stream, domain, budget, p)] for p in POLICIES}
            for key, a, b in (("tr_vs_coal", "tr", "coal"),
                              ("supp_vs_tr", "supp", "tr"),
                              ("supp_vs_coal", "supp", "coal")):
                if t[a] < t[b]:
                    pairs[key][0] += 1
                elif t[a] == t[b]:
                    pairs[key][1] += 1
                else:
                    pairs[key][2] += 1
        out[c] = pairs
    return out


def detection_totals(results_dir):
    out = {}
    for c in (10, 6):
        rows = _crossed(results_dir, c)
        diag = defaultdict(lambda: {r: 0 for r in RULES})
        at_tr = defaultdict(lambda: {r: 0 for r in RULES})
        for r in rows:
            if r["policy"] == r["threshold_source"]:
                for rule in RULES:
                    diag[r["policy"]][rule] += int(r[f"detected_{rule}"] or 0)
            if r["threshold_source"] == "tr":
                for rule in RULES:
                    at_tr[r["policy"]][rule] += int(r[f"detected_{rule}"] or 0)
        misses = at_tr["tr"]["overlap"] - at_tr["supp"]["overlap"]
        out[c] = {"diagonal": dict(diag), "at_tr_threshold": dict(at_tr),
                  "suppression_misses_at_tr_threshold_overlap": misses}
    return out


def suppression_vulnerability(results_dir):
    out = {}
    for c in (10, 6):
        census = _json(Path(results_dir) / "masking" / f"c{c}_suppression_census.json")["results"]
        pert = [g for g in census if g.get("admissible_additions", 0) > 0]
        row = {"settings_admitting_additions": sum(g["settings_count"] for g in pert)}
        for rule in RULES:
            row[rule] = {
                "vulnerable": sum(g["setting_vulnerable_evaluations"][rule] for g in pert),
                "detected": sum(g["setting_baseline_detected"][rule] for g in pert),
            }
        out[c] = row
    return out


def equal_threshold(results_dir):
    out = {}
    for c in (10, 6):
        rows = _crossed(results_dir, c)
        diag = {}
        for r in rows:
            if r["policy"] == r["threshold_source"] and str(r.get("diagonal", "")).lower() == "true":
                diag[(r["stream"], r["domain"], float(r["budget"]), r["policy"])] = r
        settings = sorted({(k[0], k[1], k[2]) for k in diag})
        eq = [s for s in settings if len({diag[s + (p,)]["threshold"] for p in POLICIES}) == 1]
        overlap_det = 0
        for s in eq:
            ids = [x for x in diag[s + ("tr",)].get("detected_ids_overlap", "").split(";") if x]
            overlap_det += len(ids)
        census = _json(Path(results_dir) / "masking" / f"c{c}_suppression_census.json")["results"]
        eq_set = set(eq)
        supp_vul = 0
        for g in census:
            for st in g.get("settings", []):
                k = (g["stream"], st["domain"], float(st["budget"]))
                if k in eq_set:
                    supp_vul += len(g["group_vulnerable_episode_ids"]["overlap"])
        tr_rows = _json(Path(results_dir) / "masking" / f"c{c}_tr_vulnerability.json")["results"]
        tr_vul = 0
        for row in tr_rows:
            k = (row["stream"], row["domain"], float(row["budget"]))
            if k in eq_set:
                tr_vul += len(row.get("group_vulnerable_episode_ids", {}).get("overlap", []))
        out[c] = {
            "settings": len(eq),
            "overlap_detections": overlap_det,
            "suppression_vulnerable": supp_vul,
            "tr_vulnerable": tr_vul,
        }
    return out


def trunc(values):
    return [round(v, 6) if isinstance(v, float) else v for v in values]


def retention(results_dir):
    agg = _json(Path(results_dir) / "retention" / "retained_aggregates.json")
    status = _json(Path(results_dir) / "retention" / "suppression_status.json")
    low_path = Path(results_dir) / "retention" / "low_duty_results.json"
    low = _json(low_path) if low_path.exists() else None
    out = {"overall": {}, "suppression": status, "low_duty": None}
    for width in ("10", "6"):
        out["overall"][width] = {}
        for policy in ("tr", "coal"):
            block = agg["overall"][width][policy]
            out["overall"][width][policy] = {
                "n_pairs": block["n_pairs"],
                "mean_f_native": block["f_native"]["mean"],
                "mean_f_score": block["f_score"]["mean"],
                "complete_native": block["f_native"]["n_complete"],
                "complete_native_fraction": block["f_native"]["fraction_complete"],
            }
    if low:
        tr = low["task_a_tr_retention"]
        out["low_duty"] = {
            "settings": tr["low_duty"]["settings"],
            "pairs": tr["low_duty"]["initially_detected_pairs"],
            "certified": tr["low_duty"]["certified_pairs"],
            "mean_native_retained_fraction": tr["low_duty"]["native_retained_fraction"]["mean"],
            "complete_native": tr["low_duty"]["native_retained_fraction"]["complete_native_pairs"],
            "overall_pairs": tr["all_tr"]["n_pairs"],
            "overall_mean_native_retained_fraction": tr["all_tr"]["mean_native_retained_fraction"],
            "overall_complete_native": tr["all_tr"]["complete_native_pairs"],
        }
    return out


def _int(value):
    text = "" if value is None else str(value).strip()
    if text in ("", "None"):
        return 0
    return int(float(text))


def learned_detectors(results_dir):
    base = Path(results_dir) / "learned_detectors"
    repro = _rows(base / "learned_detector_reproduction.csv")
    ref = _rows(base / "learned_detector_reference.csv")

    def agg(rows, with_seed):
        buckets = defaultdict(lambda: defaultdict(int))
        for r in rows:
            det = r["detector"]
            c = int(float(r["cooldown"]))
            key = (det, int(float(r["seed"])), c) if with_seed else (det, c)
            b = buckets[key]
            b["settings"] += 1
            b["tr_detected_overlap"] += _int(r.get("tr_detected_overlap"))
            b["tr_certified"] += _int(r.get("tr_certified"))
            b["supp_vulnerable_overlap"] += _int(r.get("supp_vulnerable_overlap"))
            if _int(r.get("supp_admissible")) > 0:
                b["admitting_settings"] += 1
                b["supp_detected_overlap_admitting"] += _int(r.get("supp_detected_overlap"))
        return {k: dict(v) for k, v in buckets.items()}

    out = {"reproduction": {}, "reference": {}}
    ours = agg(repro, True)
    for key in sorted(ours):
        out["reproduction"]["::".join(map(str, key))] = ours[key]
    ref_agg = agg(ref, False)
    for key in sorted(ref_agg):
        out["reference"]["::".join(map(str, key))] = ref_agg[key]
    for width in ("10", "6"):
        primary = [r for r in repro if r["cooldown"] == width and r["seed"] == "2021"
                   and r["detector"] in ("AE", "CNN")]
        out[f"primary_c{width}_tr_detected"] = sum(_int(r["tr_detected_overlap"]) for r in primary)
        out[f"primary_c{width}_tr_certified"] = sum(_int(r["tr_certified"]) for r in primary)
    return out


def sensitivity(results_dir):
    doc = _json(Path(results_dir) / "sensitivity" / "sweep_results.json")
    return [
        {
            "c": p["c"],
            "tr_max_score_loss": p["tr_max_score_loss"],
            "supp_max_score_loss": p["supp_max_score_loss"],
            "tr_max_native_loss": p["tr_max_native_loss"],
            "supp_max_native_loss": p["supp_max_native_loss"],
            "tr_max_labelled_loss": p["tr_max_labelled_loss"],
            "supp_max_labelled_loss": p["supp_max_labelled_loss"],
            "selection_differences_tr_vs_coal": p["selection_differences"],
        }
        for p in doc["profile"]
    ]


def realizability(results_dir):
    doc = _json(Path(results_dir) / "realizability" / "fdi_results_extended.json")
    per = doc["per_setting"]
    return {
        "settings": doc["settings"],
        "groups": doc["groups_count"],
        "admissible_total": sum(int(s["admissible"]) for s in per),
        "realizable_total": sum(int(s["fdi_realizable"]) for s in per),
        "settings_admitting_additions": sum(1 for s in per if int(s["admissible"]) > 0),
        "full_support_settings": sum(1 for s in per if int(s["admissible"]) == 0),
        "all_admissible_additions_realizable": doc["all_admissible_additions_realizable"],
        "exact_support_equality": doc["exact_support_equality"],
    }


def derive(results_dir):
    results_dir = Path(results_dir)
    return {
        "threshold_order": threshold_order(results_dir),
        "detection_totals": detection_totals(results_dir),
        "suppression_vulnerability": suppression_vulnerability(results_dir),
        "equal_threshold": equal_threshold(results_dir),
        "retention": retention(results_dir),
        "learned_detectors": learned_detectors(results_dir),
        "sensitivity": sensitivity(results_dir),
        "realizability": realizability(results_dir),
    }


def render(summary_doc):
    lines = ["Cooldown Policies — paper-facing summary derived from reference results"]
    order = summary_doc["threshold_order"]
    lines.append("")
    lines.append("Table 1 — threshold selection order (lower/equal/higher):")
    for c in (10, 6):
        p = order[c]
        lines.append(f"  c = {c}: TR vs coalescing {p['tr_vs_coal']}; "
                     f"suppression vs TR {p['supp_vs_tr']}; "
                     f"suppression vs coalescing {p['supp_vs_coal']}")
    det = summary_doc["detection_totals"]
    lines.append("")
    lines.append("Table 2 — detected episode-setting pairs at selected thresholds:")
    for c in (10, 6):
        d = det[c]["diagonal"]
        lines.append(f"  c = {c}: " + ", ".join(
            f"{p} {d[p]['overlap']}/{d[p]['strict']}/{d[p]['near30']}" for p in POLICIES))
        lines.append(f"          suppression misses at TR thresholds (overlap): "
                     f"{det[c]['suppression_misses_at_tr_threshold_overlap']}/{d['tr']['overlap']}")
    vul = summary_doc["suppression_vulnerability"]
    lines.append("")
    lines.append("Table 3 — suppression vulnerability in settings admitting additions:")
    for c in (10, 6):
        v = vul[c]
        parts = []
        for rule in RULES:
            n, d = v[rule]["vulnerable"], v[rule]["detected"]
            pct = 100.0 * n / d if d else 0.0
            parts.append(f"{rule} {n}/{d} ({pct:.1f}%)")
        lines.append(f"  c = {c}: {v['settings_admitting_additions']} settings; " + ", ".join(parts))
    eq = summary_doc["equal_threshold"]
    lines.append("")
    lines.append("Equal-selected-threshold comparisons:")
    for c in (10, 6):
        e = eq[c]
        lines.append(f"  c = {c}: {e['settings']} settings, {e['overlap_detections']} overlap detections; "
                     f"suppression vulnerable {e['suppression_vulnerable']}, TR {e['tr_vulnerable']}")
    ret = summary_doc["retention"]
    lines.append("")
    lines.append("TR retention and retained fractions:")
    for width in ("10", "6"):
        tr = ret["overall"][width]["tr"]
        coal = ret["overall"][width]["coal"]
        lines.append(f"  c = {width}: TR pairs {tr['n_pairs']}, complete native {tr['complete_native']}, "
                     f"mean guaranteed native {tr['mean_f_native']:.6f}; "
                     f"coalescing complete native {coal['complete_native']}/{coal['n_pairs']}")
    if ret["low_duty"]:
        ld = ret["low_duty"]
        lines.append(f"  low-duty: {ld['pairs']} pairs, certified {ld['certified']}, mean {ld['mean_native_retained_fraction']:.6f}; "
                     f"overall mean {ld['overall_mean_native_retained_fraction']:.6f}")
    for width in ("10", "6"):
        sup = ret["suppression"][width]
        lines.append(f"  suppression initial detections in admitting settings (c={width}): "
                     f"{sup['perturbable_pairs']} perturbable / {sup['vacuous_full_support_pairs']} vacuous")
    ld_learned = summary_doc["learned_detectors"]
    lines.append("")
    lines.append("Learned detectors (primary seed 2021):")
    for width in ("10", "6"):
        lines.append(f"  c={width} TR certified/detected {ld_learned[f'primary_c{width}_tr_certified']}/"
                     f"{ld_learned[f'primary_c{width}_tr_detected']}")
    for key in sorted(ld_learned["reproduction"]):
        if "::2021::" in key:
            v = ld_learned["reproduction"][key]
            lines.append(f"  {key}: TR {v.get('tr_certified', 0)}/{v.get('tr_detected_overlap', 0)}, "
                         f"suppression vulnerable {v.get('supp_vulnerable_overlap', 0)}/"
                         f"{v.get('supp_detected_overlap_admitting', 0)} "
                         f"({v.get('admitting_settings', 0)} admitting settings)")
    lines.append("  reference populations:")
    for key in sorted(ld_learned["reference"]):
        v = ld_learned["reference"][key]
        lines.append(f"    {key}: TR {v.get('tr_certified', 0)}/{v.get('tr_detected_overlap', 0)}, "
                     f"suppression vulnerable {v.get('supp_vulnerable_overlap', 0)}/"
                     f"{v.get('supp_detected_overlap_admitting', 0)}")
    lines.append("")
    lines.append("Cooldown sensitivity:")
    for p in summary_doc["sensitivity"]:
        lines.append(f"  c={p['c']}: TR max score loss {p['tr_max_score_loss']}, "
                     f"suppression max score loss {p['supp_max_score_loss']}, "
                     f"TR max native loss {p['tr_max_native_loss']}, "
                     f"TR vs coalescing selection differences {p['selection_differences_tr_vs_coal']}")
    rz = summary_doc["realizability"]
    lines.append("")
    lines.append("Detector-input realizability (authoritative 192-setting run):")
    lines.append(f"  {rz['settings']} settings in {rz['groups']} groups; "
                 f"{rz['admissible_total']} admissible = {rz['realizable_total']} realizable; "
                 f"{rz['settings_admitting_additions']} admitting additions, {rz['full_support_settings']} full-support; "
                 f"exact support equality {rz['exact_support_equality']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="reference results directory (default: results/ under the artifact root)")
    parser.add_argument("--json", action="store_true", help="print the derived values as JSON")
    args = parser.parse_args(argv)
    results_dir = locate_results_dir(args.results_dir)
    if not results_dir.is_dir():
        print(f"NOT RUN: reference results directory '{results_dir}' not found. "
              "Run from the extracted artifact directory or pass --results-dir DIR.", file=sys.stderr)
        return 2
    try:
        doc = derive(results_dir)
    except FileNotFoundError as exc:
        print(f"NOT RUN: the reference results are incomplete under '{results_dir}' ({exc}). "
              "Point --results-dir at the artifact's results/ directory.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print(render(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
