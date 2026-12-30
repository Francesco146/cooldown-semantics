#!/usr/bin/env python3
"""Compute arbitrary-addition retained-coverage fractions for TR and coalescing.

For every initially overlap-detected pair (cooldown width x policy x setting x
episode), using the calibrated diagonal thresholds and the frozen attack arrays:

  B_score(e) = C_TR(X) intersection E(e)     (originally covered score positions)
  G_score(e) = certified retained subset     (masking-immune suffix certificate for
                                              TR; coverage monotonicity for coalescing)
  f_score(e) = |G_score(e)| / |B_score(e)|

and the native-sample analogue with G_native obtained by expanding the immune
score positions and intersecting with the episode. Per-pair fractions are the
unit of analysis; aggregate statistics are over pairs, never ratios of pooled
totals. Suppression (c > g) has no established arbitrary-addition coverage
certificate and is reported separately as a vacuity split with no retained
fraction.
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

from cooldown_semantics.eventizer.suppression_reference import stage_from_points
from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS
from cooldown_semantics.robustness import retention as R

POLICIES = ("tr", "coal", "supp")
WIDTHS = (10, 6)


def load_diagonals(path):
    out = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("diagonal", "")).strip().lower() != "true":
                continue
            key = (row["stream"], row["domain"], float(row["budget"]))
            out[(key, row["policy"])] = row
    return out


def all_settings(cells_by_stream):
    keys = []
    for stream, info in cells_by_stream.items():
        for domain in ("exhaustive", "published_grid"):
            for budget in (0.1, 0.2, 0.5, 1.0):
                keys.append((stream, domain, budget))
    return sorted(keys)


def cells_by_stream(cells):
    out = {}
    for cell in cells:
        c = dict(cell)
        c["dataset"] = c["stream"].split("_")[0]
        c["detector"] = c["stream"].split("_", 1)[1]
        c["scoring"] = "windowed" if c["stride"] > 1 or c["width"] > 1 else "pointwise"
        out[c["stream"]] = c
    return out


def compute(cells_doc, arrays_dir, detection_dir):
    cells = cells_by_stream(cells_doc)
    records = []
    suppression = {}
    population_check = {"widths": {}}
    scores_cache = {}
    support_cache = {}
    events_cache = {}

    def scores_of(stream):
        if stream not in scores_cache:
            dataset, detector, _, _ = STREAM_SPECS[stream]
            scores_cache[stream] = list(
                __import__("numpy").load(arrays_dir / f"{dataset}_attack_{detector}.npy")
            )
        return scores_cache[stream]

    def support_stage(stream, tau):
        key = (stream, tau)
        if key not in support_cache:
            info = cells[stream]
            pts = R.support_points(scores_of(stream), tau)
            support_cache[key] = (pts, stage_from_points(pts, info["T"], R.D, R.G, R.M))
        return support_cache[key]

    def events_of(stream, tau, policy, width):
        key = (stream, tau, policy, width)
        if key not in events_cache:
            _pts, stage = support_stage(stream, tau)
            events_cache[key] = (stage, R.emit_policy(policy, stage, width))
        return events_cache[key]

    settings_keys = all_settings(cells)
    for width in WIDTHS:
        diag = load_diagonals(detection_dir / f"c{width}_crossed_detection.csv")
        wk = {"width": width, "policies": {}, "detected_mismatches": 0,
              "detected_total": 0, "artifact_detected_total": 0,
              "r_vs_detected_mismatches": 0, "suffix_outside_coverage": 0}
        for policy in POLICIES:
            det_count = 0
            art_count = 0
            for key in settings_keys:
                stream, domain, budget = key
                info = cells[stream]
                row = diag.get((key, policy))
                if row is None:
                    raise KeyError(f"missing diagonal row {width} {key} {policy}")
                tau = float(row["threshold"])
                stage, events = events_of(stream, tau, policy, width)
                cov = R.merge_intervals(events)
                native_events = R.native_intervals(events, info["T_native"], info["stride"], info["width"])
                art_ids = set()
                if row.get("detected_ids_overlap"):
                    art_ids = {int(x) for x in str(row["detected_ids_overlap"]).split(";") if x}
                art_count += len(art_ids)
                det_local = 0
                for ep in info["episodes"]:
                    eid = int(ep["episode_id"])
                    onset, end = int(ep["start"]), int(ep["end"])
                    es = R.episode_score_interval((onset, end), info["stride"], info["width"],
                                                  info["T_native"], info["T"])
                    r = 0 if es is None else R.intersect_count(cov, es[0], es[1])
                    detected_native = R.overlaps_episode(native_events, (onset, end), "overlap")
                    detected_score = (r >= 1)
                    if detected_native != detected_score:
                        wk["r_vs_detected_mismatches"] += 1
                    detected = detected_score
                    if detected != (eid in art_ids):
                        wk["detected_mismatches"] += 1
                    if not detected:
                        continue
                    det_local += 1
                    det_count += 1
                    if policy == "supp":
                        continue
                    if es is None:
                        B_score = 0
                        G_score = 0
                        g_iv = []
                    else:
                        lo, hi = es
                        B_score = r
                        if policy == "tr":
                            suf, L = R.masking_immune_suffixes(stage, width, R.G)
                            giv = []
                            for a, b in suf:
                                aa, bb = max(a, lo), min(b, hi)
                                if aa <= bb:
                                    giv.append((aa, bb))
                            giv = R.merge_intervals(giv)
                            raw_count = sum(b - a + 1 for a, b in giv)
                            inter = []
                            for a, b in giv:
                                for ca, cb in cov:
                                    x, y = max(a, ca), min(b, cb)
                                    if x <= y:
                                        inter.append((x, y))
                            inter = R.merge_intervals(inter)
                            G_score = sum(b - a + 1 for a, b in inter)
                            if G_score != raw_count:
                                wk["suffix_outside_coverage"] += 1
                            g_iv = inter
                        else:
                            G_score = B_score
                            g_iv = R.merge_intervals(
                                [(max(a, lo), min(b, hi)) for a, b in cov
                                 if max(a, lo) <= min(b, hi)]
                            )
                    f_score = (G_score / B_score) if B_score else None
                    nat_cov = R.merge_intervals(native_events)
                    B_native = R.intersect_count(nat_cov, onset, end)
                    if policy == "tr":
                        g_nat_iv = R.union_native_from_score_intervals(
                            g_iv, info["T_native"], info["stride"], info["width"]
                        )
                        G_native = R.intersect_count(g_nat_iv, onset, end)
                    else:
                        G_native = B_native
                    f_native = (G_native / B_native) if B_native else None
                    records.append({
                        "width": width, "policy": policy,
                        "stream": stream, "dataset": info["dataset"], "detector": info["detector"],
                        "scoring": info["scoring"], "domain": domain, "budget": budget,
                        "setting": f"{stream}::{domain}::B={budget}", "episode_id": eid,
                        "threshold": tau,
                        "lambda_c": width - R.G - 1 if width - R.G - 1 > 0 else 0,
                        "r_baseline_score": B_score,
                        "g_score_count": G_score, "f_score": f_score,
                        "b_native_baseline": B_native, "g_native_count": G_native,
                        "f_native": f_native,
                        "complete_score": bool(G_score == B_score and B_score > 0),
                        "complete_native": bool(G_native == B_native and B_native > 0),
                        "certificate": "suffix" if policy == "tr" else "coverage_monotone",
                        "episode_start": onset, "episode_end": end,
                    })
            art_count_total = art_count
            wk["detected_total"] += det_count
            wk["artifact_detected_total"] += art_count_total
            if policy == "supp":
                vac_pairs = 0
                pert_pairs = 0
                for key in settings_keys:
                    stream, domain, budget = key
                    info = cells[stream]
                    row = diag.get((key, policy))
                    tau = float(row["threshold"])
                    pts, _stage = support_stage(stream, tau)
                    full = (len(pts) == info["T"])
                    art_ids = {int(x) for x in str(row.get("detected_ids_overlap") or "").split(";") if x}
                    if full:
                        vac_pairs += len(art_ids)
                    else:
                        pert_pairs += len(art_ids)
                suppression[str(width)] = {
                    "detected_overlap_pairs": art_count_total,
                    "vacuous_full_support_pairs": vac_pairs,
                    "perturbable_pairs": pert_pairs,
                    "certificate_status": "no established non-vacuous arbitrary-addition coverage certificate (c > g)",
                    "guaranteed_retained_fraction": None,
                    "note": ("Absence of an established certificate is not evidence of actual coverage loss; "
                             "vacuous full-support pairs are reported separately and carry no robustness evidence."),
                }
            wk["policies"][policy] = {
                "detected_pairs_recomputed": det_count,
                "artifact_detected_pairs": art_count_total,
            }
        population_check["widths"][str(width)] = wk
    return records, suppression, population_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--detection-dir", type=Path, default=ROOT / "results" / "detection",
                        help="directory with c10_crossed_detection.csv and c6_crossed_detection.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells_doc = load_cells(args.cells)
    records, suppression, popcheck = compute(cells_doc, args.arrays_dir, args.detection_dir)

    (args.out_dir / "retained_records.json").write_text(json.dumps({
        "schema": "RETAINED_RECORDS/1",
        "count": len(records),
        "definitions": {
            "B_score": "C_TR(X) intersection E(e), score positions",
            "G_score": "certified retained score positions (TR suffix certificate; coalescing coverage monotonicity)",
            "f_score": "|G_score|/|B_score|",
            "B_native": "native baseline coverage intersect episode (distinct native samples)",
            "G_native": "native coverage guaranteed by immune score positions intersect episode",
            "f_native": "|G_native|/|B_native|",
        },
        "records": records,
    }, separators=(",", ":")) + "\n", encoding="utf-8")
    fields = list(records[0].keys())
    with (args.out_dir / "retained_records.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    agg = {"schema": "RETAINED_AGGREGATES/1", "overall": {}, "breakdowns": {},
           "suppression": suppression, "population_check": popcheck}

    def add_stats(block, recs):
        for metric in ("f_score", "f_native"):
            vals = [r[metric] for r in recs if r[metric] is not None]
            block[metric] = R.summary_stats(vals)
        block["n_pairs"] = len(recs)

    for width in WIDTHS:
        agg["overall"][str(width)] = {}
        for policy in ("tr", "coal"):
            recs = [r for r in records if r["width"] == width and r["policy"] == policy]
            block = {"policy": policy, "n_pairs": len(recs)}
            add_stats(block, recs)
            agg["overall"][str(width)][policy] = block
            agg.setdefault("ecdf", {}).setdefault(str(width), {})[policy] = {
                "f_score": R.ecdf_points([r["f_score"] for r in recs]),
                "f_native": R.ecdf_points([r["f_native"] for r in recs]),
            }
            for dim in ("dataset", "detector", "scoring"):
                vals = sorted({r[dim] for r in recs})
                b = {}
                for v in vals:
                    sub = [r for r in recs if r[dim] == v]
                    b[str(v)] = {"n_pairs": len(sub),
                                 "f_score": R.summary_stats([r["f_score"] for r in sub]),
                                 "f_native": R.summary_stats([r["f_native"] for r in sub])}
                agg["breakdowns"].setdefault(str(width), {}).setdefault(policy, {})[dim] = b
    with (args.out_dir / "retained_ecdf.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["width", "policy", "metric", "value", "count_cum", "fraction_cum"])
        for width in WIDTHS:
            for policy in ("tr", "coal"):
                for metric in ("f_score", "f_native"):
                    pts = R.ecdf_points([r[metric] for r in records
                                         if r["width"] == width and r["policy"] == policy])
                    for p in pts:
                        writer.writerow([width, policy, metric, p["value"], p["count_cum"], p["fraction_cum"]])
    (args.out_dir / "retained_aggregates.json").write_text(json.dumps(agg, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "suppression_status.json").write_text(json.dumps(suppression, indent=1) + "\n", encoding="utf-8")
    print("records", len(records))
    for width in WIDTHS:
        for policy in ("tr", "coal"):
            print(width, policy, agg["overall"][str(width)][policy]["f_score"])
            print(width, policy, "native", agg["overall"][str(width)][policy]["f_native"])
    print("suppression", json.dumps(suppression, indent=1))
    print("popcheck", json.dumps(popcheck, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
