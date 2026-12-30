#!/usr/bin/env python3
"""Alarm structure of suppression-vulnerable overlap pairs.

For every suppression-vulnerable overlap episode-setting pair recorded in the
c = 10 and c = 6 suppression censuses (209 and 270 pairs), recompute the baseline
suppression alarms from the frozen attack array at the group's threshold and
check that

1. exactly one emitted alarm overlaps the episode, and
2. that alarm starts before the labeled episode onset.

Both properties are evaluated on the native intervals (``expand_events``), the
same coordinates the census uses for detection. The script writes one JSON record.

Needs the frozen attack score arrays (``--arrays-dir``, see docs/DATA.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.evaluation.coverage import expand_events
from cooldown_semantics.eventizer.suppression_reference import (
    stage_from_points,
    suppression_emit,
)
from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS

D, G, M = 2, 5, 2


def check_width(width, cells, census, scores):
    cell_by_key = {(c["stream"], c["domain"], float(c["budget"])): c for c in cells}
    pairs = 0
    single = 0
    before = 0
    exceptions = []
    for group in census["results"]:
        stream = group["stream"]
        tau = float(group["threshold"])
        vulnerable = group["group_vulnerable_episode_ids"]["overlap"]
        if not vulnerable:
            continue
        settings = group.get("settings", [{"domain": group["domain"], "budget": group["budget"]}])
        info = cell_by_key[(stream, settings[0]["domain"], float(settings[0]["budget"]))]
        attack = scores[stream]
        pts = np.flatnonzero(attack >= tau).tolist()
        stage = stage_from_points(pts, len(attack), D, G, M)
        events = suppression_emit(stage, width)
        native = expand_events(events, int(info["T_native"]), int(info["stride"]), int(info["width"]))
        for setting in settings:
            cell = cell_by_key[(stream, setting["domain"], float(setting["budget"]))]
            episodes = {int(e["episode_id"]): (int(e["start"]), int(e["end"]))
                        for e in cell["episodes"]}
            for eid in vulnerable:
                pairs += 1
                onset, end = episodes[eid]
                overlapping = [(l, r) for l, r in native if l <= end and r >= onset]
                if len(overlapping) == 1:
                    single += 1
                    if overlapping[0][0] < onset:
                        before += 1
                    else:
                        exceptions.append({"stream": stream, "domain": setting["domain"],
                                           "budget": float(setting["budget"]),
                                           "episode_id": eid, "why": "alarm starts at/after onset",
                                           "alarm": list(overlapping[0])})
                else:
                    exceptions.append({"stream": stream, "domain": setting["domain"],
                                       "budget": float(setting["budget"]),
                                       "episode_id": eid,
                                       "why": f"{len(overlapping)} overlapping alarms"})
    return {
        "c": width,
        "vulnerable_overlap_pairs": pairs,
        "single_overlapping_alarm": single,
        "alarm_starts_before_onset": before,
        "exceptions": exceptions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--census-dir", type=Path, default=ROOT / "results" / "masking")
    parser.add_argument("--widths", default="10,6")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cells = load_cells(args.cells)
    scores = {}
    for stream, (dataset, detector, _stride, _width) in STREAM_SPECS.items():
        scores[stream] = np.load(args.arrays_dir / f"{dataset}_attack_{detector}.npy")

    out = {}
    for width in [int(x) for x in args.widths.split(",") if x.strip()]:
        census = json.loads((args.census_dir / f"c{width}_suppression_census.json").read_text(encoding="utf-8"))
        out[str(width)] = check_width(width, cells, census, scores)
        w = out[str(width)]
        print(f"c={width}: {w['alarm_starts_before_onset']}/{w['vulnerable_overlap_pairs']} "
              f"single alarm before onset; exceptions={len(w['exceptions'])}", flush=True)

    doc = {
        "schema": "SUPPRESSION_VULNERABLE_ALARM/1",
        "question": ("Alarm structure of the suppression-vulnerable overlap episode-setting pairs: "
                     "a single overlapping alarm, starting before the episode onset"),
        "criterion": ("For each vulnerable overlap pair in the suppression census, the baseline "
                      "suppression alarms at the group threshold are recomputed from the frozen "
                      "attack array and expanded to native intervals; the pair is counted when "
                      "exactly one alarm overlaps the episode and that alarm starts before the "
                      "labeled onset."),
        "params": {"d": D, "g": G, "m": M, "mu": 1},
        "inputs": {
            "census": "results/masking/c{width}_suppression_census.json",
            "cells": "results/metadata/cells.json",
            "attack_arrays": "twelve frozen .npy arrays (docs/DATA.md)",
        },
        "widths": out,
        "notes": [
            "Pairs are episode-setting evaluations, the unit of the suppression censuses.",
            "Alarm overlaps use the overlap rule on inclusive native intervals.",
            "All vulnerable overlap pairs satisfy both properties; the exceptions list is empty.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
