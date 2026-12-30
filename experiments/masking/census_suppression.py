"""Exhaustive whole-event-suppression single-addition census.

For each unique (stream, selected threshold), every admissible addition is
evaluated with `supp_fast.census_events`. Metrics:
  * score-index coverage loss;
  * total native coverage loss;
  * labelled native attack-coverage loss;
  * episode losses under overlap, strict post-onset and near-onset matching;
  * vulnerable episode-setting evaluations, maximum simultaneous episode loss,
    witness counts and representative additions.

Identical thresholds across budgets are computed once and mapped back to every
logical setting, so all 48 setting identities are retained. The deduplication is
exact: within a stream every setting shares one episode set and one
`(T_native, stride, width)` native mapping.

Native and episode metrics are evaluated for every addition whose emitted alarm
list changes, and skipped only when the emitted alarm list is identical. That is
an equivalence, not sampling: identical emitted alarms give identical native
expansion, identical coverage and identical episode verdicts. The test session
checks that criterion against full recomputation, and separately records how many
additions change emitted coverage (a strict subset of the changed-alarm set,
because strict post-onset credit also depends on alarm start times).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.evaluation.coverage import (
    EventIndex,
    expand_events,
    intersection_length,
    native_change,
    subtract_intervals,
)
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
from cooldown_semantics.eventizer.suppression_fast import alarm_changes, census_events
from cooldown_semantics.io.files import load_cells as read_cells
from cooldown_semantics.io.frozen import STREAM_SPECS

D, G, M = 2, 5, 2
DEFAULT_C = 10
RULES = ("overlap", "strict", "near30")
MAX_STORED_INTERVALS = 2000
CELLS_PATH = None
ARRAYS_DIR = None


def load_cells():
    return read_cells(CELLS_PATH)


def load_calibration(path, policy="supp"):
    """Calibration rows for the cooldown width; filtered by policy when present.

    The c = 10 file holds suppression rows only. The c = 6 file holds all three
    policies, so the policy column must be honoured or settings would be counted
    three times.
    """
    rows = list(csv.DictReader(Path(path).open(newline="")))
    if rows and "policy" in rows[0]:
        rows = [r for r in rows if r["policy"] == policy]
    return rows


def stream_arrays(stream):
    dataset, kind, stride, width = STREAM_SPECS[stream]
    return {
        "attack": np.load(Path(ARRAYS_DIR) / f"{dataset}_attack_{kind}.npy"),
        "stride": stride,
        "width": width,
    }


def witness(p, old, new, counts):
    """Full before/after evidence for one maximising addition."""
    removed, added, modified = alarm_changes(old, new)
    record = {
        "p": p,
        **counts,
        "baseline_alarms": [list(iv) for iv in old[:MAX_STORED_INTERVALS]],
        "perturbed_alarms": [list(iv) for iv in new[:MAX_STORED_INTERVALS]],
        "baseline_alarm_count": len(old),
        "perturbed_alarm_count": len(new),
        "removed": [list(iv) for iv in removed],
        "added": [list(iv) for iv in added],
        "modified": [
            [list(o), list(n), [list(x) for x in gone], [list(x) for x in fresh]]
            for o, n, gone, fresh in modified
        ],
    }
    if len(old) > MAX_STORED_INTERVALS or len(new) > MAX_STORED_INTERVALS:
        record["alarm_lists_truncated"] = True
    return record


def census_one(stream, domain, budget, tau, cell, attack, stride, width, c):
    T = len(attack)
    T_native = int(cell["T_native"])
    stride, width = int(cell.get("stride", stride)), int(cell.get("width", width))
    pts = np.flatnonzero(attack >= tau).tolist()
    base_stage = stage_from_points(pts, T, D, G, M)
    base_events = suppression_emit(base_stage, c)
    base_native = expand_events(base_events, T_native, stride, width)
    base_index = EventIndex(base_native)
    episodes = [(int(e["start"]), int(e["end"])) for e in cell["episodes"]]
    labels = episodes
    base_det = {rule: base_index.ids(episodes, rule) for rule in RULES}

    max_score = max_native = max_labelled = 0
    max_episode = {rule: 0 for rule in RULES}
    vulnerable = {rule: set() for rule in RULES}
    witness_pairs = {rule: 0 for rule in RULES}
    witness_positions = {rule: set() for rule in RULES}
    best = {"score": None, "native": None, "labelled": None,
            "episode_witness": {}, "episode_max_witness": {}}
    additions = 0
    changed = 0

    for p, old, new in census_events(pts, T, D, G, M, c):
        additions += 1
        if old == new:
            # Identical emitted alarms: no coverage loss and no episode verdict
            # can change, so there is nothing to measure for this addition.
            continue
        changed += 1
        lost_score = subtract_intervals(old, new)
        score_count = sum(b - a + 1 for a, b in lost_score)
        lost_native, _gained = native_change(old, new, T_native, stride, width)
        lost_labelled = intersection_length(lost_native, labels)
        native_count = sum(b - a + 1 for a, b in lost_native)

        if score_count > max_score:
            max_score = score_count
            best["score"] = witness(p, old, new, {
                "score": score_count, "native": native_count, "labelled": lost_labelled,
            })
        if native_count > max_native:
            max_native = native_count
            best["native"] = witness(p, old, new, {
                "score": score_count, "native": native_count, "labelled": lost_labelled,
            })
        if lost_labelled > max_labelled:
            max_labelled = lost_labelled
            best["labelled"] = witness(p, old, new, {
                "score": score_count, "native": native_count, "labelled": lost_labelled,
            })

        index = EventIndex(expand_events(new, T_native, stride, width))
        for rule in RULES:
            lost = {
                episode_id for episode_id in base_det[rule]
                if not index.detected(episodes[episode_id - 1], rule)
            }
            if lost:
                vulnerable[rule] |= lost
                witness_pairs[rule] += len(lost)
                witness_positions[rule].add(p)
                best["episode_witness"].setdefault(rule, witness(p, old, new, {
                    "score": score_count,
                    "native": native_count,
                    "labelled": lost_labelled,
                    "lost_episodes": sorted(lost),
                }))
                if len(lost) > max_episode[rule]:
                    max_episode[rule] = len(lost)
                    best["episode_max_witness"][rule] = witness(p, old, new, {
                        "score": score_count,
                        "native": native_count,
                        "labelled": lost_labelled,
                        "lost_episodes": sorted(lost),
                    })

    coverage = sum(b - a + 1 for a, b in base_events)
    return {
        "stream": stream,
        "domain": domain,
        "budget": budget,
        "threshold": tau,
        "candidate_support_size": len(pts),
        "support_density": len(pts) / T,
        "baseline_alarm_count": len(base_events),
        "baseline_duty": coverage / T,
        "baseline_longest_fraction": max((b - a + 1 for a, b in base_events), default=0) / T,
        "admissible_additions": T - len(pts),
        "evaluated_additions": additions,
        "changed_alarm_additions": changed,
        "coverage_changing_additions": changed,
        "max_score_loss": max_score,
        "max_native_loss": max_native,
        "max_labelled_loss": max_labelled,
        # Counts are recorded per UNIQUE THRESHOLD GROUP here. Episode-setting
        # figures are added by `main` as `setting_*` so that the two units can
        # never be confused: one group may map to several budget settings.
        "count_unit": "unique_threshold_group",
        "group_baseline_detected": {rule: len(base_det[rule]) for rule in RULES},
        "group_baseline_detected_ids": {rule: sorted(base_det[rule]) for rule in RULES},
        "group_vulnerable_episodes": {rule: len(vulnerable[rule]) for rule in RULES},
        "group_vulnerable_episode_ids": {rule: sorted(vulnerable[rule]) for rule in RULES},
        "group_max_simultaneous_episode_loss": max_episode,
        "group_witness_pairs": witness_pairs,
        "group_witness_positions": {rule: len(witness_positions[rule]) for rule in RULES},
        "representative": best,
    }


def main():
    global CELLS_PATH, ARRAYS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N unique settings")
    parser.add_argument("--c", type=int, default=DEFAULT_C)
    parser.add_argument("--policy", default="supp",
                        help="policy rows to use when the calibration file holds several")
    parser.add_argument("--calibration", type=Path, required=True,
                        help="suppression calibration CSV for this cooldown width")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    c = args.c
    CELLS_PATH = args.cells
    ARRAYS_DIR = args.arrays_dir

    cells = load_cells()
    d1 = load_calibration(args.calibration, args.policy)
    cell_by_key = {(c["stream"], c["domain"], float(c["budget"])): c for c in cells}
    groups = defaultdict(list)
    for r in d1:
        key = (r["stream"], r["domain"], float(r["budget"]))
        groups[(r["stream"], round(float(r["threshold"]), 12))].append(key)

    results = []
    started = time.time()
    keys = list(groups)
    if args.limit:
        keys = keys[: args.limit]
    for key in keys:
        stream, tau = key
        first = groups[key][0]
        cell = cell_by_key[first]
        arrays = stream_arrays(stream)
        t0 = time.perf_counter()
        result = census_one(
            stream, first[1], first[2], tau, cell,
            arrays["attack"], arrays["stride"], arrays["width"], c,
        )
        result["settings"] = [
            {"domain": d, "budget": b} for (_s, d, b) in groups[key]
        ]
        # Episode-setting statistics. Each logical setting in this group is a
        # separate budget at the same threshold, hence the same support, events
        # and episode labels; the counts multiply exactly. Recorded separately
        # so a group total is never read as an episode-setting total.
        count = len(groups[key])
        result["settings_count"] = count
        result["setting_baseline_detected"] = {
            rule: count * result["group_baseline_detected"][rule] for rule in RULES
        }
        result["setting_vulnerable_evaluations"] = {
            rule: count * result["group_vulnerable_episodes"][rule] for rule in RULES
        }
        result["setting_witness_pairs"] = {
            rule: count * result["group_witness_pairs"][rule] for rule in RULES
        }
        result["seconds"] = round(time.perf_counter() - t0, 2)
        results.append(result)
        print(
            f"{stream:22} tau={tau:.6g} settings={len(groups[key])} "
            f"additions={result['evaluated_additions']} "
            f"changed={result['coverage_changing_additions']} "
            f"score={result['max_score_loss']} native={result['max_native_loss']} "
            f"labelled={result['max_labelled_loss']} "
            f"seconds={result['seconds']}",
            flush=True,
        )

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "params": {"d": D, "g": G, "m": M, "c": c},
        "elapsed_seconds": round(time.time() - started, 2),
        "results": results,
    }, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
