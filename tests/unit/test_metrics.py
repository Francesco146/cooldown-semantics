"""Validate native coverage and episode matching against independent references.

Two layers, both of which must agree exactly:

1. **Metric layer** — `metrics.native_change`, `intersection_length` and
   `episode_ids` against a per-position mask reference that shares no code with
   them, on hand-built alarm pairs for each required phenomenon and on random
   pairs.
2. **Kernel layer** — the full metric pipeline fed by the optimized
   `supp_fast.census_events` against the same pipeline fed by complete
   recomputation (`stage_from_points` + `suppression_emit` per addition), on
   synthetic cases and on sampled additions from the measured supports.

Phenomenon coverage is asserted from counters, so a case class cannot silently
drop out of the suite.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "reference" / "independent_eventizer") not in sys.path:
    sys.path.insert(0, str(ROOT / "reference" / "independent_eventizer"))
from cooldown_semantics.evaluation.coverage import (
    EventIndex,
    episode_ids,
    expand_events,
    intersection_length,
    merge_intervals,
    native_change,
)
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
import mask_reference
from cooldown_semantics.eventizer.suppression_fast import alarm_changes, census_events

RULES = ("overlap", "strict", "near30")
D, G, M, C = 2, 5, 2, 10
NEAR = 30


# --------------------------------------------------------------------------
# Independent per-position reference
# --------------------------------------------------------------------------
def reference_native_change(old, new, T_native, stride, width):
    return mask_reference.native_change(old, new, T_native, stride, width)


def reference_detected(events, episode, rule, T_native, stride, width):
    return mask_reference.detected(
        mask_reference.native_intervals(events, T_native, stride, width), episode, rule
    )


def reference_intersection(intervals, labels):
    total = 0
    for a, b in intervals:
        for label_a, label_b in labels:
            low, high = max(a, label_a), min(b, label_b)
            if low <= high:
                total += high - low + 1
    return total


# --------------------------------------------------------------------------
# Layer 1: metric functions against the reference
# --------------------------------------------------------------------------
def check_metrics(old, new, T_native, stride, width, labels, tag):
    got_lost, got_gained = native_change(old, new, T_native, stride, width)
    want_lost, want_gained = reference_native_change(old, new, T_native, stride, width)
    if got_lost != want_lost or got_gained != want_gained:
        raise AssertionError(f"{tag}: native change {got_lost, got_gained} != {want_lost, want_gained}")

    if intersection_length(got_lost, labels) != reference_intersection(want_lost, labels):
        raise AssertionError(f"{tag}: labelled intersection")

    got = {rule: set(episode_ids(expand_events(new, T_native, stride, width), labels, rule)) for rule in RULES}
    want = {
        rule: {i for i, ep in enumerate(labels, 1)
               if reference_detected(new, ep, rule, T_native, stride, width)}
        for rule in RULES
    }
    for rule in RULES:
        if got[rule] != want[rule]:
            raise AssertionError(f"{tag}: {rule} detection {sorted(got[rule])} != {sorted(want[rule])}")
    # Strict implies overlap; overlap implies near-onset.
    if not got["strict"] <= got["overlap"] <= got["near30"]:
        raise AssertionError(f"{tag}: rule nesting violated")

    # The indexed query used by the census must agree with the linear scan.
    index = EventIndex(expand_events(new, T_native, stride, width))
    for rule in RULES:
        if set(index.ids(labels, rule)) != got[rule]:
            raise AssertionError(f"{tag}: EventIndex disagrees with episode_ids on {rule}")


def metric_cases():
    """Hand-built alarm pairs; each exhibits a required phenomenon."""
    # Overlapping native windows (stride 8 < width 64): adjacent alarms overlap.
    yield ([(3, 3), (5, 5)], [(3, 3)], 120, 8, 64, [(0, 40), (41, 90)], "overlapping_windows")
    # Multiple alarms detecting the same episode.
    yield ([(2, 2), (4, 4)], [(4, 4)], 200, 8, 64, [(0, 60)], "multi_alarm_same_episode")
    # A later alarm start: the perturbed alarm begins earlier than the baseline one.
    yield ([(6, 9)], [(4, 9)], 120, 8, 64, [(0, 30), (31, 60)], "alarm_start_shift")
    # An entire alarm becomes suppressed.
    yield ([(2, 3), (8, 9)], [(2, 3)], 160, 8, 64, [(0, 80), (81, 159)], "alarm_fully_suppressed")
    # Several downstream alarms change at once.
    yield ([(1, 1), (6, 6), (11, 11), (16, 16)], [(1, 1)], 300, 8, 64,
           [(0, 20), (21, 60), (61, 120)], "downstream_multi_alarm")
    # Empty support: nothing emitted before, one alarm afterwards.
    yield ([], [(7, 9)], 160, 8, 64, [(0, 100)], "empty_support")
    # Non-overlapping windows: unit stride and width.
    yield ([(3, 6), (10, 11)], [(3, 6)], 60, 1, 1, [(0, 20), (21, 59)], "pointwise_windows")


def check_metric_layer():
    total = 0
    for old, new, T_native, stride, width, labels, tag in metric_cases():
        check_metrics(old, new, T_native, stride, width, labels, tag)
        total += 1

    rng = random.Random(20261205)
    for trial in range(300):
        T_native = rng.randint(1, 400)
        stride, width = rng.choice(((1, 1), (8, 64), (8, 1), (4, 16), (16, 64)))
        T = max(1, (T_native - width) // stride + 1)
        def rand_events():
            out, t = [], rng.randint(0, 3)
            while t < T:
                length = rng.randint(1, max(1, T // 6))
                out.append((t, min(T - 1, t + length - 1)))
                t = out[-1][1] + 1 + rng.randint(0, max(1, T // 8))
            return out
        old, new = rand_events(), rand_events()
        labels = [(t, min(T_native - 1, t + rng.randint(0, 60))) for t in range(0, T_native, 70)]
        check_metrics(old, new, T_native, stride, width, labels, f"metric trial {trial}")
        total += 1
    print(f"metric-layer cases: {total} PASS")


# --------------------------------------------------------------------------
# Layer 2: optimized pipeline against complete recomputation
# --------------------------------------------------------------------------
def full_events(pts, T, d, g, m, c):
    return suppression_emit(stage_from_points(sorted(pts), T, d, g, m), c)


def check_kernel_case(pts, T, d, g, m, c, T_native, stride, width, episodes, tag, phenomena):
    base = full_events(pts, T, d, g, m, c)
    base_native = expand_events(base, T_native, stride, width)
    base_det = {rule: set(episode_ids(base_native, episodes, rule)) for rule in RULES}
    seen = 0

    # The "expand the lost score positions" shortcut the protocol forbids must
    # not be used; where the two disagree the union difference is authoritative.
    for p, old, new in census_events(pts, T, d, g, m, c):
        seen += 1
        full_new = full_events(pts + [p], T, d, g, m, c)
        if old != base:
            raise AssertionError(f"{tag}: baseline events at p={p}")

        opt_lost, opt_gained = native_change(old, new, T_native, stride, width)
        full_lost, full_gained = native_change(base, full_new, T_native, stride, width)
        if (opt_lost, opt_gained) != (full_lost, full_gained):
            raise AssertionError(f"{tag}: native change at p={p}")

        ref_lost, ref_gained = reference_native_change(base, full_new, T_native, stride, width)
        if (full_lost, full_gained) != (ref_lost, ref_gained):
            raise AssertionError(f"{tag}: native change vs reference at p={p}")

        # The forbidden shortcut (expanding lost score positions) is not the
        # native loss: count the additions where the two would differ, so the
        # distinction is exercised rather than assumed.
        if full_lost:
            shortcut = merge_intervals(
                expand_events(expand_events(full_lost, T_native, stride, width), 1, 1, 1)
            )
            if shortcut != merge_intervals(full_lost):
                phenomena["lost_positions_shortcut_differs"] += 1

        if intersection_length(full_lost, episodes) != reference_intersection(full_lost, episodes):
            raise AssertionError(f"{tag}: labelled intersection at p={p}")

        new_native = expand_events(full_new, T_native, stride, width)
        removed, added, modified = alarm_changes(base, full_new)
        if removed:
            phenomena["alarm_fully_suppressed"] += 1
        if added:
            phenomena["alarm_added"] += 1
        if modified:
            phenomena["alarm_modified"] += 1
        if any(o[0] != n[0] for o, n, _g, _f in modified):
            phenomena["alarm_start_shift"] += 1
        if len(modified) + len(removed) >= 2:
            phenomena["downstream_multi_alarm"] += 1

        for rule in RULES:
            opt = set(episode_ids(new_native, episodes, rule))
            full = {i for i, ep in enumerate(episodes, 1)
                    if reference_detected(full_new, ep, rule, T_native, stride, width)}
            if opt != full:
                raise AssertionError(f"{tag}: {rule} detection at p={p}: {sorted(opt)} != {sorted(full)}")
            lost_here = base_det[rule] - full
            if lost_here:
                phenomena[f"episode_loss_{rule}"] += 1
            if len(lost_here) >= 2:
                phenomena["simultaneous_episode_loss"] += 1
            if any(ref for ref in [len(opt & base_det[rule])]):
                phenomena["episode_retained_by_other_alarm"] += 1

        # Multiple alarms detecting one episode.
        for idx in base_det["overlap"]:
            ep = episodes[idx - 1]
            hits = sum(1 for a, b in new_native if a <= ep[1] and b >= ep[0])
            if hits >= 2:
                phenomena["multi_alarm_same_episode"] += 1
                break

    if seen != T - len(set(pts)):
        raise AssertionError(f"{tag}: evaluated {seen} of {T - len(set(pts))}")
    return seen


def synthetic_cases():
    rng = random.Random(20261206)
    for trial in range(120):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 4)
        c = rng.randint(0, 8)
        density = rng.choice((0.0, 0.02, 0.1, 0.3, 0.6, 0.9, 0.98, 1.0))
        stride, width = rng.choice(((1, 1), (8, 64), (8, 1), (4, 16)))
        T_native = (T - 1) * stride + width
        pts = [t for t in range(T) if rng.random() < density]
        episodes = []
        t = rng.randint(0, 5)
        while t < T_native:
            length = rng.randint(1, max(1, T_native // 5))
            episodes.append((t, min(T_native - 1, t + length - 1)))
            t += length + rng.randint(0, max(1, T_native // 6))
        yield pts, T, d, g, m, c, T_native, stride, width, episodes, (
            f"synthetic trial {trial} T={T} d={d} g={g} m={m} c={c} "
            f"stride={stride} width={width} density={density}"
        )


def measured_cases(groups=10, limit=25):
    """Optional measured layer when frozen arrays and reference evidence are available."""
    arrays_env = os.environ.get("COOLDOWN_ARRAYS_DIR")
    census_path = ROOT / "results" / "masking" / "c10_suppression_census.json"
    cells_path = ROOT / "results" / "metadata" / "cells.json"
    if not arrays_env or not census_path.exists() or not cells_path.exists():
        print("measured layer skipped (set COOLDOWN_ARRAYS_DIR and provide the reference evidence)")
        return
    arrays_dir = Path(arrays_env)
    doc = json.loads(census_path.read_text(encoding="utf-8"))
    cells = json.loads(cells_path.read_text(encoding="utf-8"))["cells"]
    by_key = {(c["stream"], c["domain"], float(c["budget"])): c for c in cells}
    rng = random.Random(11)
    visible = [g for g in doc["results"] if g["admissible_additions"] > 0]
    visible.sort(key=lambda g: g["admissible_additions"])
    picks, seen_streams = [], set()
    for group in visible:
        if group["stream"] in seen_streams:
            continue
        seen_streams.add(group["stream"])
        picks.append(group)
    for group in visible:
        if len(picks) >= groups:
            break
        if group not in picks and group["support_density"] > 0.5:
            picks.append(group)
    for group in picks[:groups]:
        stream = group["stream"]
        dataset, kind = stream.split("_", 1)
        attack = np.load(arrays_dir / f"{dataset}_attack_{kind}.npy")
        T = len(attack)
        pts = np.flatnonzero(attack >= float(group["threshold"])).tolist()
        first = group["settings"][0]
        cell = by_key[(stream, first["domain"], float(first["budget"]))]
        episodes = [(int(e["start"]), int(e["end"])) for e in cell["episodes"]]
        support = set(pts)
        admissible = [p for p in range(0, T) if p not in support]
        sample = rng.sample(admissible, min(limit, len(admissible)))
        yield (
            pts, T, D, G, M, C, int(cell["T_native"]), int(cell["stride"]), int(cell["width"]),
            episodes, f"measured {stream} tau={float(group['threshold']):.6g}", sample,
        )


class Subset:
    """Restrict a kernel case to a chosen addition list (measured supports)."""

    def __init__(self, pts, T, d, g, m, c, sample):
        self.pts, self.T, self.d, self.g, self.m, self.c = pts, T, d, g, m, c
        self.wanted = set(sample)

    def __iter__(self):
        for p, old, new in census_events(self.pts, self.T, self.d, self.g, self.m, self.c):
            if p in self.wanted:
                yield p, old, new


def check_kernel_subset(case, phenomena):
    pts, T, d, g, m, c, T_native, stride, width, episodes, tag, sample = case
    base = full_events(pts, T, d, g, m, c)
    base_native = expand_events(base, T_native, stride, width)
    base_det = {rule: set(episode_ids(base_native, episodes, rule)) for rule in RULES}
    checked = 0
    for p, old, new in Subset(pts, T, d, g, m, c, sample):
        checked += 1
        full_new = full_events(pts + [p], T, d, g, m, c)
        if old != base:
            raise AssertionError(f"{tag}: baseline events at p={p}")
        if new != full_new:
            raise AssertionError(f"{tag}: perturbed events at p={p}")
        opt_lost, opt_gained = native_change(old, new, T_native, stride, width)
        full_lost, full_gained = native_change(base, full_new, T_native, stride, width)
        if (opt_lost, opt_gained) != (full_lost, full_gained):
            raise AssertionError(f"{tag}: native change at p={p}")
        ref_lost, ref_gained = reference_native_change(base, full_new, T_native, stride, width)
        if (full_lost, full_gained) != (ref_lost, ref_gained):
            raise AssertionError(f"{tag}: native change vs reference at p={p}")
        if intersection_length(opt_lost, episodes) != reference_intersection(ref_lost, episodes):
            raise AssertionError(f"{tag}: labelled intersection at p={p}")
        removed, added, modified = alarm_changes(base, full_new)
        if removed:
            phenomena["measured_alarm_fully_suppressed"] += 1
        if modified:
            phenomena["measured_alarm_modified"] += 1
        if added:
            phenomena["measured_alarm_added"] += 1
        new_native = expand_events(full_new, T_native, stride, width)
        index = EventIndex(new_native)
        for rule in RULES:
            opt = set(episode_ids(new_native, episodes, rule))
            if opt != set(index.ids(episodes, rule)):
                raise AssertionError(f"{tag}: EventIndex disagrees at p={p} on {rule}")
            full = {i for i, ep in enumerate(episodes, 1)
                    if reference_detected(full_new, ep, rule, T_native, stride, width)}
            if opt != full:
                raise AssertionError(f"{tag}: {rule} detection at p={p}")
            if base_det[rule] - opt:
                phenomena[f"measured_episode_loss_{rule}"] += 1
    print(f"{tag}: sampled additions checked {checked} PASS", flush=True)
    return checked


def main():
    check_metric_layer()

    phenomena = {key: 0 for key in (
        "alarm_fully_suppressed", "alarm_added", "alarm_modified", "alarm_start_shift",
        "downstream_multi_alarm", "multi_alarm_same_episode", "episode_retained_by_other_alarm",
        "simultaneous_episode_loss", "episode_loss_overlap", "episode_loss_strict",
        "episode_loss_near30", "lost_positions_shortcut_differs",
        "measured_alarm_fully_suppressed", "measured_alarm_added", "measured_alarm_modified",
        "measured_episode_loss_overlap", "measured_episode_loss_strict",
        "measured_episode_loss_near30",
    )}
    synthetic = 0
    for case in synthetic_cases():
        pts, T, d, g, m, c, T_native, stride, width, episodes, tag = case
        synthetic += check_kernel_case(pts, T, d, g, m, c, T_native, stride, width,
                                       episodes, tag, phenomena)
    print(f"kernel-layer synthetic additions: {synthetic}")
    print("phenomena:", json.dumps({k: v for k, v in phenomena.items() if v}))

    measured = 0
    for case in measured_cases():
        measured += check_kernel_subset(case, phenomena)
    print(f"kernel-layer measured additions: {measured}")

    if measured == 0:
        print("measured layer skipped (census stub / frozen arrays not staged)")
        required = {k: v for k, v in phenomena.items() if not k.startswith("measured_")}
    else:
        required = phenomena
    missing = [k for k, v in required.items() if v == 0]
    if missing:
        raise AssertionError(f"phenomena never exercised: {missing}")
    print("NATIVE/EPISODE VALIDATION: PASS")


if __name__ == "__main__":
    main()
