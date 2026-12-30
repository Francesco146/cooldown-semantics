"""Validate `supp_fast.alarm_changes` / `census_alarm_changes`.

Two independent obligations:

1. the reconstructed event lists equal full recomputation;
2. the removed/added/modified classification equals a mask-based reference, and
   the algebra of the classification holds:
   `union(shrunk) + union(removed) == score loss` and
   `union(extended) + union(added) == score gain`.
"""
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

from cooldown_semantics.evaluation.coverage import merge_intervals, subtract_intervals
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
import mask_reference
from cooldown_semantics.eventizer.suppression_fast import alarm_changes, census_alarm_changes

D, G, M, C = 2, 5, 2, 10


def full_events(pts, T, d, g, m, c):
    return suppression_emit(stage_from_points(sorted(pts), T, d, g, m), c)


def reference_changes(old, new, T):
    """Classification from the independent mask reference."""
    return mask_reference.classification(old, new, T)


def check_case(pts, T, d, g, m, c, label):
    base = full_events(pts, T, d, g, m, c)
    seen = 0
    for p, old, new, removed, added, modified in census_alarm_changes(pts, T, d, g, m, c):
        seen += 1
        want_old = base
        want_new = full_events(pts + [p], T, d, g, m, c)
        if old != want_old or new != want_new:
            raise AssertionError(f"{label}: emission mismatch at p={p}")
        ref = reference_changes(want_old, want_new, T)
        if (removed, added, modified) != ref:
            raise AssertionError(f"{label}: classification mismatch at p={p}")

        # Whole-alarm categories are real alarms of the respective run.
        if any(o not in want_old for o in removed):
            raise AssertionError(f"{label}: removed alarm not in baseline at p={p}")
        if any(n not in want_new for n in added):
            raise AssertionError(f"{label}: added alarm not in perturbed run at p={p}")

        # Algebra of the change: nothing lost or gained is left unclassified.
        lost = subtract_intervals(want_old, want_new)
        gained = subtract_intervals(want_new, want_old)
        lost_parts = merge_intervals(
            list(removed) + [iv for _o, _n, shrunk, _e in modified for iv in shrunk]
        )
        gained_parts = merge_intervals(
            list(added) + [iv for _o, _n, _s, extended in modified for iv in extended]
        )
        if subtract_intervals(lost, lost_parts) or subtract_intervals(lost_parts, lost):
            raise AssertionError(f"{label}: shrunk+removed != score loss at p={p}")
        if subtract_intervals(gained, gained_parts) or subtract_intervals(gained_parts, gained):
            raise AssertionError(f"{label}: extended+added != score gain at p={p}")

        # Modified means genuinely different endpoints, at least one of which moves.
        for o, n, shrunk, extended in modified:
            if not (o[0] <= n[1] and n[0] <= o[1]):
                raise AssertionError(f"{label}: modified pair does not overlap at p={p}")
            if o == n:
                raise AssertionError(f"{label}: unchanged pair listed as modified at p={p}")
            if not (shrunk or extended):
                raise AssertionError(f"{label}: modified pair without a delta at p={p}")
    if seen != T - len(set(pts)):
        raise AssertionError(f"{label}: evaluated {seen} of {T - len(set(pts))} additions")
    return seen


def random_cases():
    rng = random.Random(20261205)
    for trial in range(200):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 4)
        c = rng.randint(0, 8)
        density = rng.choice((0.0, 0.02, 0.1, 0.3, 0.6, 0.95, 1.0))
        pts = [t for t in range(T) if rng.random() < density]
        yield pts, T, d, g, m, c, f"random trial {trial}"


def measured_cases(limit_per_stream=20):
    """Optional measured layer when the frozen arrays and reference census are available."""
    arrays_env = os.environ.get("COOLDOWN_ARRAYS_DIR")
    census_path = ROOT / "results" / "masking" / "c10_suppression_census.json"
    if not arrays_env or not census_path.exists():
        print("measured layer skipped (set COOLDOWN_ARRAYS_DIR and provide the reference evidence)")
        return
    arrays_dir = Path(arrays_env)
    import json
    doc = json.loads(census_path.read_text(encoding="utf-8"))
    rng = random.Random(7)
    for group in doc["results"]:
        stream = group["stream"]
        dataset, kind = stream.split("_", 1)
        attack = np.load(arrays_dir / f"{dataset}_attack_{kind}.npy")
        T = len(attack)
        pts = np.flatnonzero(attack >= float(group["threshold"])).tolist()
        base = full_events(pts, T, D, G, M, C)
        support = set(pts)
        admissible = [p for p in range(T) if p not in support]
        if not admissible:
            continue
        picks = rng.sample(admissible, min(limit_per_stream, len(admissible)))
        for p in picks:
            new = full_events(pts + [p], T, D, G, M, C)
            removed, added, modified = alarm_changes(base, new)
            ref = reference_changes(base, new, T)
            if (removed, added, modified) != ref:
                raise AssertionError(f"measured {stream} tau={group['threshold']} p={p}")
            lost = subtract_intervals(base, new)
            gained = subtract_intervals(new, base)
            lost_parts = merge_intervals(
                list(removed) + [iv for _o, _n, shrunk, _e in modified for iv in shrunk]
            )
            gained_parts = merge_intervals(
                list(added) + [iv for _o, _n, _s, extended in modified for iv in extended]
            )
            if subtract_intervals(lost, lost_parts) or subtract_intervals(lost_parts, lost):
                raise AssertionError(f"measured {stream} loss algebra p={p}")
            if subtract_intervals(gained, gained_parts) or subtract_intervals(gained_parts, gained):
                raise AssertionError(f"measured {stream} gain algebra p={p}")
        print(f"measured {stream:22} tau={float(group['threshold']):.6g} "
              f"alarms={len(base):5} sampled={len(picks)} PASS", flush=True)


def main():
    total = 0
    for pts, T, d, g, m, c, label in random_cases():
        total += check_case(pts, T, d, g, m, c, label)
    print(f"synthetic additions checked: {total}")
    measured_cases()
    print("ALARM-CHANGE VALIDATION: PASS")


if __name__ == "__main__":
    main()
