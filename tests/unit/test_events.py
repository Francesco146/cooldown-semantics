"""Validate `supp_fast.census_events` against full recomputation."""
import random

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit
from cooldown_semantics.eventizer.suppression_fast import census_events


def baseline(pts, T, d, g, m, c):
    return suppression_emit(stage_from_points(sorted(pts), T, d, g, m), c)


def main():
    rng = random.Random(20261204)
    for trial in range(200):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 4)
        c = rng.randint(0, 8)
        density = rng.choice((0.0, 0.05, 0.2, 0.5, 0.9, 1.0))
        pts = [t for t in range(T) if rng.random() < density]
        base = baseline(pts, T, d, g, m, c)
        expected_points = set(range(T)) - set(pts)
        seen = set()
        for p, old, new in census_events(pts, T, d, g, m, c):
            if p in pts or p in seen:
                raise AssertionError(f"bad addition {p} trial {trial}")
            seen.add(p)
            if old != base:
                raise AssertionError(f"old events differ trial {trial} p {p}: {old} != {base}")
            want = baseline(pts + [p], T, d, g, m, c)
            if new != want:
                raise AssertionError(f"new events differ trial {trial} p {p}: {new} != {want}")
        if seen != expected_points:
            raise AssertionError(f"addition set differs trial {trial}")
        print(f"trial {trial:3} T={T:2} d={d} g={g} m={m} c={c} additions={len(seen)} PASS")
    print("EVENT-VIEW VALIDATION: PASS")


if __name__ == "__main__":
    main()
