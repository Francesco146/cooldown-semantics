"""Validate `tr_census.census_events` against the harness's TR implementation.

The oracle is the shared eventizer's `apply_policy` with `author_main_policy(c)`, which
recomputes the stage from the raw mask; `tr_census` reconstructs the perturbed
output from the unchanged prefix, the affected block and the unchanged suffix.
The two must agree exactly on the emitted alarm list for every admissible
addition.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from cooldown_semantics import eventizer as ev
from cooldown_semantics.eventizer.tr_census import census_events


def harness_events(mask, d, g, m, c):
    stage = ev.stage_intervals(np.asarray(mask, dtype=bool), ev.StageParams(d, g, m))
    return [(int(a), int(b)) for a, b in ev.apply_policy(stage, ev.author_main_policy(c))]


def main():
    rng = random.Random(20261207)
    additions = 0
    for trial in range(150):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 4)
        c = rng.choice((0, 1, 5, 6, 10, 11))
        density = rng.choice((0.0, 0.05, 0.2, 0.5, 0.9, 1.0))
        pts = [t for t in range(T) if rng.random() < density]
        support = set(pts)
        base_mask = [t in support for t in range(T)]
        base = harness_events(base_mask, d, g, m, c)
        seen = set()
        for p, old, new in census_events(pts, T, d, g, m, c):
            if p in support or p in seen:
                raise AssertionError(f"trial {trial}: bad addition {p}")
            seen.add(p)
            if old != base:
                raise AssertionError(
                    f"trial {trial} p={p}: baseline differs\n  ours={old}\n  expect={base}"
                )
            mask = list(base_mask)
            mask[p] = True
            want = harness_events(mask, d, g, m, c)
            if new != want:
                raise AssertionError(
                    f"trial {trial} p={p} c={c}: perturbed differs\n  ours={new}\n  expect={want}"
                )
            additions += 1
        if seen != set(range(T)) - support:
            raise AssertionError(f"trial {trial}: addition set differs")
        print(f"trial {trial:3} T={T:2} d={d} g={g} m={m} c={c:2} additions={len(seen)} PASS")
    print(f"additions checked: {additions}")
    print("TR CENSUS VALIDATION: PASS")


if __name__ == "__main__":
    main()
