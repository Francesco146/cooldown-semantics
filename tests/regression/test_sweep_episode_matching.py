#!/usr/bin/env python3
"""Coverage-preserving addition can still remove strict post-onset credit."""
from __future__ import annotations
import random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from cooldown_semantics.evaluation.coverage import EventIndex, expand_events, subtract_intervals
from cooldown_semantics.eventizer.suppression_reference import stage_from_points, suppression_emit

def main():
    rng = random.Random(11); T_native, stride, width = 400, 8, 64
    for trial in range(3000):
        T = 60; c = 10
        X = sorted({rng.randrange(T) for _ in range(rng.randint(6, 22))})
        support = set(X); free = [p for p in range(T) if p not in support]
        if not free: continue
        p = rng.choice(free)
        old = suppression_emit(stage_from_points(X, T, 2, 5, 2), c)
        new = suppression_emit(stage_from_points(sorted(X + [p]), T, 2, 5, 2), c)
        if old == new or subtract_intervals(old, new): continue
        old_iv = expand_events(old, T_native, stride, width); new_iv = expand_events(new, T_native, stride, width)
        for oa, ob in old_iv:
            for na, nb in new_iv:
                if na < oa and nb >= ob:
                    ep = (oa, min(ob, T_native - 1))
                    if EventIndex(old_iv).detected(ep, "strict") and not EventIndex(new_iv).detected(ep, "strict") and EventIndex(new_iv).detected(ep, "overlap"):
                        print(f"trial {trial}: coverage preserved, strict lost on {ep}, p={p}")
                        print("SWEEP EPISODE-MATCHING REGRESSION: PASS"); return 0
    raise AssertionError("no coverage-preserving strict-loss case found")
if __name__ == "__main__": raise SystemExit(main())
