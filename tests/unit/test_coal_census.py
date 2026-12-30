"""Validation suite for the coalescing census kernel.

The kernel uses the verified identity `coal(stage(·; d,g,m), c) == stage(·; d,
max(g,c), m)` for the regular eventizer (`m <= d+1`), with the minimum-length
filter inert because a dilated interval keeps at least `d+1` positions at a
horizon boundary. Every perturbed list is materialised by splicing the affected
stage block; there is no shortcut.

Checks:

1. the identity itself, against direct coalescing emission;
2. the retained 300-case / 5,301-addition regression (includes the cases that
   failed under the earlier cluster-patching kernel);
3. exhaustive small horizons, every support, several parameter combinations;
4. targeted cases: merges, insertions, left/right extensions, horizon
   boundaries, windowed native mappings, several qualifying alarms;
5. all three matching rules and the native coverage difference against the
   original harness;
6. admissible-position sets.

Reference: brute-force eventization from the modified support
(`stage_from_points` + direct coalescing emission), never the kernel's own path.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as evmod
from cooldown_semantics.eventizer.coal_census import census_events, coal_emit
from cooldown_semantics.evaluation.coverage import EventIndex, expand_events, native_change, subtract_intervals
from cooldown_semantics.eventizer.suppression_reference import stage_from_points

RULES = ("overlap", "strict", "near30")
CS = (0, 1, 5, 6, 10, 11, 15)


def brute(pts, T, d, g, m, c):
    return coal_emit(stage_from_points(sorted(pts), T, d, g, m), c)


def check_all(pts, T, d, g, m, c, tag, harness=False):
    """Every admissible addition: exact list, admissible set, harness parity."""
    base = brute(pts, T, d, g, m, c)
    support = set(pts)
    expected = set(range(T)) - support
    seen = set()
    failures = []
    for p, old, new in census_events(pts, T, d, g, m, c):
        seen.add(p)
        want = brute(pts + [p], T, d, g, m, c)
        if old != base:
            failures.append(f"{tag}: baseline p={p}")
        if new != want:
            failures.append(f"{tag}: perturbed p={p}")
        if harness:
            mask = np.zeros(T, dtype=bool)
            mask[pts] = True
            mask[p] = True
            stage = evmod.stage_intervals(mask, evmod.StageParams(d, g, m))
            ev = [(int(a), int(b)) for a, b in
                  evmod.apply_policy(stage, evmod.PolicySpec("coalesce_c", "coalesce", c, 1, "c"))]
            if ev != want:
                failures.append(f"{tag}: harness p={p}")
    if seen != expected:
        failures.append(f"{tag}: admissible set")
    return failures


def main():
    failures = []
    counts = {"equivalence": 0, "retained": 0, "exhaustive": 0, "targeted": 0,
              "harness": 0, "rules": 0}

    # ---- 1. the identity
    rng = random.Random(11)
    for _ in range(800):
        T = rng.randint(1, 80)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 3)
        c = rng.choice(CS)
        dens = rng.choice((0.0, 0.02, 0.05, 0.2, 0.5, 0.9, 1.0))
        pts = [t for t in range(T) if rng.random() < dens]
        if m > d + 1:
            continue
        counts["equivalence"] += 1
        if coal_emit(stage_from_points(pts, T, d, g, m), c) != \
                stage_from_points(pts, T, d, max(g, c), m):
            failures.append("identity violated")

    # ---- 2. the retained regression (same generator as the earlier failures)
    rng = random.Random(7)
    for trial in range(300):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, 3)
        c = rng.choice(CS)
        dens = rng.choice((0.0, 0.05, 0.2, 0.5, 0.9, 1.0))
        pts = [t for t in range(T) if rng.random() < dens]
        n = sum(1 for _ in census_events(pts, T, d, g, m, c))
        counts["retained"] += n
        failures += check_all(pts, T, d, g, m, c, f"retained T={T} c={c}")

    # ---- 3. exhaustive small horizons, every support
    for T in range(1, 8):
        for mask in range(1 << T):
            pts = [t for t in range(T) if mask >> t & 1]
            for d in (1, 2):
                for m in (1, 2):
                    for c in (5, 6, 10):
                        counts["exhaustive"] += 1
                        failures += check_all(pts, T, d, 5, m, c,
                                              f"exhaustive T={T} mask={mask} c={c}")

    # ---- 4. targeted cases
    targeted = [
        # merge: two stage intervals whose gap is <= c, bridged by one addition
        (list(range(0, 4)) + list(range(12, 16)), 24, 2, 5, 2, 6, "merge"),
        # left extension at the horizon start
        (list(range(6, 12)), 20, 2, 5, 2, 6, "horizon_left"),
        # right extension at the horizon end
        (list(range(8, 14)), 20, 2, 5, 2, 6, "horizon_right"),
        # insertion strictly between two clusters
        ([0, 1, 2, 20, 21, 22], 30, 2, 5, 2, 6, "insertion"),
        # three intervals merged by one bridge (multiple merges)
        ([0, 1, 2, 10, 11, 12, 20, 21, 22], 32, 2, 5, 2, 10, "multi_merge"),
        # empty support
        ([], 12, 2, 5, 2, 6, "empty"),
        # full support
        (list(range(14)), 14, 2, 5, 2, 6, "full"),
    ]
    for pts, T, d, g, m, c, tag in targeted:
        counts["targeted"] += 1
        failures += check_all(pts, T, d, g, m, c, f"targeted {tag}", harness=True)

    # ---- 5. matching rules and native coverage against the harness
    rng = random.Random(3)
    for trial in range(60):
        T = rng.randint(8, 40)
        d, g, m, c = 2, 5, 2, rng.choice((6, 10))
        stride, width = rng.choice(((1, 1), (8, 64)))
        T_native = (T - 1) * stride + width
        dens = rng.choice((0.1, 0.3, 0.6))
        pts = [t for t in range(T) if rng.random() < dens]
        episodes = []
        t = rng.randint(0, 3)
        while t < T_native:
            length = rng.randint(1, max(1, T_native // 4))
            episodes.append((t, min(T_native - 1, t + length - 1)))
            t += length + rng.randint(0, max(3, T_native // 6))
        base = brute(pts, T, d, g, m, c)
        base_iv = expand_events(base, T_native, stride, width)
        base_det = {rule: set(EventIndex(base_iv).ids(episodes, rule)) for rule in RULES}
        for p, old, new in census_events(pts, T, d, g, m, c):
            # native coverage difference, kernel vs brute force
            want = brute(pts + [p], T, d, g, m, c)
            if native_change(old, new, T_native, stride, width) != \
                    native_change(base, want, T_native, stride, width):
                failures.append(f"native coverage T={T} p={p}")
            # three rules, kernel vs harness eventization
            mask = np.zeros(T, dtype=bool)
            mask[pts] = True
            mask[p] = True
            stage = evmod.stage_intervals(mask, evmod.StageParams(d, g, m))
            ev = [(int(a), int(b)) for a, b in
                  evmod.apply_policy(stage, evmod.PolicySpec("coalesce_c", "coalesce", c, 1, "c"))]
            ev_iv = expand_events(ev, T_native, stride, width)
            for rule in RULES:
                got = set(EventIndex(expand_events(new, T_native, stride, width)).ids(episodes, rule))
                ref = set(EventIndex(ev_iv).ids(episodes, rule))
                if got != ref:
                    failures.append(f"rule {rule} T={T} p={p}")
                if not (base_det[rule] - got) <= (base_det[rule] - ref):
                    failures.append(f"loss {rule} T={T} p={p}")
            counts["rules"] += 1
            counts["harness"] += 1

    print(f"identity cases: {counts['equivalence']}")
    print(f"retained additions: {counts['retained']}")
    print(f"exhaustive cases: {counts['exhaustive']}")
    print(f"targeted cases: {counts['targeted']}")
    print(f"matching-rule additions: {counts['rules']}")
    print(f"failures: {len(failures)}")
    for f in failures[:10]:
        print(" ", f)
    print("COALESCING KERNEL VALIDATION:", "PASS" if not failures else "FAIL")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
