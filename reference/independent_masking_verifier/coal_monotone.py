#!/usr/bin/env python3
"""Coalescing coverage monotonicity, as EXACT set inclusion, at every admissible p.

Protocol §6.3 halting invariant:  any p with  C_coal(X) ⊄ C_coal(X ∪ {p})  is a bug.
The previous check compared CARDINALITIES at five positions.  A cardinality comparison
cannot see a coverage that loses one position while gaining another, and five positions
are not "every p".  Both are replaced.

Local algorithm and its contract.  Coalescing merges consecutive stage intervals whose
gap is at most c, scanning left to right.  Adding p changes the stage list only by
replacing stage[i_lo..i_hi] with one block that spans all of them (or by inserting one
block where none was touched) -- `census_kernel.affected` returns exactly that.  Because
the replacement block contains every interval it replaces, gaps can only shrink, never
grow; and the gap between the coalesced run holding stage[i_hi+1] and the run after it
is made of stage intervals the change does not touch, so it stays above c.  Hence:

  CONTRACT.  C_coal(X) and C_coal(X ∪ {p}) coincide outside the window spanned by the old
  coalesced runs that contain stage[i_lo-1 .. i_hi+1], extended to cover the new block.
  Inside that window both coverages are recomputed exactly as interval lists and
  inclusion is decided by interval-list containment.

The contract is not assumed: `validate_local` recomputes C_coal(X ∪ {p}) from scratch
with the full eventizer (stage_from_points over the whole support, then coalescing over
the whole stage list) and requires the locally spliced coverage to be EQUAL to it, as an
interval list, at every admissible p.  Equality of coverages is a stronger test than
agreement of the two boolean verdicts, which a correct eventizer makes always True.

The checker is exercised on its failing branch by injecting a faulty coalescing oracle
whose output keeps or raises the cardinality while losing a previously covered
position.  A correct coalescing eventizer cannot produce such a pair, so the negative
control injects it; it does not search for one.
"""
import bisect


def coal_runs(stage, c):
    """Coalesced intervals of a stage list, plus the run index of every stage interval."""
    runs, owner = [], []
    for a, b in stage:
        if runs and a - runs[-1][1] - 1 <= c:
            runs[-1] = (runs[-1][0], max(runs[-1][1], b))
        else:
            runs.append((a, b))
        owner.append(len(runs) - 1)
    return runs, owner


def contains(outer, inner):
    """Interval-list containment: every position of `inner` lies in `outer`. Exact."""
    j = 0
    for a, b in inner:
        while j < len(outer) and outer[j][1] < a:
            j += 1
        if j == len(outer) or outer[j][0] > a or outer[j][1] < b:
            return False
    return True


def cardinality(iv):
    return sum(b - a + 1 for a, b in iv)


def _merge_unused(ivs, c):
    out = []
    for a, b in sorted(ivs):
        if out and a - out[-1][1] - 1 <= c:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def local_new_coverage(stage, starts, runs, owner, T, d, g, m, c, p, K, coal_fn=None):
    """C_coal(X ∪ {p}) by recomputing only the window the CONTRACT names, then splicing.

    Deliberately NO re-merge across the window boundary: if the contract were wrong,
    `validate_local` would see the spliced coverage differ from the full recomputation,
    instead of a re-merge silently hiding the error.
    """
    aff = K.affected(stage, starts, T, d, g, m, p)
    if aff is None:
        return list(runs)
    i_lo, i_hi, block = aff                    # pure insertion iff i_hi == i_lo - 1
    n = len(stage)
    fn = coal_fn or (lambda st, cc: coal_runs(st, cc)[0])
    if n == 0:
        return fn([block], c)
    ws, we = max(0, i_lo - 1), min(n - 1, i_hi + 1)
    r_from, r_to = owner[ws], owner[we]
    s_from = bisect.bisect_left(owner, r_from)
    s_to = bisect.bisect_right(owner, r_to) - 1
    window = stage[s_from:i_lo] + [block] + stage[i_hi + 1:s_to + 1]
    return list(runs[:r_from]) + fn(window, c) + list(runs[r_to + 1:])


def check_cell(K, pts, T, d, g, m, c, coal_fn=None):
    """Every admissible p. Returns (n_checked, violating positions).

    `coal_fn`, if given, replaces the coalescing used for the NEW coverage only.  It
    exists so the failing branch can be exercised with an injected faulty oracle; the
    old coverage is always computed by the authentic coalescing.
    """
    stage = K.stage_from_points(sorted(pts), T, d, g, m)
    starts = [a for a, _ in stage]
    runs, owner = coal_runs(stage, c)        # the OLD coverage is always authentic
    pset = set(pts)
    bad, n = [], 0
    for p in range(T):
        if p in pset:
            continue
        n += 1
        new = local_new_coverage(stage, starts, coal_runs(stage, c)[0], owner,
                                 T, d, g, m, c, p, K, coal_fn)
        if not contains(new, runs):
            bad.append(p)
    return n, bad


def validate_local(K, pts, T, d, g, m, c):
    """Local splice vs full recomputation, coverage EQUALITY at every admissible p."""
    stage = K.stage_from_points(sorted(pts), T, d, g, m)
    starts = [a for a, _ in stage]
    runs, owner = coal_runs(stage, c)
    pset = set(pts)
    diffs, n = [], 0
    for p in range(T):
        if p in pset:
            continue
        n += 1
        local = local_new_coverage(stage, starts, runs, owner, T, d, g, m, c, p, K)
        full = coal_runs(K.stage_from_points(sorted(pset | {p}), T, d, g, m), c)[0]
        if local != full:
            diffs.append(p)
    return n, diffs


def faulty_shift_oracle(stage, c):
    """INJECTED FAULT, for the negative control only.  Shifts every coalesced run one
    position to the right: cardinality is preserved exactly, and the left endpoint of
    each run -- a position previously covered -- is lost.  A correct coalescing
    eventizer cannot produce this; the negative control injects it."""
    return [(a + 1, b + 1) for a, b in coal_runs(stage, c)[0]]


def cardinality_only_checker(old, new):
    """The PREVIOUS check, kept only to show that it accepts the malformed pair."""
    return cardinality(new) >= cardinality(old)
