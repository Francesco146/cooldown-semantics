"""Exact whole-event suppression single-addition census.

This is the reference implementation written from the manuscript's Section 3
semantics. It recomputes the stage and the suppression emission from scratch for
every admissible addition. It is deliberately simple; an optimized resynchronising
kernel will be added and checked against this reference and the shared vectors.

Semantics:
  * positions 0..T-1, inclusive endpoints;
  * a gap counts the positions strictly between two intervals;
  * stage: extend each maximal positive run by d on both sides (clipped), merge
    intervals separated by at most g missing positions, remove intervals shorter
    than m;
  * suppression: emit I_1; discard a later stage interval if its gap from the
    last emitted alarm is at most c; a discarded interval does not move the
    anchor; an emitted interval moves the anchor to its right endpoint.

`census(pts, T, d, g, m, c)` yields `(p, lost, gained)` for every p in
`range(T)` that is not in `pts`, with lost/gained as inclusive interval lists.
"""

from bisect import insort


def _runs_from_points(pts):
    """Maximal runs of a sorted point sequence, as inclusive (a, b) tuples."""
    out = []
    start = prev = None
    for p in pts:
        if start is None:
            start = prev = p
        elif p == prev + 1:
            prev = p
        else:
            out.append((start, prev))
            start = prev = p
    if start is not None:
        out.append((start, prev))
    return out


def _runs(mask):
    """Maximal runs of True in a boolean sequence, as inclusive (a, b) tuples."""
    out = []
    start = None
    for t, value in enumerate(mask):
        if value and start is None:
            start = t
        elif not value and start is not None:
            out.append((start, t - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def stage_from_points(pts, T, d, g, m):
    """Stage intervals S_{d,g,m}(X) from a sorted support point sequence."""
    dilated = []
    for a, b in _runs_from_points(pts):
        dilated.append((max(0, a - d), min(T - 1, b + d)))

    merged = []
    for a, b in dilated:
        if merged and a - merged[-1][1] - 1 <= g:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    return [(a, b) for a, b in merged if b - a + 1 >= m]


def suppression_emit(stage, c):
    """Whole-event suppression emission from stage intervals."""
    out = []
    anchor = None
    for a, b in stage:
        if anchor is None:
            out.append((a, b))
            anchor = b
        elif a - anchor - 1 <= c:
            # Discarded: the anchor does not move.
            continue
        else:
            out.append((a, b))
            anchor = b
    return out


def _coverage_mask(intervals, T):
    mask = [False] * T
    for a, b in intervals:
        for t in range(a, b + 1):
            mask[t] = True
    return mask


def census(pts, T, d, g, m, c):
    """Yield (p, lost_intervals, gained_intervals) for every p not in X."""
    pts = sorted(pts)
    points = set(pts)
    base = _coverage_mask(suppression_emit(stage_from_points(pts, T, d, g, m), c), T)

    for p in range(T):
        if p in points:
            continue
        extended = list(pts)
        insort(extended, p)
        new = _coverage_mask(
            suppression_emit(stage_from_points(extended, T, d, g, m), c), T
        )
        lost = _runs([base[t] and not new[t] for t in range(T)])
        gained = _runs([new[t] and not base[t] for t in range(T)])
        yield p, lost, gained
