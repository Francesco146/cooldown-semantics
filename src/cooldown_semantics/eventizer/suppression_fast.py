"""Resynchronising whole-event suppression census.

Production kernel. It reuses the existing `affected` stage-locality routine from
the stage-locality kernel only for the stage modification; the
suppression emission, the downstream resynchronisation and the coverage
difference are implemented here from the manuscript semantics.

Supported exact fast path: regular eventizers (`m <= d+1`). For `m > d+1` the
kernel falls back to the full recomputation in `suppression_reference.py`, so the returned
result is exact for every parameter tuple.

`census(pts, T, d, g, m, c)` yields `(p, lost, gained)` for every p not in X,
with lost/gained as inclusive score-index interval lists.
"""

from bisect import bisect_right

from .census_kernel import affected
from .suppression_reference import (
    census as reference_census,
    stage_from_points,
    suppression_emit,
)


def _suppress_from(intervals, anchor, c):
    """Emit suppression alarms from *intervals* with the given incoming anchor."""
    out = []
    rho = anchor
    for a, b in intervals:
        if rho is None:
            out.append((a, b))
            rho = b
        elif a - rho - 1 <= c:
            # Discarded: the anchor does not move.
            continue
        else:
            out.append((a, b))
            rho = b
    return out, rho


def _subtract(left, right):
    """Set difference of two sorted, disjoint interval lists."""
    out = []
    j = 0
    for a, b in left:
        cur = a
        while j < len(right) and right[j][1] < cur:
            j += 1
        k = j
        while k < len(right) and right[k][0] <= b:
            u, v = right[k]
            if u > cur:
                out.append((cur, min(b, u - 1)))
            if v + 1 > cur:
                cur = v + 1
            if cur > b:
                break
            k += 1
        if cur <= b:
            out.append((cur, b))
    return out


def _anchor_before(stage, c):
    """Anchor before each stage index, for the baseline suppression run."""
    anchors = []
    rho = None
    for a, b in stage:
        anchors.append(rho)
        if rho is None or a - rho - 1 > c:
            rho = b
    anchors.append(rho)
    return anchors


def census(pts, T, d, g, m, c):
    """Yield (p, lost, gained) for every p not in X."""
    if m > d + 1:
        # The stage-locality routine assumes a regular eventizer. Fall back to
        # the exact full recomputation for the non-regular cases.
        yield from reference_census(pts, T, d, g, m, c)
        return

    pts = sorted(pts)
    points = set(pts)
    stage = stage_from_points(pts, T, d, g, m)
    starts = [a for a, _b in stage]
    anchors = _anchor_before(stage, c)

    for p in range(T):
        if p in points:
            continue
        aff = affected(stage, starts, T, d, g, m, p)
        if aff is None:
            yield p, [], []
            continue

        first, last, block = aff
        old_seg = stage[first : last + 1]
        new_seg = [block]
        downstream = stage[last + 1 :]
        incoming = anchors[first]

        old_events, rho_old = _suppress_from(old_seg, incoming, c)
        new_events, rho_new = _suppress_from(new_seg, incoming, c)

        # Continue through the identical downstream stage intervals until the
        # two anchors coincide. At that point the remaining emissions are
        # deterministic and identical.
        for a, b in downstream:
            if rho_old == rho_new:
                break
            if rho_old is None or a - rho_old - 1 > c:
                old_events.append((a, b))
                rho_old = b
            if rho_new is None or a - rho_new - 1 > c:
                new_events.append((a, b))
                rho_new = b

        yield p, _subtract(old_events, new_events), _subtract(new_events, old_events)


def _prefix_events(stage, c):
    """Baseline emitted events and the event count before each stage index."""
    events = []
    counts = [0] * (len(stage) + 1)
    rho = None
    for i, (a, b) in enumerate(stage):
        counts[i] = len(events)
        if rho is None or a - rho - 1 > c:
            events.append((a, b))
            rho = b
    counts[len(stage)] = len(events)
    return events, counts


def census_events(pts, T, d, g, m, c):
    """Yield (p, old_full_events, new_full_events) for every p not in X.

    The old/new event lists are the complete emitted alarm lists, reconstructed
    from the unchanged prefix, the affected/downstream region and the unchanged
    suffix. The resynchronisation condition is the same exact anchor equality as
    in `census`; there is no fixed propagation limit.
    """
    if m > d + 1:
        pts = sorted(pts)
        points = set(pts)
        base_stage = stage_from_points(pts, T, d, g, m)
        base_events = suppression_emit(base_stage, c)
        for p in range(T):
            if p in points:
                continue
            new_stage = stage_from_points(sorted(pts + [p]), T, d, g, m)
            yield p, base_events, suppression_emit(new_stage, c)
        return

    pts = sorted(pts)
    points = set(pts)
    stage = stage_from_points(pts, T, d, g, m)
    starts = [a for a, _b in stage]
    anchors = _anchor_before(stage, c)
    base_events, event_counts = _prefix_events(stage, c)

    for p in range(T):
        if p in points:
            continue
        aff = affected(stage, starts, T, d, g, m, p)
        if aff is None:
            yield p, base_events, base_events
            continue

        first, last, block = aff
        old_seg = stage[first : last + 1]
        new_seg = [block]
        downstream = stage[last + 1 :]
        incoming = anchors[first]

        old_local, rho_old = _suppress_from(old_seg, incoming, c)
        new_local, rho_new = _suppress_from(new_seg, incoming, c)

        resync = len(downstream)
        for i, (a, b) in enumerate(downstream):
            if rho_old == rho_new:
                resync = i
                break
            if rho_old is None or a - rho_old - 1 > c:
                old_local.append((a, b))
                rho_old = b
            if rho_new is None or a - rho_new - 1 > c:
                new_local.append((a, b))
                rho_new = b

        prefix = base_events[: event_counts[first]]
        old_end = event_counts[last + 1 + resync]
        suffix = base_events[old_end:]
        yield p, prefix + old_local + suffix, prefix + new_local + suffix


def _overlapping_span(events, starts, iv):
    """Indices [i, j) of the sorted, disjoint *events* that overlap *iv*.

    *starts* is the parallel list of left endpoints. The overlapping events form
    a contiguous range: the run starts at the last alarm beginning at or before
    ``iv[0]`` when that alarm still reaches it, and extends while a later alarm
    begins at or before ``iv[1]``.
    """
    a, b = iv
    k = bisect_right(starts, a) - 1
    if k >= 0 and events[k][1] < a:
        k += 1
    i = max(0, k)
    j = i
    while j < len(events) and events[j][0] <= b:
        j += 1
    return i, j


def alarm_changes(old_events, new_events):
    """Classify the exact change from *old_events* to *new_events*.

    Both arguments are the complete emitted alarm lists, sorted with disjoint
    intervals. Three disjoint categories describe every alarm-level change:

    * **removed** — a baseline alarm that no perturbed alarm overlaps, so its
      whole span leaves the emitted output;
    * **added** — a perturbed alarm that no baseline alarm overlaps;
    * **modified** — a (baseline, perturbed) pair that overlaps with different
      endpoints, returned with the parts of the baseline alarm no longer emitted
      anywhere (*gone*) and the parts of the perturbed alarm no alarm covered
      before (*fresh*).

    A modified record therefore also carries partial removals and partial
    additions; `removed` and `added` hold only whole-alarm appearances and
    disappearances. Deltas are taken against the whole opposite run, not against
    the paired alarm, so that one perturbed alarm replacing several baseline
    alarms does not report their overlap as newly gained coverage. With that
    convention the identities `union(gone) + union(removed) == score loss` and
    `union(fresh) + union(added) == score gain` hold exactly; the test suite
    checks both.
    """
    removed = []
    modified = []
    covered_old = [False] * len(new_events)
    new_starts = [n[0] for n in new_events]
    old_starts = [o[0] for o in old_events]

    for o in old_events:
        i, j = _overlapping_span(new_events, new_starts, o)
        if i == j:
            removed.append(o)
            continue
        for k in range(i, j):
            covered_old[k] = True
        # Part of this baseline alarm that no perturbed alarm emits any more.
        gone = _subtract([o], [new_events[k] for k in range(i, j)])
        for k in range(i, j):
            n = new_events[k]
            if n == o:
                continue
            pi, pj = _overlapping_span(old_events, old_starts, n)
            fresh = _subtract([n], [old_events[t] for t in range(pi, pj)])
            modified.append((o, n, gone, fresh))

    added = [n for k, n in enumerate(new_events) if not covered_old[k]]
    return removed, added, modified


def census_alarm_changes(pts, T, d, g, m, c):
    """Yield (p, old_events, new_events, removed, added, modified) per addition.

    The event lists come from `census_events`, so the unchanged prefix and
    suffix are retained, the resynchronisation condition is the same exact
    anchor equality, and there is no fixed downstream propagation limit.
    """
    for p, old, new in census_events(pts, T, d, g, m, c):
        removed, added, modified = alarm_changes(old, new)
        yield p, old, new, removed, added, modified
