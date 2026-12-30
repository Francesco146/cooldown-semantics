"""Single-addition census for truncate-and-resume (TR) at a fixed cooldown `c`.

Built because the c = 6 comparison needs TR *strict* vulnerability measured at
c = 6: the B1 flip classification is a c = 10 record and cannot be reused. TR
overlap and near-onset vulnerability are zero by the retention certificate, but
this module measures all three rules so the certificate is also checked
empirically.

Semantics (from the shared eventizer `apply_policy`, kind = "truncate", mu = 1):

* the first stage interval is emitted whole;
* a later interval whose gap from the last emitted end `rho` is greater than `c`
  is emitted whole;
* otherwise the suffix starting at `rho + c + 1` is emitted when non-empty, and
  `rho` becomes that interval's right endpoint;
* when the suffix is empty nothing is emitted and `rho` does not move.

The census reconstructs the perturbed output from the unchanged prefix, the
affected stage block and the unchanged suffix, stopping the downstream walk at
the first position where the two anchors coincide. There is no fixed propagation
limit; non-regular eventizers fall back to full recomputation.
"""
from __future__ import annotations

from .census_kernel import affected
from .suppression_reference import stage_from_points


def tr_emit(stage, c):
    """Whole emitted-alarm list for TR at cooldown *c*."""
    out, rho = [], None
    for a, b in stage:
        if rho is None or a - rho - 1 > c:
            out.append((a, b))
            rho = b
            continue
        start = rho + c + 1
        if start <= b:
            out.append((start, b))
            rho = b
    return out


def _tr_from(intervals, anchor, c):
    """TR emission from *intervals* with the given incoming anchor."""
    out = []
    rho = anchor
    for a, b in intervals:
        if rho is None or a - rho - 1 > c:
            out.append((a, b))
            rho = b
            continue
        start = rho + c + 1
        if start <= b:
            out.append((start, b))
            rho = b
    return out, rho


def _anchor_before(stage, c):
    """Anchor before each stage index, plus the final anchor."""
    anchors = []
    rho = None
    for a, b in stage:
        anchors.append(rho)
        if rho is None or a - rho - 1 > c:
            rho = b
            continue
        if rho + c + 1 <= b:
            rho = b
    anchors.append(rho)
    return anchors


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
            continue
        start = rho + c + 1
        if start <= b:
            events.append((start, b))
            rho = b
    counts[len(stage)] = len(events)
    return events, counts


def census_events(pts, T, d, g, m, c):
    """Yield (p, baseline_events, perturbed_events) for every p not in the support."""
    if m > d + 1:
        pts = sorted(pts)
        points = set(pts)
        base_events = tr_emit(stage_from_points(pts, T, d, g, m), c)
        for p in range(T):
            if p in points:
                continue
            new_stage = stage_from_points(sorted(pts + [p]), T, d, g, m)
            yield p, base_events, tr_emit(new_stage, c)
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

        old_local, rho_old = _tr_from(old_seg, incoming, c)
        new_local, rho_new = _tr_from(new_seg, incoming, c)

        resync = len(downstream)
        for i, (a, b) in enumerate(downstream):
            if rho_old == rho_new:
                resync = i
                break
            if rho_old is None or a - rho_old - 1 > c:
                old_local.append((a, b))
                rho_old = b
            elif rho_old + c + 1 <= b:
                old_local.append((rho_old + c + 1, b))
                rho_old = b
            if rho_new is None or a - rho_new - 1 > c:
                new_local.append((a, b))
                rho_new = b
            elif rho_new + c + 1 <= b:
                new_local.append((rho_new + c + 1, b))
                rho_new = b

        prefix = base_events[: event_counts[first]]
        old_end = event_counts[last + 1 + resync]
        suffix = base_events[old_end:]
        yield p, prefix + old_local + suffix, prefix + new_local + suffix
