"""Deliberately naive, independent references for the metric test suites.

Coverage is tracked position by position with bytearrays, alarms are compared by
a straightforward merge walk, and episode rules are re-evaluated from scratch.
Nothing here imports `metrics.py` or `supp_fast.py`, so agreement between them is
evidence rather than a tautology.

The functions are slow on purpose: they are the oracle, not the production path.
"""

def union_mask(intervals, length):
    """Per-position coverage of an interval list."""
    mask = bytearray(length)
    for a, b in intervals:
        a, b = int(a), int(b)
        if b < a or a >= length:
            continue
        if a < 0:
            a = 0
        if b > length - 1:
            b = length - 1
        mask[a:b + 1] = b"\x01" * (b - a + 1)
    return mask


def mask_runs(mask, a=0, b=None):
    """Maximal runs of set positions inside [a, b]."""
    if b is None:
        b = len(mask) - 1
    out, start = [], None
    for t in range(a, b + 1):
        if mask[t]:
            if start is None:
                start = t
        elif start is not None:
            out.append((start, t - 1))
            start = None
    if start is not None:
        out.append((start, b))
    return out


def mask_gaps(mask, a, b):
    """Maximal runs of *clear* positions inside [a, b]."""
    out, start = [], None
    for t in range(a, b + 1):
        if not mask[t]:
            if start is None:
                start = t
        elif start is not None:
            out.append((start, t - 1))
            start = None
    if start is not None:
        out.append((start, b))
    return out


def coverage_diff(old_mask, new_mask):
    lost = bytearray(len(old_mask))
    gained = bytearray(len(old_mask))
    for t in range(len(old_mask)):
        if old_mask[t] and not new_mask[t]:
            lost[t] = 1
        elif new_mask[t] and not old_mask[t]:
            gained[t] = 1
    return mask_runs(lost), mask_runs(gained)


def native_intervals(events, T_native, stride, width):
    """One native interval per event, unmerged, clipped to the horizon."""
    out = []
    for a, b in events:
        left = int(a) * int(stride)
        right = int(b) * int(stride) + int(width) - 1
        if left >= T_native:
            continue
        out.append((left, min(T_native - 1, right)))
    return out


def native_change(old_events, new_events, T_native, stride, width):
    old_mask = union_mask(native_intervals(old_events, T_native, stride, width), T_native)
    new_mask = union_mask(native_intervals(new_events, T_native, stride, width), T_native)
    return coverage_diff(old_mask, new_mask)


def detected(native_iv, episode, rule):
    onset, end = episode
    for l, r in native_iv:
        if l > end:
            continue
        if rule == "overlap":
            if r >= onset:
                return True
        elif rule == "strict":
            if r >= onset and l >= onset:
                return True
        elif rule == "near30":
            if r >= onset - 30:
                return True
        else:
            raise ValueError(rule)
    return False


def detected_ids(native_iv, episodes, rule):
    return [i for i, ep in enumerate(episodes, 1) if detected(native_iv, ep, rule)]


def classification(old_events, new_events, length):
    """removed / added / modified, derived only from coverage masks."""
    cover_old = union_mask(old_events, length)
    cover_new = union_mask(new_events, length)
    removed, added, modified = [], [], []
    j = 0
    for o in old_events:
        while j < len(new_events) and new_events[j][1] < o[0]:
            j += 1
        k = j
        hits = []
        while k < len(new_events) and new_events[k][0] <= o[1]:
            hits.append(new_events[k])
            k += 1
        if not hits:
            removed.append(o)
            continue
        gone = mask_gaps(cover_new, o[0], o[1])
        for n in hits:
            if n != o:
                modified.append((o, n, gone, mask_gaps(cover_old, n[0], n[1])))
    for n in new_events:
        if not any(cover_old[t] for t in range(n[0], n[1] + 1)):
            added.append(n)
    return removed, added, modified


def interval_union(intervals):
    """Naive union of interval lists, for algebra checks."""
    mask = union_mask(intervals, max((b for _a, b in intervals), default=-1) + 1)
    return mask_runs(mask)
