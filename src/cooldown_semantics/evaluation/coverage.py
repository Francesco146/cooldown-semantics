"""Native coverage and episode matching for suppression census results.

All functions operate on inclusive interval lists. Native coverage is always
obtained by expanding emitted alarms and differencing the resulting unions; it is
never derived by expanding score-index lost positions.

Native expansion follows the shared eventizer specification: one interval per
emitted score-index event, never a second implicit native-rate merge. Overlapping
windows therefore stay separate intervals, which matters for strict post-onset
credit: an alarm starting before the onset does not lend its start to a later
alarm that begins after it.

`EventIndex` answers the same detection questions as `episode_detected` in
logarithmic time, so the exhaustive census can use the per-event definition
without paying a linear scan per episode.
"""

from bisect import bisect_right

RULES = ("overlap", "strict", "near30")


def merge_intervals(intervals):
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in intervals):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract_intervals(left, right):
    """Set difference of two interval lists, returned as merged intervals."""
    left = merge_intervals(left)
    right = merge_intervals(right)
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
    return merge_intervals(out)


def expand_events(events, T_native, stride, width):
    """One native interval per emitted event, clipped to the native horizon.

    Deliberately unmerged, matching the established experimental harness. Use
    `merge_intervals` where a coverage union is wanted.
    """
    out = []
    for a, b in events:
        left = int(a) * int(stride)
        right = int(b) * int(stride) + int(width) - 1
        if left >= T_native:
            continue
        out.append((left, min(int(T_native) - 1, right)))
    return out


def native_change(old_events, new_events, T_native, stride, width):
    old_native = expand_events(old_events, T_native, stride, width)
    new_native = expand_events(new_events, T_native, stride, width)
    return (
        subtract_intervals(old_native, new_native),
        subtract_intervals(new_native, old_native),
    )


def _hit(events, onset, end, rule):
    for l, r in events:
        if rule == "overlap":
            if l <= end and r >= onset:
                return True
        elif rule == "strict":
            if l <= end and r >= onset and l >= onset:
                return True
        elif rule == "near30":
            if l <= end and r >= onset - 30:
                return True
        else:
            raise ValueError(rule)
    return False


def episode_detected(native_events, episode, rule):
    return _hit(native_events, episode[0], episode[1], rule)


def episode_ids(native_events, episodes, rule):
    """Ids (1-based) of the detected episodes. Linear; see `EventIndex`."""
    return [i for i, ep in enumerate(episodes, 1)
            if _hit(native_events, ep[0], ep[1], rule)]


class EventIndex:
    """Logarithmic-time episode detection over one native interval list.

    The interval list is sorted by left endpoint (not necessarily disjoint).
    Every rule needs "the maximum right endpoint among the intervals whose left
    endpoint lies in a range", which a prefix maximum answers after a bisect.
    """

    __slots__ = ("events", "lefts", "prefix_max")

    def __init__(self, native_events):
        self.events = sorted(native_events)
        self.lefts = [l for l, _r in self.events]
        prefix = []
        best = -1
        for _l, r in self.events:
            if r > best:
                best = r
            prefix.append(best)
        self.prefix_max = prefix

    def _prefix_best(self, upto):
        """Maximum right endpoint among intervals with left <= *upto*, or None."""
        k = bisect_right(self.lefts, upto)
        return self.prefix_max[k - 1] if k else None

    def _range_best(self, low, high):
        """Maximum right endpoint among intervals with low <= left <= high."""
        i = bisect_right(self.lefts, low - 1)
        j = bisect_right(self.lefts, high)
        if i >= j:
            return None
        best = -1
        for k in range(i, j):
            r = self.events[k][1]
            if r > best:
                best = r
        return best

    def detected(self, episode, rule):
        onset, end = episode
        if rule in ("overlap", "near30"):
            best = self._prefix_best(end)
            if best is None:
                return False
            return best >= onset - 30 if rule == "near30" else best >= onset
        if rule == "strict":
            best = self._range_best(onset, end)
            return best is not None and best >= onset
        raise ValueError(rule)

    def ids(self, episodes, rule):
        return [i for i, ep in enumerate(episodes, 1) if self.detected(ep, rule)]


def intersection_length(intervals, labels):
    intervals = merge_intervals(intervals)
    labels = merge_intervals(labels)
    total = 0
    j = 0
    for a, b in intervals:
        while j < len(labels) and labels[j][1] < a:
            j += 1
        k = j
        while k < len(labels) and labels[k][0] <= b:
            u, v = labels[k]
            total += max(0, min(b, v) - max(a, u) + 1)
            k += 1
    return total
