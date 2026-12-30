"""Retention certificates, retained-coverage fractions, and grouped-addition helpers."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from cooldown_semantics.eventizer.coal_census import coal_emit
from cooldown_semantics.eventizer.suppression_reference import suppression_emit
from cooldown_semantics.eventizer.tr_census import tr_emit
from cooldown_semantics.evaluation.coverage import expand_events

D, G, M = 2, 5, 2
POLICIES = ("tr", "coal", "supp")
WIDTHS = (10, 6)


def lambda_loss(c: int, g: int = G) -> int:
    """TR masking bound (c - g - 1)+."""
    return max(0, c - g - 1)


def support_points(scores: Sequence[float], threshold: float) -> list[int]:
    return [i for i, s in enumerate(scores) if s >= threshold]


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted((int(a), int(b)) for a, b in intervals):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def emit_policy(policy: str, stage: Sequence[tuple[int, int]], c: int) -> list[tuple[int, int]]:
    if policy == "tr":
        return tr_emit(stage, c)
    if policy == "coal":
        return coal_emit(stage, c)
    if policy == "supp":
        return suppression_emit(stage, c)
    raise ValueError(policy)


def interval_union_length(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(b - a + 1 for a, b in merge_intervals(intervals))


def intersect_count(intervals: Sequence[tuple[int, int]], lo: int, hi: int) -> int:
    """Count distinct positions in the union of *intervals* clamped to [lo, hi]."""
    if hi < lo:
        return 0
    total = 0
    for a, b in merge_intervals(intervals):
        if b < lo:
            continue
        if a > hi:
            break
        total += max(0, min(b, hi) - max(a, lo) + 1)
    return total


def episode_score_interval(episode: tuple[int, int], stride: int, width: int,
                           t_native: int, t_score: int):
    onset, end = int(episode[0]), int(episode[1])
    if stride > width:
        raise ValueError("stride > width")
    hi = min(t_score - 1, end // stride)
    lo = max(0, (onset - width + 1 + stride - 1) // stride)
    return None if lo > hi else (lo, hi)


def overlaps_episode(events: Sequence[tuple[int, int]], episode: tuple[int, int],
                     rule: str = "overlap") -> bool:
    onset, end = episode
    for left, right in events:
        if rule == "overlap":
            if left <= end and right >= onset:
                return True
        elif rule == "strict":
            if left <= end and right >= onset and left >= onset:
                return True
        elif rule == "near30":
            if left <= end and right >= onset - 30:
                return True
        else:
            raise ValueError(rule)
    return False


def masking_immune_suffixes(stage: Sequence[tuple[int, int]], c: int, g: int = G):
    """Return ``([a(I)+lambda, b(I)] ..., lambda)`` for the masking-immune suffix certificate."""
    loss = lambda_loss(c, g)
    suffixes = [(a + loss, b) for a, b in stage if a + loss <= b]
    return suffixes, loss


def native_intervals(events: Sequence[tuple[int, int]], t_native: int,
                     stride: int, width: int) -> list[tuple[int, int]]:
    return expand_events(events, t_native, stride, width)


def union_native_from_score_intervals(intervals, t_native: int, stride: int, width: int):
    """Union of native windows of all score positions in *intervals* (stride <= width)."""
    out = []
    for a, b in intervals:
        left = a * stride
        right = min(t_native - 1, b * stride + width - 1)
        if left < t_native and left <= right:
            out.append((left, right))
    return merge_intervals(out)


def quantile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    pos = p * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summary_stats(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return {k: None for k in ("min", "p5", "p25", "median", "p75", "p95", "max", "mean")} | {
            "n": 0, "n_complete": 0, "fraction_complete": None}
    n_complete = sum(1 for v in vals if v == 1.0)
    return {
        "n": n, "min": vals[0], "p5": quantile(vals, 0.05), "p25": quantile(vals, 0.25),
        "median": quantile(vals, 0.50), "p75": quantile(vals, 0.75),
        "p95": quantile(vals, 0.95), "max": vals[-1], "mean": sum(vals) / n,
        "n_complete": n_complete, "fraction_complete": n_complete / n,
    }


def ecdf_points(values):
    vals = sorted(values)
    out = []
    i = 0
    n = len(vals)
    while i < n:
        j = i
        while j < n and vals[j] == vals[i]:
            j += 1
        out.append({"value": vals[i], "count_cum": j, "fraction_cum": j / n})
        i = j
    return out
