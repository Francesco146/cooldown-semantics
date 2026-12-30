"""Eventizer and cooldown-policy semantics (shared specification).

Positions are 0-indexed, intervals are inclusive ``(a, b)``, and a gap counts the
positions strictly between two intervals. Stage construction applies dilation
``d``, gap merging ``g``, and the minimum-length filter ``m``. Cooldown policies
are coalescing, whole-event suppression (``drop``), and truncate-and-resume
(``truncate`` with post-clip minimum length ``mu``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class StageParams:
    dilation: int = 2
    gap: int = 5
    min_length: int = 2


@dataclass(frozen=True)
class PolicySpec:
    name: str
    kind: str
    window: int
    post_clip_min_length: int = 1
    role: str = "comparison"


AUTHOR_MAIN_ROLE = "author_main_experiments"


def author_main_policy(c: int) -> PolicySpec:
    """Exact convention confirmed by the authors on 14 October 2026.

    With inclusive indices, an event ending at ``rho`` suppresses starts
    through ``rho+c``; a surviving suffix begins at ``rho+c+1``.  Minimum
    length is not re-applied after clipping, and the unchanged right endpoint
    of an emitted suffix anchors the next cooldown.
    """
    if c < 0:
        raise ValueError("c must be non-negative")
    return PolicySpec(f"truncate_w{c}_mu1", "truncate", c, 1, AUTHOR_MAIN_ROLE)


def default_policies(c: int, m: int) -> list[PolicySpec]:
    """Author policy, comparators, and pre-declared semantic sensitivities."""
    specs = [
        PolicySpec("coalesce_c", "coalesce", c, 1, "comparison"),
        PolicySpec("whole_drop_c", "drop", c, 1, "comparison_antipattern"),
    ]
    for w in sorted({max(0, c - 1), c, c + 1}):
        if w == c:
            specs.append(author_main_policy(c))
        else:
            specs.append(PolicySpec(f"truncate_w{w}_mu1", "truncate", w, 1, "sensitivity"))
        if m != 1:
            specs.append(PolicySpec(f"truncate_w{w}_mum", "truncate", w, m, "sensitivity"))
    if sum(policy.role == AUTHOR_MAIN_ROLE for policy in specs) != 1:
        raise AssertionError("the policy catalogue must contain exactly one author-main policy")
    return specs


def _validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 1:
        raise ValueError("mask must be one-dimensional")
    return arr


def runs_from_mask(mask: np.ndarray) -> list[tuple[int, int]]:
    arr = _validate_binary_mask(mask)
    if not arr.any():
        return []
    x = np.flatnonzero(arr)
    cuts = np.flatnonzero(np.diff(x) > 1)
    starts = np.concatenate(([0], cuts + 1))
    ends = np.concatenate((cuts, [len(x) - 1]))
    return [(int(x[a]), int(x[b])) for a, b in zip(starts, ends)]


def merge_intervals(intervals: Sequence[tuple[int, int]], max_gap: int = 0) -> list[tuple[int, int]]:
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    out: list[list[int]] = []
    for a, b in intervals:
        if a > b:
            raise ValueError(f"invalid interval {(a, b)}")
        if out and a - out[-1][1] - 1 <= max_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([int(a), int(b)])
    return [(a, b) for a, b in out]


def stage_intervals(mask: np.ndarray, params: StageParams) -> list[tuple[int, int]]:
    """Run extraction, dilation, gap merge, and pre-cooldown minimum length."""
    arr = _validate_binary_mask(mask)
    if min(params.dilation, params.gap) < 0 or params.min_length < 1:
        raise ValueError("invalid stage parameters")
    n = len(arr)
    dilated = [
        (max(0, a - params.dilation), min(n - 1, b + params.dilation))
        for a, b in runs_from_mask(arr)
    ]
    merged = merge_intervals(dilated, params.gap)
    return [(a, b) for a, b in merged if b - a + 1 >= params.min_length]


def apply_policy(stage: Sequence[tuple[int, int]], policy: PolicySpec) -> list[tuple[int, int]]:
    """Apply cooldown after the frozen pre-cooldown stages.

    ``window`` is the number of indices after the last emitted end that remain
    inside cooldown.  Hence, if the previous emitted end is rho, the first
    admissible index is rho + window + 1.
    """
    if policy.window < 0 or policy.post_clip_min_length < 1:
        raise ValueError("invalid policy parameters")
    if policy.kind not in {"coalesce", "drop", "truncate"}:
        raise ValueError(f"unknown policy kind {policy.kind!r}")
    out: list[list[int]] = []
    for a0, b0 in stage:
        a, b = int(a0), int(b0)
        if not out:
            if b - a + 1 >= policy.post_clip_min_length:
                out.append([a, b])
            continue
        gap = a - out[-1][1] - 1
        if gap > policy.window:
            if b - a + 1 >= policy.post_clip_min_length:
                out.append([a, b])
            continue
        if policy.kind == "coalesce":
            out[-1][1] = max(out[-1][1], b)
        elif policy.kind == "drop":
            # Discarded intervals do not reset the timer.
            continue
        else:
            clipped_start = out[-1][1] + policy.window + 1
            if clipped_start <= b and b - clipped_start + 1 >= policy.post_clip_min_length:
                out.append([clipped_start, b])
    return [(a, b) for a, b in out]


def eventize(scores: np.ndarray, threshold: float, params: StageParams, policy: PolicySpec) -> dict[str, Any]:
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("scores must be a finite one-dimensional array")
    raw = s >= float(threshold)
    stage = stage_intervals(raw, params)
    events = apply_policy(stage, policy)
    return {"raw": raw, "stage": stage, "events": events}


def expand_events(
    events: Sequence[tuple[int, int]],
    native_length: int,
    stride: int = 1,
    window_width: int = 1,
) -> list[tuple[int, int]]:
    if native_length < 0 or stride < 1 or window_width < 1:
        raise ValueError("invalid expansion parameters")
    expanded: list[tuple[int, int]] = []
    for a, b in events:
        left = stride * a
        right = stride * b + window_width - 1
        if left >= native_length:
            continue
        expanded.append((left, min(native_length - 1, right)))
    # Preserve one interval per emitted score-index event.  Their union is used
    # for native coverage, but event count and episodes-per-alarm remain tied to
    # the eventizer output rather than to a second, implicit native-rate merge.
    return expanded


def intervals_to_mask(intervals: Sequence[tuple[int, int]], length: int) -> np.ndarray:
    out = np.zeros(length, dtype=bool)
    for a, b in intervals:
        if a < 0 or b >= length:
            raise ValueError(f"interval {(a, b)} outside length {length}")
        out[a : b + 1] = True
    return out


def episodes_from_labels(labels: np.ndarray) -> list[tuple[int, int]]:
    return runs_from_mask(_validate_binary_mask(labels))
