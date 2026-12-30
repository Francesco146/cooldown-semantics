"""Exact incremental calibration sweep for whole-event suppression.

The sweep processes candidate thresholds from high to low. Each score position
enters the support exactly once; the stage is updated with the existing
`affected` stage-locality routine from the census kernel. At every candidate the
suppression event count and score-position duty are computed exactly. No
monotonicity of feasibility is assumed: the selected threshold is the first
feasible candidate in the original ascending candidate list.

This module deliberately does not use TR emission or TR locality. The stage
locality routine is the only reused component; it is exact for regular
eventizers (`m <= d+1`), which is the calibration parameter range (2,5,2).

`calibrate(scores, candidates, budgets, gamma, ...)` returns one record per
candidate plus the selected candidate for each budget.
"""
from __future__ import annotations

import numpy as np

from cooldown_semantics.eventizer.census_kernel import affected


def _add_position(stage, starts, p, T, d, g, m):
    """Insert one support position into the stage representation."""
    aff = affected(stage, starts, T, d, g, m, p)
    if aff is None:
        return stage, starts
    first, last, block = aff
    stage = stage[:first] + [block] + stage[last + 1 :]
    starts = starts[:first] + [block[0]] + starts[last + 1 :]
    return stage, starts


POLICY_KINDS = ("drop", "coalesce", "truncate")


def _policy_metrics(stage, c, kind="drop"):
    """Exact event count and score coverage for one policy, per `apply_policy`.

    * ``drop``     (suppression): discard an interval inside the cooldown; the
      anchor does not move.
    * ``coalesce``: extend the previous alarm to the interval's end.
    * ``truncate`` (TR): emit the suffix starting at ``anchor + c + 1`` when it
      is non-empty; the anchor moves to the interval's end.

    A gap counts the positions strictly between intervals; ``window`` is ``c``.
    """
    if kind not in POLICY_KINDS:
        raise ValueError(f"unknown policy kind {kind!r}")
    count = 0
    coverage = 0
    anchor = None
    for a, b in stage:
        if anchor is None or a - anchor - 1 > c:
            count += 1
            coverage += b - a + 1
            anchor = b
            continue
        if kind == "drop":
            continue
        if kind == "coalesce":
            coverage += b - anchor
            anchor = b
            continue
        start = anchor + c + 1
        if start <= b:
            count += 1
            coverage += b - start + 1
            anchor = b
    return count, coverage


def _supp_metrics(stage, c):
    """Backwards-compatible alias for the suppression metric."""
    return _policy_metrics(stage, c, "drop")


def sweep(scores, candidates, d, g, m, c, stride=1, width=1, sample_rate_hz=1.0,
          kind="drop"):
    """Return per-candidate suppression metrics in ascending candidate order.

    Each record: threshold, event_count, event_rate_per_hour, nominal_duty,
    coverage_positions, native_length.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("scores must be a non-empty finite 1-D array")
    cand = np.asarray(candidates, dtype=float)
    if cand.ndim != 1 or len(cand) == 0 or np.any(np.diff(cand) < 0):
        raise ValueError("candidates must be a non-empty ascending 1-D array")

    T = len(s)
    native_length = (T - 1) * stride + width
    hours = native_length / sample_rate_hz / 3600.0
    order = np.argsort(s, kind="mergesort")[::-1]
    sorted_scores = s[order]

    metrics = [None] * len(cand)
    stage = []
    starts = []
    ptr = 0
    for idx in range(len(cand) - 1, -1, -1):
        tau = float(cand[idx])
        while ptr < T and sorted_scores[ptr] >= tau:
            stage, starts = _add_position(stage, starts, int(order[ptr]), T, d, g, m)
            ptr += 1
        count, coverage = _policy_metrics(stage, c, kind)
        metrics[idx] = {
            "threshold": tau,
            "event_count": count,
            "event_rate_per_hour": count / hours,
            "nominal_duty": coverage / T,
            "coverage_positions": coverage,
            "native_length": native_length,
            "candidate_index": idx,
        }
    return metrics


def select_lowest(metrics, budgets, gamma):
    """First feasible candidate for each budget, without monotonicity assumptions."""
    selected = {}
    for budget in budgets:
        selected[float(budget)] = None
        for record in metrics:
            if (
                record["event_rate_per_hour"] <= float(budget)
                and record["nominal_duty"] <= gamma
            ):
                selected[float(budget)] = record
                break
    return selected
