"""Candidate thresholds and first-feasible nominal calibration."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from cooldown_semantics.eventizer.stage import (
    PolicySpec,
    StageParams,
    apply_policy,
    stage_intervals,
)
from cooldown_semantics.evaluation.harness_metrics import (
    _nominal_metrics,
    evaluate_nominal,
)


def nominal_sweep_policies(
    scores: np.ndarray,
    candidates: Sequence[float],
    params: StageParams,
    policies: Sequence[PolicySpec],
    sample_rate_hz: float,
    stride: int = 1,
    window_width: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate every candidate once, sharing raw support and stage across policies."""
    s = np.asarray(scores, dtype=float)
    out = {policy.name: [] for policy in policies}
    for threshold in np.asarray(candidates, dtype=float):
        raw = s >= threshold
        stage = stage_intervals(raw, params)
        for policy in policies:
            events = apply_policy(stage, policy)
            out[policy.name].append(
                _nominal_metrics(
                    s,
                    float(threshold),
                    raw,
                    events,
                    sample_rate_hz,
                    stride,
                    window_width,
                )
            )
    return out


def select_streaming(
    scores: np.ndarray,
    candidates: Sequence[float],
    params: StageParams,
    policies: Sequence[PolicySpec],
    budgets: Sequence[float],
    gamma: float,
    sample_rate_hz: float,
    stride: int = 1,
    window_width: int = 1,
) -> dict[tuple[str, float], dict[str, Any]]:
    """Memory-bounded equivalent of nominal_sweep_policies + select_from_sweep.

    select_from_sweep returns the FIRST candidate, in index order, meeting both
    constraints.  Evaluating candidates in the same order and recording the first
    hit per (policy, budget) yields the identical selection without materialising
    the sweep.  Verified bit-for-bit against a full-sweep reference run.
    """
    s_arr = np.asarray(scores, dtype=float)
    pending = {(p.name, float(b)) for p in policies for b in budgets}
    found: dict[tuple[str, float], dict[str, Any]] = {}
    for idx, threshold in enumerate(np.asarray(candidates, dtype=float)):
        if not pending:
            break
        raw = s_arr >= threshold
        stage = stage_intervals(raw, params)
        for policy in policies:
            keys = [k for k in pending if k[0] == policy.name]
            if not keys:
                continue
            events = apply_policy(stage, policy)
            metric = _nominal_metrics(
                s_arr, float(threshold), raw, events, sample_rate_hz, stride, window_width
            )
            for key in keys:
                if metric["event_rate_per_hour"] <= key[1] and metric["nominal_duty"] <= gamma:
                    found[key] = {"feasible": True, "candidate_index": idx, **metric}
                    pending.discard(key)
    for key in pending:
        found[key] = {"feasible": False, "candidate_index": None}
    return found


def select_from_sweep(
    sweep: Sequence[dict[str, Any]], budget_per_hour: float, gamma: float
) -> dict[str, Any]:
    for idx, metric in enumerate(sweep):
        if metric["event_rate_per_hour"] <= budget_per_hour and metric["nominal_duty"] <= gamma:
            return {"feasible": True, "candidate_index": idx, **metric}
    return {"feasible": False, "candidate_index": None}


def exhaustive_candidates(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("candidate generation requires non-empty finite scores")
    unique = np.unique(s)
    empty = np.nextafter(unique[-1], np.inf)
    if not empty > unique[-1]:
        empty = unique[-1] + max(1.0, abs(unique[-1])) * np.finfo(float).eps
    return np.concatenate((unique, [empty]))


def published_grid_candidates(scores: np.ndarray, size: int = 5000) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("candidate generation requires non-empty finite scores")
    q = np.linspace(0.05, 0.9999, int(size))
    return np.unique(np.quantile(s, q, method="linear"))


def calibrate(
    scores: np.ndarray,
    candidates: np.ndarray,
    budget_per_hour: float,
    gamma: float,
    params: StageParams,
    policy: PolicySpec,
    sample_rate_hz: float,
    stride: int = 1,
    window_width: int = 1,
) -> dict[str, Any]:
    if budget_per_hour < 0 or not 0 <= gamma <= 1:
        raise ValueError("invalid calibration constraints")
    for idx, threshold in enumerate(np.asarray(candidates, dtype=float)):
        metric = evaluate_nominal(
            scores, threshold, params, policy, sample_rate_hz, stride, window_width
        )
        if metric["event_rate_per_hour"] <= budget_per_hour and metric["nominal_duty"] <= gamma:
            return {"feasible": True, "candidate_index": idx, **metric}
    return {"feasible": False, "candidate_index": None}
