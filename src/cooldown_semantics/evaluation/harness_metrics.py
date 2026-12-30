"""Nominal and attack metrics on emitted alarms (score-index and native units)."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from cooldown_semantics.eventizer.stage import (
    _validate_binary_mask,
    episodes_from_labels,
    eventize,
    expand_events,
    intervals_to_mask,
    runs_from_mask,
)


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def _episode_credit(
    events: Sequence[tuple[int, int]], episodes: Sequence[tuple[int, int]]
) -> tuple[list[float], list[int]]:
    ttd: list[float] = []
    credits_per_alarm = [0] * len(events)
    for ea, eb in episodes:
        best: int | None = None
        for j, (aa, ab) in enumerate(events):
            if aa <= eb and ab >= ea:
                credits_per_alarm[j] += 1
                credited = max(aa, ea)
                best = credited if best is None else min(best, credited)
        ttd.append(float("nan") if best is None else float(best - ea))
    return ttd, credits_per_alarm


def evaluate_nominal(
    scores: np.ndarray,
    threshold: float,
    params: StageParams,
    policy: PolicySpec,
    sample_rate_hz: float,
    stride: int = 1,
    window_width: int = 1,
) -> dict[str, Any]:
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    ev = eventize(scores, threshold, params, policy)
    return _nominal_metrics(
        scores,
        threshold,
        ev["raw"],
        ev["events"],
        sample_rate_hz,
        stride,
        window_width,
    )


def _nominal_metrics(
    scores: np.ndarray,
    threshold: float,
    raw: np.ndarray,
    events: Sequence[tuple[int, int]],
    sample_rate_hz: float,
    stride: int,
    window_width: int,
) -> dict[str, Any]:
    native_length = (len(scores) - 1) * stride + window_width if len(scores) else 0
    native_events = expand_events(events, native_length, stride, window_width)
    score_coverage = sum(b - a + 1 for a, b in events)
    hours = native_length / sample_rate_hz / 3600.0
    raw_coverage = int(raw.sum())
    return {
        "threshold": float(threshold),
        "event_count": len(events),
        "event_rate_per_hour": _safe_ratio(len(events), hours),
        "nominal_duty": _safe_ratio(score_coverage, len(scores)),
        "raw_positive_duty": _safe_ratio(raw_coverage, len(scores)),
        "coverage_positions": score_coverage,
        "nominal_index_length": len(scores),
        "native_length": native_length,
        "events_score": list(events),
        "events_native": native_events,
    }


def evaluate_attack(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    params: StageParams,
    policy: PolicySpec,
    sample_rate_hz: float,
    stride: int = 1,
    window_width: int = 1,
) -> dict[str, Any]:
    lab = _validate_binary_mask(labels)
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    ev = eventize(scores, threshold, params, policy)
    return _attack_metrics(
        scores,
        lab,
        threshold,
        ev["raw"],
        ev["events"],
        sample_rate_hz,
        stride,
        window_width,
    )


def _attack_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    raw: np.ndarray,
    events: Sequence[tuple[int, int]],
    sample_rate_hz: float,
    stride: int,
    window_width: int,
) -> dict[str, Any]:
    lab = _validate_binary_mask(labels)
    native_events = expand_events(events, len(lab), stride, window_width)
    alarm = intervals_to_mask(native_events, len(lab))
    episodes = episodes_from_labels(lab)
    ttd_samples, credits = _episode_credit(native_events, episodes)
    detected = np.isfinite(np.asarray(ttd_samples, dtype=float))
    tp = int(np.count_nonzero(alarm & lab))
    alarm_count = int(alarm.sum())
    attack_count = int(lab.sum())
    durations = [b - a + 1 for a, b in native_events]
    finite_ttd = np.asarray([x for x in ttd_samples if math.isfinite(x)], dtype=float)
    return {
        "threshold": float(threshold),
        "event_count": len(events),
        "raw_positive_duty": _safe_ratio(int(raw.sum()), len(scores)),
        "episode_count": len(episodes),
        "detected_episode_count": int(detected.sum()),
        "episode_recall": _safe_ratio(int(detected.sum()), len(episodes)),
        "attack_time_recall": _safe_ratio(tp, attack_count),
        "temporal_precision": _safe_ratio(tp, alarm_count),
        "attack_partition_duty": _safe_ratio(alarm_count, len(lab)),
        "max_alarm_duration_s": _safe_ratio(max(durations, default=0), sample_rate_hz),
        "max_alarm_fraction": _safe_ratio(max(durations, default=0), len(lab)),
        "mean_episodes_per_alarm": _safe_ratio(sum(credits), len(native_events)),
        "max_episodes_per_alarm": max(credits, default=0),
        "multi_episode_alarm_fraction": _safe_ratio(sum(x > 1 for x in credits), len(native_events)),
        "mean_ttd_detected_s": _safe_ratio(float(finite_ttd.sum()), len(finite_ttd) * sample_rate_hz),
        "median_ttd_detected_s": (
            float(np.median(finite_ttd) / sample_rate_hz) if len(finite_ttd) else float("nan")
        ),
        "events_native": native_events,
        "episodes": episodes,
        "ttd_samples": ttd_samples,
        "alarm_samples": alarm_count,
        "attack_samples": attack_count,
        "true_positive_alarm_samples": tp,
    }
