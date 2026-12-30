#!/usr/bin/env python3
"""Deterministic small-fixture integration test of the stage interfaces."""
from __future__ import annotations
import random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "reference" / "independent_eventizer") not in sys.path: sys.path.insert(0, str(ROOT / "reference" / "independent_eventizer"))
import common as independent_eventizer
from cooldown_semantics import eventizer as ev
from cooldown_semantics.calibration import selection
from cooldown_semantics.evaluation.coverage import EventIndex, expand_events
from cooldown_semantics.evaluation.harness_metrics import evaluate_attack, evaluate_nominal
from cooldown_semantics.eventizer.coal_census import coal_emit
from cooldown_semantics.eventizer.suppression_fast import census_events as supp_fast_census
from cooldown_semantics.eventizer.suppression_reference import census as supp_reference_census, stage_from_points, suppression_emit
from cooldown_semantics.eventizer.tr_census import tr_emit
from cooldown_semantics.robustness import retention as R

def main():
    rng = np.random.default_rng(20261227); T = 240
    nominal = rng.normal(size=T); attack = rng.normal(size=T); attack[150:170] += 4.0
    labels = np.zeros(T, dtype=bool); labels[150:170] = True
    episodes = ev.episodes_from_labels(labels); params = ev.StageParams(2, 5, 2)
    candidates = selection.exhaustive_candidates(nominal)
    tr_policy = ev.author_main_policy(6)
    threshold = selection.calibrate(nominal, candidates, 1.0, 1.0, params, tr_policy, 1.0)
    assert threshold["feasible"] and threshold["threshold"] is not None
    events = ev.eventize(attack, threshold["threshold"], params, tr_policy)["events"]
    native = expand_events(events, T, 1, 1)
    ids = EventIndex(native).ids(episodes, "overlap")
    pts = R.support_points(attack, threshold["threshold"])
    stage10 = stage_from_points(pts, T, 2, 5, 2)
    assert [tuple(x) for x in stage10] == independent_eventizer.stage_from_points(pts, T, 2, 5, 2)
    assert tr_emit(stage10, 6) == events
    assert ids == EventIndex(independent_eventizer.expand_events(events, T, 1, 1)).ids(episodes, "overlap")
    nominal_metric = evaluate_nominal(nominal, threshold["threshold"], params, tr_policy, 1.0)
    assert nominal_metric["event_count"] >= 0 and 0 <= nominal_metric["nominal_duty"] <= 1
    attack_metric = evaluate_attack(attack, labels, threshold["threshold"], params, tr_policy, 1.0)
    assert attack_metric["episode_count"] == len(episodes)
    ref = list(supp_reference_census(pts, T, 2, 5, 2, 10)); fast = list(supp_fast_census(pts, T, 2, 5, 2, 10))
    assert len(ref) == len(fast) == T - len(pts)
    suffixes, lam = R.masking_immune_suffixes(stage10, 10)
    assert lam == 4 and all(a <= b for a, b in suffixes)
    event10 = suppression_emit(stage10, 10)
    if event10:
        frac = R.intersect_count(R.merge_intervals(event10), 0, T - 1) / T
        assert 0 <= frac <= 1
    random.seed(11)
    for _ in range(30):
        X = sorted({random.randrange(40) for _ in range(random.randint(2, 8))})
        add = next(p for p in range(40) if p not in set(X))
        old = coal_emit(stage_from_points(X, 40, 2, 5, 2), 6)
        new = coal_emit(stage_from_points(sorted(X + [add]), 40, 2, 5, 2), 6)
        new_iv = independent_eventizer.merge_intervals(new)
        assert not R.union_native_from_score_intervals(R.merge_intervals([(a, b) for a, b in old if not any(u <= a and b <= v for u, v in new_iv)]), T, 1, 1)
    constant = np.zeros(40)
    infeasible = selection.calibrate(constant, np.array([0.0]), 0.0, 0.5, params, ev.PolicySpec("drop", "drop", 6, 1), 1.0)
    assert infeasible["feasible"] is False
    print("PIPELINE SYNTHETIC INTEGRATION: PASS")
    return 0
if __name__ == "__main__": raise SystemExit(main())
