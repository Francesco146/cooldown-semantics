"""Validate the policy-aware calibration sweep against the harness.

`calibrate_sweep.sweep` updates the stage incrementally and computes each
policy's event count and score coverage from the stage. the canonical eventizer
recomputes the stage from the raw mask and applies `apply_policy`. The two must
agree exactly for every candidate, for all three policies and a range of `c`,
including `c = 6` and `c = 10`.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics import eventizer as ev
from cooldown_semantics.calibration import selection
from cooldown_semantics.calibration.sweep import sweep
from cooldown_semantics.evaluation.harness_metrics import evaluate_nominal

KINDS = ("drop", "coalesce", "truncate")


def policy_for(kind, c):
    if kind == "truncate":
        return ev.author_main_policy(c)
    return ev.PolicySpec(f"{kind}_c", kind, c, 1, "comparison")


def main():
    rng = random.Random(20261206)
    cases = 0
    compared = 0
    for trial in range(60):
        T = rng.randint(1, 60)
        d = rng.randint(0, 2)
        g = rng.randint(0, 5)
        m = rng.randint(1, min(3, d + 1))  # regular eventizer, as in calibration
        stride, width = rng.choice(((1, 1), (8, 64)))
        sample_rate = rng.choice((1.0, 0.5, 2.0))
        scores = np.array([round(rng.uniform(0.0, 10.0), 3) for _ in range(T)])
        candidates = selection.exhaustive_candidates(scores)
        params = ev.StageParams(d, g, m)
        for c in (0, 1, 5, 6, 10):
            for kind in KINDS:
                policy = policy_for(kind, c)
                records = sweep(scores, candidates, d, g, m, c, stride, width,
                                sample_rate, kind=kind)
                for idx in range(len(candidates)):
                    nominal = evaluate_nominal(
                        scores, float(candidates[idx]), params, policy,
                        sample_rate, stride, width,
                    )
                    ours = records[idx]
                    if ours["event_count"] != len(nominal["events_native"]):
                        raise AssertionError(
                            f"trial {trial} {kind} c={c} idx={idx}: event count "
                            f"{ours['event_count']} != {len(nominal['events_native'])}"
                        )
                    if abs(ours["nominal_duty"] - nominal["nominal_duty"]) > 1e-12:
                        raise AssertionError(
                            f"trial {trial} {kind} c={c} idx={idx}: duty "
                            f"{ours['nominal_duty']} != {nominal['nominal_duty']}"
                        )
                    if ours["event_rate_per_hour"] != nominal["event_rate_per_hour"]:
                        if abs(ours["event_rate_per_hour"] - nominal["event_rate_per_hour"]) > 1e-9:
                            raise AssertionError(
                                f"trial {trial} {kind} c={c} idx={idx}: rate"
                            )
                    compared += 1
                cases += 1
    print(f"cases={cases} candidate-evaluations compared={compared}")
    print("CALIBRATION SWEEP VALIDATION: PASS")


if __name__ == "__main__":
    main()
