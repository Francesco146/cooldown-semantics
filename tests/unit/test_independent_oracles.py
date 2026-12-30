#!/usr/bin/env python3
"""Independent masking oracles agree with the canonical package.

`reference/independent_masking_verifier/` holds oracles written separately from the
package: a pure-Python candidate-domain oracle and an exact coalescing-monotonicity
checker. They are loaded here and compared bitwise / exhaustively against the canonical
implementation, with the coalescing checker also exercised on an injected faulty oracle
so that a passing run is not vacuous.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "reference" / "independent_masking_verifier"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np

import coal_monotone
import quantile_oracle
from cooldown_semantics.calibration import selection
from cooldown_semantics.eventizer import census_kernel as K


def check_candidate_domains():
    rng = np.random.default_rng(2026)
    cases = [
        np.sort(rng.normal(size=64)),
        np.array([1.25]),
        np.array([0.0, 0.0, 3.5]),
        np.linspace(-2.0, 2.0, 17),
    ]
    for scores in cases:
        oracle_ex = quantile_oracle.exhaustive(list(scores))
        package_ex = selection.exhaustive_candidates(scores)
        assert [float(x).hex() for x in package_ex] == [x.hex() for x in oracle_ex], scores
        oracle_pg = quantile_oracle.published_grid(list(scores), 5000)
        package_pg = selection.published_grid_candidates(scores)
        assert [float(x).hex() for x in package_pg] == [x.hex() for x in oracle_pg], scores
        quantile_oracle.selfcheck(list(scores))
    print("candidate domains: %d cases agree bitwise with the pure-Python oracle" % len(cases))


def check_coalescing_monotonicity():
    rng = random.Random(7)
    checked = 0
    for _ in range(40):
        T = rng.randint(8, 40)
        pts = [t for t in range(T) if rng.random() < rng.choice((0.1, 0.25, 0.5))]
        n, bad = coal_monotone.check_cell(K, pts, T, 2, 5, 2, 10)
        assert not bad, (T, pts, bad[:3])
        m, diffs = coal_monotone.validate_local(K, pts, T, 2, 5, 2, 10)
        assert not diffs, (T, pts, diffs[:3])
        checked += n
    # negative control: an injected faulty coalescing oracle must be detected
    n, bad = coal_monotone.check_cell(
        K, [5, 20], 40, 2, 5, 2, 10, coal_fn=coal_monotone.faulty_shift_oracle
    )
    assert bad, "injected faulty oracle was not rejected"
    print("coalescing monotonicity: %d admissible positions, 0 violations; faulty oracle rejected" % checked)


def main():
    check_candidate_domains()
    check_coalescing_monotonicity()
    print("INDEPENDENT MASKING ORACLES: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
