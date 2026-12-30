#!/usr/bin/env python3
"""Deterministic verification of assumption-necessity counterexamples.

The grouped-addition bound is proved for regular (m <= d+1) stable
(c < 2d+g+2) TR.  This script verifies explicit single-addition witnesses
showing that the bound itself fails in the unstable regime: the random search
that found them is not needed to check them; the witnesses are fixed here and
re-evaluated exactly with reference/independent_eventizer/common.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "reference" / "independent_eventizer"))
import common as C  # noqa: E402

RESULTS = None

WITNESSES = [
    {"label": "unstable_c12", "d": 2, "g": 5, "m": 2, "c": 12, "T": 40,
     "X": [11, 22, 33], "A": [0]},
    {"label": "unstable_c11", "d": 2, "g": 5, "m": 2, "c": 11, "T": 60,
     "X": [6, 25, 36, 50, 52], "A": [14]},
    {"label": "unstable_c15", "d": 2, "g": 5, "m": 2, "c": 15, "T": 60,
     "X": [16, 31, 44, 45, 54], "A": [4]},
]


def to_mask(events):
    mask = 0
    for a, b in events:
        mask |= ((1 << (b - a + 1)) - 1) << a
    return mask


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="output JSON (e.g. <work>/results/retention/assumption_counterexamples.json)")
    args = parser.parse_args()
    out = {"schema": "STABILITY_COUNTEREXAMPLES/1",
           "note": ("In the unstable TR regime the grouped-addition bound "
                    "|C_TR(X)\\C_TR(Y)| <= lambda can fail already for one addition "
                    "(A singleton, admissible under the grouped condition). "
                    "Witnesses found by deterministic random search and re-verified "
                    "independently here."),
           "witnesses": []}
    for w in WITNESSES:
        d, g, m, c, T = w["d"], w["g"], w["m"], w["c"], w["T"]
        X, A = w["X"], w["A"]
        stX = C.stage_from_points(X, T, d, g, m)
        Y = sorted(set(X) | set(A))
        stY = C.stage_from_points(Y, T, d, g, m)
        evX = C.tr_emit(stX, c)
        evY = C.tr_emit(stY, c)
        loss = (to_mask(evX) & ~to_mask(evY)).bit_count()
        lam = C.lam(c, g)
        # grouped condition: A inside one stage interval of S(Y)
        a_in = [jm for jm in stY if all(jm[0] <= p <= jm[1] for p in A)]
        out["witnesses"].append({
            **w, "lambda": lam, "stable": C.stable_tr(c, d, g),
            "regular": C.regular(m, d),
            "loss": loss, "bound_violated": loss > lam,
            "A_in_one_stage_interval_of_Y": bool(a_in),
            "stage_X": stX, "stage_Y": stY,
            "events_X": evX, "events_Y": evY,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for w in out["witnesses"]:
        print(w["label"], "T", w["T"], "lambda", w["lambda"], "loss", w["loss"],
              "violated", w["bound_violated"], "grouped", w["A_in_one_stage_interval_of_Y"])


if __name__ == "__main__":
    main()
