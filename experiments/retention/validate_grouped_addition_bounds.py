#!/usr/bin/env python3
"""Independent exhaustive validator for the grouped-addition masking bound
and the observation-budget composition (Task 1.4).

Exact enumeration over small horizons T:
  for every final support Y (subset of {0..T-1})
    for every non-empty addition group A subset of Y (baseline X = Y\\A):
      * condition G: all positions of A belong to one stage interval of S(Y)
        (if yes, this is an admissible grouped addition)
      * loss = |C_TR(X) \\ C_TR(Y)|
      * check loss <= lambda (grouped lemma)
      * block composition: k_min = minimum number of contiguous blocks of
        length L covering A (greedy); check loss <= k_min * lambda
        (and report k_min distribution and any condition failures)

All parameters d,g,m,c and horizons T are explicit.  Counterexamples are
recorded with the smallest witness found.  The validator imports only
reference/independent_eventizer/common.py (an independent implementation of the eventizer/policies).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "reference" / "independent_eventizer"))
import common as C  # noqa: E402

RESULTS = None

CONFIGS = [
    # label, d, g, m, c, T_list, L_block
    # Reference eventizer (d=2,g=5,m=2): all stable sweep widths, T up to 14.
    ("ref_stable_c5", 2, 5, 2, 5, [4, 6, 8, 10, 11, 12, 13, 14], 8),
    ("ref_stable_c6", 2, 5, 2, 6, [8, 10, 11, 12, 13, 14], 8),
    ("ref_stable_c8", 2, 5, 2, 8, [8, 10, 11, 12, 13, 14], 8),
    ("ref_stable_c10", 2, 5, 2, 10, [8, 10, 11, 12, 13, 14], 8),
    # Unstable widths for the reference eventizer (proof scope check).
    ("ref_unstable_c11", 2, 5, 2, 11, [10, 12, 13, 14], 8),
    ("ref_unstable_c12", 2, 5, 2, 12, [10, 12, 13, 14], 8),
    ("ref_unstable_c15", 2, 5, 2, 15, [10, 12, 13], 8),
    # Representative regular variations of d, g, m.
    ("d0_g5_m1_c5", 0, 5, 1, 5, [4, 6, 8, 10, 12], 8),
    ("d1_g2_m2_c5", 1, 2, 2, 5, [5, 6, 8, 10, 12], 8),
    ("d1_g0_m1_c4", 1, 0, 1, 4, [5, 6, 8, 10, 12], 8),
    ("d2_g3_m3_c8", 2, 3, 3, 8, [6, 8, 10, 12, 13], 8),
    ("d3_g4_m2_c9", 3, 4, 2, 9, [6, 8, 10, 12, 13], 8),
    ("d2_g5_m2_c0", 2, 5, 2, 0, [6, 8, 10, 12], 8),
    # Nonregular eventizers (regularity scope check; block condition may fail).
    ("d2_g5_m4_nonreg", 2, 5, 4, 10, [8, 10, 12, 13], 8),
    ("d1_g2_m4_nonreg", 1, 2, 4, 5, [5, 6, 8, 10, 12], 8),
    ("d1_g2_m5_nonreg", 1, 2, 5, 5, [5, 6, 8, 10], 8),
    # Boundary horizons relative to d, m (small horizons, T<m, clipping).
    ("ref_T1_vacuous", 2, 5, 2, 10, [1], 8),
    ("ref_T2", 2, 5, 2, 10, [2], 8),
    ("ref_T3", 2, 5, 2, 10, [3], 8),
    ("ref_T5", 2, 5, 2, 10, [5], 8),
    ("m4_T2_T3_T4", 2, 5, 4, 10, [2, 3, 4], 8),
]

def stage_masks_for(T, d, g, m):
    """Precompute stage masks and coverage mask for every support bitmask."""
    n = 1 << T
    stage_masks_all = [None] * n
    cov = [0] * n
    for s in range(n):
        pts = [i for i in range(T) if (s >> i) & 1]
        st = C.stage_from_points(pts, T, d, g, m)
        stage_masks_all[s] = [((1 << (b - a + 1)) - 1) << a for a, b in st]
        events = C.tr_emit(st, 0)  # placeholder, replaced per c below
    return stage_masks_all


def eval_config(d, g, m, c, T, L):
    lam = C.lam(c, g)
    stable = C.stable_tr(c, d, g)
    reg = C.regular(m, d)
    n = 1 << T
    stage_masks = [None] * n
    cov = [0] * n
    for s in range(n):
        pts = [i for i in range(T) if (s >> i) & 1]
        st = C.stage_from_points(pts, T, d, g, m)
        stage_masks[s] = [((1 << (b - a + 1)) - 1) << a for a, b in st]
        events = C.tr_emit(st, c)
        mask = 0
        for a, b in events:
            mask |= ((1 << (b - a + 1)) - 1) << a
        cov[s] = mask

    # helpers for block cover
    def k_blocks(A):
        k = 0
        rem = A
        while rem:
            low = (rem & -rem).bit_length() - 1
            # one block of length L covering [low, low+L-1]
            rem &= ~(((1 << L) - 1) << low)
            k += 1
        return k

    total = 0
    grouped = 0
    grouped_comp = 0
    violations_grouped = []
    violations_comp = []
    grouped_block_condition_failures = 0
    max_loss_grouped = -1
    max_loss_comp_slack = -10**9
    max_k = 0
    K_hist = {}
    first_counterexample = None
    block_fail_witness = None
    for Y in range(n):
        sm = stage_masks[Y]
        CY = cov[Y]
        # enumerate nonempty submasks A of Y
        A = Y
        while A:
            if A & Y:  # always
                pass
            X = Y ^ A
            loss = (cov[X] & ~CY).bit_count()
            # condition: A contained in one stage interval mask of Y
            in_one = False
            for jm in sm:
                if (A & ~jm) == 0:
                    in_one = True
                    break
            k = k_blocks(A)
            if k > max_k:
                max_k = k
            K_hist[k] = K_hist.get(k, 0) + 1
            if in_one:
                grouped += 1
                if loss > max_loss_grouped:
                    max_loss_grouped = loss
                if loss > lam:
                    violations_grouped.append({"X": X, "A": A, "Y": Y, "loss": loss, "k": k})
                if L is not None:
                    # A may be covered by k blocks of length L; grouped bound not
                    # applied per block here; block composition check below is for k_min
                    pass
            # block composition check: loss <= k * lam for k blocks of length L
            if loss > k * lam:
                violations_comp.append({"X": X, "A": A, "Y": Y, "loss": loss, "k": k})
            slack = loss - k * lam
            if slack > max_loss_comp_slack:
                max_loss_comp_slack = slack
            # block condition: A must fit in one stage interval if k == 1 and
            # block of length L? Not necessarily; check separately: if A is
            # contained in a length-L interval (i.e. can be covered by 1 block)
            # and regular/stable/T>=m, additions should be in one stage interval
            if in_one:
                if k == 1 and L is not None:
                    grouped_comp += 1
            else:
                if k == 1 and L is not None:
                    grouped_block_condition_failures += 1
                    if block_fail_witness is None:
                        block_fail_witness = {"X": X, "A": A, "Y": Y}
            total += 1
            A = (A - 1) & Y
    res = {
        "d": d, "g": g, "m": m, "c": c, "T": T, "lambda": lam,
        "stable": stable, "regular": reg,
        "comparisons": total,
        "grouped_admissible": grouped,
        "violations_grouped": len(violations_grouped),
        "grouped_first_counterexample": (violations_grouped[:3] if violations_grouped else None),
        "max_loss_grouped": max_loss_grouped,
        "block_len": L,
        "block_composition_violations": len(violations_comp),
        "block_first_counterexample": (violations_comp[:3] if violations_comp else None),
        "max_loss_minus_k_lambda": max_loss_comp_slack,
        "max_k_blocks": max_k,
        "k_minus_hist": dict(sorted(K_hist.items())),
        "length_L_block_not_in_one_stage_interval": grouped_block_condition_failures,
        "length_L_block_condition_witness": block_fail_witness,
    }
    res["pass_grouped"] = (len(violations_grouped) == 0)
    res["pass_composition"] = (len(violations_comp) == 0)
    return res


def random_counterexample_search(d, g, m, c, T_values=(20, 30, 40, 60), trials=4000, seed=7):
    """Deterministic random search for single-addition loss > lambda (shared regime)."""
    import random
    lam = C.lam(c, g)
    rng = random.Random(seed)
    best = None
    found = None
    for T in T_values:
        for _ in range(trials):
            p = rng.uniform(0.08, 0.55)
            pts = [i for i in range(T) if rng.random() < p]
            if not pts:
                continue
            X = pts
            free = [i for i in range(T) if i not in set(X)]
            if not free:
                continue
            add = rng.choice(free)
            stx = C.stage_from_points(X, T, d, g, m)
            sty = C.stage_from_points(sorted(set(X) | {add}), T, d, g, m)
            evx = C.tr_emit(stx, c)
            evy = C.tr_emit(sty, c)
            def to_mask(ev):
                mask = 0
                for a, b in ev:
                    mask |= ((1 << (b - a + 1)) - 1) << a
                return mask
            loss = (to_mask(evx) & ~to_mask(evy)).bit_count()
            if best is None or loss > best["loss"]:
                best = {"T": T, "loss": loss, "X": sorted(X), "A": [add],
                        "lambda": lam, "stage_X": stx, "stage_Y": sty,
                        "events_X": evx, "events_Y": evy}
            if loss > lam and found is None:
                found = dict(best)
                return {"lambda": lam, "found": True, "witness": found}
    return {"lambda": lam, "found": False, "best": best}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="output JSON (e.g. <work>/results/retention/grouped_validation.json)")
    args = parser.parse_args()
    out = {"schema": "GROUPED_ADDITION_VALIDATION/1",
           "note": ("Exhaustive per-support-pair validation over small horizons. "
                    "The lemma tested: for X subset Y=X union A with A nonempty and all "
                    "positions of A inside one stage interval of S(Y), "
                    "|C_TR(X)\\C_TR(Y)| <= lambda. Composition tested: if A is covered by "
                    "k_min contiguous blocks of length L (greedy minimum), "
                    "loss <= k_min*lambda."),
           "configs": []}
    t0 = time.perf_counter()
    for label, d, g, m, c, T_list, L in CONFIGS:
        for T in T_list:
            t = time.perf_counter()
            r = eval_config(d, g, m, c, T, L)
            r["label"] = label
            r["seconds"] = round(time.perf_counter() - t, 3)
            out["configs"].append(r)
            print(f"{label} T={T}: pairs={r['comparisons']} grouped={r['grouped_admissible']} "
                  f"violG={r['violations_grouped']} maxG={r['max_loss_grouped']} "
                  f"violC={r['block_composition_violations']} passG={r['pass_grouped']} "
                  f"passC={r['pass_composition']} ({r['seconds']}s)", flush=True)
    out["assumption_necessity"] = {
        "note": ("Stability c < 2d+g+2 is necessary in general: explicit single-addition "
                 "counterexamples in the unstable regime are verified independently by "
                 "experiments/retention/verify_stability_counterexamples.py."),
        "verified_counterexamples_file": "results/retention/assumption_counterexamples.json",
    }
    out["totals"] = {
        "comparisons": sum(r["comparisons"] for r in out["configs"]),
        "grouped_admissible": sum(r["grouped_admissible"] for r in out["configs"]),
        "grouped_violations_stable_regular": sum(r["violations_grouped"] for r in out["configs"]
                                                 if r["stable"] and r["regular"]),
        "grouped_violations_all": sum(r["violations_grouped"] for r in out["configs"]),
        "composition_violations_stable_regular": sum(r["block_composition_violations"] for r in out["configs"]
                                                     if r["stable"] and r["regular"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("TOTAL", out["totals"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
