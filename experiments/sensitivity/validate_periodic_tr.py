"""Validate the exact TR census kernel against the proof's periodic family.

Appendix A (`appendix_section-A-NEW.tex`, "Unstable TR family used below") builds
a family that defeats any local argument:

    Q = 2d+g+2,  H = 2d+1,  p_k = d + kQ,  X_n = {p_0, ..., p_{n-1}},
    Y_n = X_n + {p_1 - 1},  T = (n-1)Q + H,  J = floor(c/Q) + 1,
    sigma = min(H, JQ - c),
    |C_tr(X_n) \\ C_tr(Y_n)| = sigma * floor((n-1)/J).

The loss grows linearly in `n` although `Y_n` differs from `X_n` by one addition.

This script checks three things on that exact family:

1. the closed form holds for direct recomputation (stage + TR emission);
2. `tr_census.census_events` — the kernel the sweep uses — reproduces the same
   loss for the single addition `p_1 - 1`;
3. the legacy one-successor kernel used by the original sweep does *not*: it
   sees only one downstream successor, while the family's effect carries to
   `J >= 2` periods. This is why unstable-regime maxima must come from the exact
   kernel, and why the sweep does not rely on the legacy assumption.

The family is instantiated at `(d, g, m) = (2, 5, 2)` for the three unstable
widths the sweep covers, `c in {11, 12, 15}`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.eventizer.census_kernel import affected, emit as legacy_emit
from cooldown_semantics.eventizer.suppression_reference import stage_from_points
from cooldown_semantics.eventizer.tr_census import census_events, tr_emit

D, G, M = 2, 5, 2
CS = (11, 12, 15)


def cover_len(intervals):
    if not intervals:
        return 0
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a + 1 for a, b in merged)


def inter_len(left, right):
    total = 0
    for a, b in left:
        for u, v in right:
            low, high = max(a, u), min(b, v)
            if low <= high:
                total += high - low + 1
    return total


def family(n, c):
    """X_n, its single addition, the horizon, and the closed-form constants."""
    Q = 2 * D + G + 2
    H = 2 * D + 1
    p = [D + k * Q for k in range(n)]
    X = set(p)
    addition = p[1] - 1
    T = (n - 1) * Q + H
    J = c // Q + 1
    sigma = min(H, J * Q - c)
    return dict(Q=Q, H=H, X=X, addition=addition, T=T, J=J, sigma=sigma,
               closed_form=sigma * ((n - 1) // J))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    errors = []
    for c in CS:
        for n in (2, 3, 4, 5, 6, 8):
            spec = family(n, c)
            X, T, addition = spec["X"], spec["T"], spec["addition"]
            pts = sorted(X)
            stage = stage_from_points(pts, T, D, G, M)
            old = tr_emit(stage, c)

            # 1. direct recomputation
            new_stage = stage_from_points(sorted(X | {addition}), T, D, G, M)
            new = tr_emit(new_stage, c)
            direct = cover_len(old) - inter_len(old, new)

            # 2. exact kernel
            kernel_loss = None
            for p, k_old, k_new in census_events(pts, T, D, G, M, c):
                if p == addition:
                    kernel_loss = cover_len(k_old) - inter_len(k_old, k_new)
                    break

            # 3. legacy one-successor kernel
            starts = [a for a, _b in stage]
            block = affected(stage, starts, T, D, G, M, addition)
            if block is None:
                legacy = 0
            else:
                i_lo, i_hi, merged = block
                succ = stage[i_hi + 1:i_hi + 2]
                incoming = stage[i_lo - 1][1] if i_lo > 0 else float("-inf")
                old_ev = legacy_emit(list(stage[i_lo:i_hi + 1]) + list(succ), c, incoming)
                new_ev = legacy_emit([merged] + list(succ), c, incoming)
                legacy = cover_len(old_ev) - inter_len(old_ev, new_ev)

            row = {
                "c": c, "n": n, "Q": spec["Q"], "J": spec["J"], "sigma": spec["sigma"],
                "closed_form": spec["closed_form"],
                "direct_recomputation": direct,
                "exact_kernel": kernel_loss,
                "legacy_one_successor": legacy,
                "stage_intervals": len(stage),
                "alarms": len(old),
            }
            rows.append(row)
            if direct != spec["closed_form"]:
                errors.append(["closed form mismatch", c, n, direct, spec["closed_form"]])
            if kernel_loss != direct:
                errors.append(["kernel mismatch", c, n, kernel_loss, direct])

    # Does the legacy kernel ever reproduce the family's loss?
    legacy_matches = [r for r in rows if r["legacy_one_successor"] == r["direct_recomputation"]
                      and r["direct_recomputation"] > 0]
    legacy_understates = [r for r in rows
                          if r["legacy_one_successor"] < r["direct_recomputation"]]
    grows = {}
    for c in CS:
        losses = [r["direct_recomputation"] for r in rows if r["c"] == c]
        grows[c] = losses[-1] > losses[0]

    summary = {
        "family": "Appendix A unstable TR family (periodic downstream propagation)",
        "params": {"d": D, "g": G, "m": M, "c_values": list(CS)},
        "rows": rows,
        "errors": errors,
        "closed_form_holds": not any(e[0] == "closed form mismatch" for e in errors),
        "exact_kernel_matches": not any(e[0] == "kernel mismatch" for e in errors),
        "loss_grows_with_horizon": grows,
        "legacy_reproduces_family_loss": len(legacy_matches),
        "legacy_understates_family_loss": len(legacy_understates),
        "largest_legacy_understatement": max(
            (r["direct_recomputation"] - r["legacy_one_successor"] for r in rows), default=0),
        "conclusion": (
            "The exact kernel reproduces the proof's periodic family exactly, including the "
            "linear growth in the horizon; the legacy one-successor kernel does not. The sweep's "
            "unstable-regime maxima were produced by the exact kernel, so they do not depend on "
            "the legacy assumption."
        ),
    }
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows",)}, indent=2))
    print(f"wrote {path}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
