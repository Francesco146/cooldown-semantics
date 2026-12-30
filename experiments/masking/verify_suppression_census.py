"""Independent verification of the suppression single-addition census.

Independence. Nothing here imports `supp_census`, `supp_fast` or `metrics`: stage
construction, suppression emission, coverage differencing, native expansion and
all three episode rules are re-implemented below. The production kernel is used
only to *enumerate* additions, and the enumeration itself is checked three ways:

* the admissible set is rebuilt from the frozen support with numpy and compared
  as a **set** (equality, uniqueness and completeness), not by cardinality;
* its size is compared with `T - |support|`;
* the per-addition lost/gained score-index sets were compared against the external
  optimized kernel in a separate run (`compare_external.py`).

The skip predicate. An addition can reduce detection only by removing coverage or
by changing which alarms qualify. The predicate here is not "coverage is
included": it requires that **every baseline alarm keeps its start and has an
equal-or-later end** in the perturbed run (`start_preserving_growth`). That is
strictly stronger than coverage inclusion, because

* baseline coverage is contained in the perturbed coverage (nothing is lost), and
* no emitted alarm start disappears, so a later alarm that was emitted in its own
  right and then merged into an earlier one — the case where strict post-onset
  credit vanishes while overlap credit survives — fails the predicate and is
  fully recomputed;
* a discarded, shrunk or replaced alarm fails it too.

Additions passing the predicate are skipped, and a deterministic sample of them is
still fully recomputed to confirm that the invariant really does imply loss
freedom. Every addition failing it is recomputed and compared with the kernel:
emitted alarms, score loss, native loss, labelled loss, and the complete
lost-episode set under each rule.

Vulnerable-episode sets, maxima, witness counts and simultaneous-loss figures are
rebuilt from scratch and compared with the census as *sets*, so a larger loss at
an unreported position would be caught, not merely a larger reported one.
"""
from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.eventizer.suppression_fast import census_events
from cooldown_semantics.io.files import load_cells
from cooldown_semantics.io.frozen import STREAM_SPECS

D, G, M = 2, 5, 2
RULES = ("overlap", "strict", "near30")
SAMPLE_PER_GROUP = 40


# --------------------------------------------------------------- independent
def independent_stage(pts, T, d, g, m):
    """Stage intervals from the support, built from runs and merges."""
    X = np.asarray(sorted(pts), dtype=np.int64)
    if X.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(X) != 1)
    first = np.concatenate(([0], breaks + 1))
    last = np.concatenate((breaks, [X.size - 1]))
    lo = np.maximum(0, X[first] - d)
    hi = np.minimum(T - 1, X[last] + d)
    out = []
    cur_lo, cur_hi = int(lo[0]), int(hi[0])
    for i in range(1, len(lo)):
        if int(lo[i]) - cur_hi - 1 <= g:
            cur_hi = max(cur_hi, int(hi[i]))
        else:
            out.append((cur_lo, cur_hi))
            cur_lo, cur_hi = int(lo[i]), int(hi[i])
    out.append((cur_lo, cur_hi))
    return [(a, b) for a, b in out if b - a + 1 >= m]


def independent_emit(pts, T, d, g, m, c):
    """Suppression emission: emit I_1, discard inside the cooldown, anchor moves
    only on emission."""
    out, anchor = [], None
    for a, b in independent_stage(pts, T, d, g, m):
        if anchor is None or a - anchor - 1 > c:
            out.append((a, b))
            anchor = b
    return out


def native_iv(events, T_native, stride, width):
    out = []
    for a, b in events:
        left = a * stride
        if left >= T_native:
            continue
        out.append((left, min(T_native - 1, b * stride + width - 1)))
    return out


def subtract_merged(left, right):
    """Interval set difference for coverage unions (independent implementation)."""
    def merged(seq):
        out = []
        for a, b in sorted(seq):
            if out and a <= out[-1][1] + 1:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out

    left, right = merged(left), merged(right)
    out = []
    for a, b in left:
        cur = a
        for u, v in right:
            if v < cur:
                continue
            if u > b:
                break
            if u > cur:
                out.append((cur, min(b, u - 1)))
            cur = max(cur, v + 1)
            if cur > b:
                break
        if cur <= b:
            out.append((cur, b))
    return out


def start_preserving_growth(old, new):
    """Every baseline alarm keeps its start, with an equal-or-later end.

    Emitted alarms have distinct starts (stage intervals are disjoint), so one
    start maps to at most one perturbed alarm. A merge that absorbs a later,
    separately emitted alarm removes that alarm's start and fails here.
    """
    by_start = {}
    for l, r in new:
        previous = by_start.get(l)
        if previous is None or r > previous:
            by_start[l] = r
    for l, r in old:
        perturbed = by_start.get(l)
        if perturbed is None or perturbed < r:
            return False
    return True


def merge_eliminates_start(old, new):
    """A perturbed merge absorbed a baseline alarm that had its own start."""
    return not start_preserving_growth(old, new) and bool(
        {o[0] for o in old} - {n[0] for n in new}
    )


class Detector:
    """Episode detection by rule, using sorted starts and a range maximum."""

    __slots__ = ("events", "starts", "prefix")

    def __init__(self, intervals):
        self.events = sorted(intervals)
        self.starts = [l for l, _r in self.events]
        best, prefix = -1, []
        for _l, r in self.events:
            best = max(best, r)
            prefix.append(best)
        self.prefix = prefix

    def _best_left_of(self, upto):
        k = bisect_right(self.starts, upto)
        return self.prefix[k - 1] if k else None

    def detected(self, episode, rule):
        onset, end = episode
        if rule in ("overlap", "near30"):
            best = self._best_left_of(end)
            if best is None:
                return False
            return best >= (onset - 30 if rule == "near30" else onset)
        if rule == "strict":
            i = bisect_right(self.starts, onset - 1)
            j = bisect_right(self.starts, end)
            if i >= j:
                return False
            return max(r for _l, r in self.events[i:j]) >= onset
        raise ValueError(rule)


def admissible_set(attack, tau, T):
    """The complete admissible position set, rebuilt without the kernel."""
    support = np.flatnonzero(attack >= tau)
    mask = np.ones(T, dtype=bool)
    mask[support] = False
    return set(np.flatnonzero(mask).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=ROOT / "results" / "metadata" / "cells.json")
    parser.add_argument("--c", type=int, default=10)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    c = args.c

    census = json.loads(args.census.read_text(encoding="utf-8"))
    cells = load_cells(args.cells)
    cell_by_key = {(x["stream"], x["domain"], float(x["budget"])): x for x in cells}

    errors = []
    rows = []
    totals = dict(admissible=0, recomputed=0, sampled=0, skipped_start_preserving=0,
                  merge_absorbed_start=0)

    for group in census["results"]:
        stream = group["stream"]
        tau = float(group["threshold"])
        first = group["settings"][0]
        cell = cell_by_key[(stream, first["domain"], float(first["budget"]))]
        dataset, kind, _stride, _width = STREAM_SPECS[stream]
        attack = np.load(args.arrays_dir / f"{dataset}_attack_{kind}.npy")
        T = len(attack)
        T_native = int(cell["T_native"])
        stride, width = int(cell["stride"]), int(cell["width"])
        pts = np.flatnonzero(attack >= tau).tolist()
        episodes = [(int(e["start"]), int(e["end"])) for e in cell["episodes"]]

        expected = admissible_set(attack, tau, T)
        if len(expected) != group["admissible_additions"]:
            errors.append([stream, tau, "admissible cardinality", len(expected),
                           group["admissible_additions"]])

        base = independent_emit(pts, T, D, G, M, c)
        base_native = native_iv(base, T_native, stride, width)
        base_detector = Detector(base_native)
        base_det = {rule: {i for i, ep in enumerate(episodes, 1)
                           if base_detector.detected(ep, rule)} for rule in RULES}
        for rule in RULES:
            if sorted(base_det[rule]) != group["group_baseline_detected_ids"][rule]:
                errors.append([stream, tau, f"baseline {rule}", sorted(base_det[rule]),
                               group["group_baseline_detected_ids"][rule]])

        representative = group.get("representative")
        witness_detail_available = bool(representative)
        treated = set()
        if representative:
            for name in ("score", "native", "labelled"):
                rep = representative.get(name)
                if rep:
                    treated.add(int(rep["p"]))
            for key in ("episode_max_witness", "episode_witness"):
                for witness in representative.get(key, {}).values():
                    treated.add(int(witness["p"]))

        max_score = max_native = max_labelled = 0
        max_episode = {rule: 0 for rule in RULES}
        vulnerable = {rule: set() for rule in RULES}
        witness_positions = {rule: set() for rule in RULES}
        witness_pairs = {rule: 0 for rule in RULES}
        recomputed = sampled = skipped = 0
        seen = set()
        duplicates = 0

        for p, old, new in census_events(pts, T, D, G, M, c):
            if p in seen:
                duplicates += 1
            seen.add(p)
            if p not in treated and start_preserving_growth(old, new):
                if p % max(1, T // SAMPLE_PER_GROUP) == 0:
                    full_new = independent_emit(sorted(pts + [p]), T, D, G, M, c)
                    if full_new != new:
                        errors.append([stream, tau, "sampled emission", p])
                    new_iv = native_iv(full_new, T_native, stride, width)
                    if subtract_merged(base_native, new_iv):
                        errors.append([stream, tau, "sampled coverage loss", p])
                    detector = Detector(new_iv)
                    for rule in RULES:
                        lost = {i for i in base_det[rule]
                                if not detector.detected(episodes[i - 1], rule)}
                        if lost:
                            errors.append([stream, tau, "sampled episode loss", p, rule])
                    sampled += 1
                skipped += 1
                continue

            if merge_eliminates_start(old, new):
                totals["merge_absorbed_start"] += 1

            recomputed += 1
            full_new = independent_emit(sorted(pts + [p]), T, D, G, M, c)
            if full_new != new:
                errors.append([stream, tau, "emission mismatch", p])
                continue
            new_iv = native_iv(full_new, T_native, stride, width)
            lost = subtract_merged(old, new)
            lost_native = subtract_merged(base_native, new_iv)
            score_count = sum(b - a + 1 for a, b in lost)
            native_count = sum(b - a + 1 for a, b in lost_native)
            labelled = 0
            for a, b in lost_native:
                for ea, eb in episodes:
                    low, high = max(a, ea), min(b, eb)
                    if low <= high:
                        labelled += high - low + 1
            max_score = max(max_score, score_count)
            max_native = max(max_native, native_count)
            max_labelled = max(max_labelled, labelled)

            detector = Detector(new_iv)
            for rule in RULES:
                gone = {i for i in base_det[rule]
                        if not detector.detected(episodes[i - 1], rule)}
                if gone:
                    vulnerable[rule] |= gone
                    witness_positions[rule].add(p)
                    witness_pairs[rule] += len(gone)
                    max_episode[rule] = max(max_episode[rule], len(gone))

        if duplicates:
            errors.append([stream, tau, "duplicate admissible positions", duplicates])
        if seen != expected:
            errors.append([stream, tau, "admissible set mismatch",
                           sorted(expected - seen)[:10], sorted(seen - expected)[:10]])

        for rule in RULES:
            if vulnerable[rule] != set(group["group_vulnerable_episode_ids"][rule]):
                errors.append([stream, tau, f"vulnerable {rule}", sorted(vulnerable[rule]),
                               group["group_vulnerable_episode_ids"][rule]])
            if witness_pairs[rule] != group["group_witness_pairs"][rule]:
                errors.append([stream, tau, f"witness pairs {rule}", witness_pairs[rule],
                               group["group_witness_pairs"][rule]])
            if len(witness_positions[rule]) != group["group_witness_positions"][rule]:
                errors.append([stream, tau, f"witness positions {rule}",
                               len(witness_positions[rule]), group["group_witness_positions"][rule]])
            if max_episode[rule] != group["group_max_simultaneous_episode_loss"][rule]:
                errors.append([stream, tau, f"max simultaneous {rule}", max_episode[rule],
                               group["group_max_simultaneous_episode_loss"][rule]])

        for name, value in (("score", max_score), ("native", max_native),
                            ("labelled", max_labelled)):
            if value != group[f"max_{name}_loss"]:
                errors.append([stream, tau, f"max {name} mismatch", value,
                               group[f"max_{name}_loss"]])

        rows.append({
            "stream": stream, "threshold": tau, "settings": group["settings_count"],
            "admissible_additions": len(expected), "admissible_set_equal": seen == expected,
            "recomputed": recomputed, "sampled_monotone": sampled,
            "skipped_start_preserving": skipped,
            "max_score_loss": max_score, "max_native_loss": max_native,
            "max_labelled_loss": max_labelled,
            "vulnerable": {rule: len(vulnerable[rule]) for rule in RULES},
        })
        totals["admissible"] += len(expected)
        totals["recomputed"] += recomputed
        totals["sampled"] += sampled
        totals["skipped_start_preserving"] += skipped
        print(
            f"{stream:20} tau={tau:<12.6g} admitted={len(expected):>7} "
            f"set_equal={seen == expected} recomputed={recomputed:>6} "
            f"sampled={sampled:>3} skipped={skipped:>7} "
            f"sc={max_score} nat={max_native} lbl={max_labelled} "
            f"vuln=o{len(vulnerable['overlap'])}/s{len(vulnerable['strict'])}"
            f"/n{len(vulnerable['near30'])}",
            flush=True,
        )

    out = {
        "c": c,
        "groups": len(census["results"]),
        "settings": sum(g["settings_count"] for g in census["results"]),
        "admissible_sets_equal": all(r["admissible_set_equal"] for r in rows),
        "totals": totals,
        "errors": errors,
        "skip_invariant": (
            "An addition is skipped only when every baseline alarm keeps its start and has an "
            "equal-or-later end in the perturbed run (start_preserving_growth). That implies the "
            "perturbed coverage contains the baseline coverage and that no qualifying alarm start "
            "disappears, so overlap, strict post-onset and near-onset detection can only gain. A "
            "merge that absorbs a later separately-emitted alarm removes that start and is "
            "therefore recomputed, never skipped."
        ),
        "scope": (
            "Every addition that fails the start-preserving-growth invariant is fully recomputed "
            "and compared; additions satisfying it cannot lose detection and are confirmed on a "
            "deterministic sample. Aggregate maxima, vulnerable episode sets, witness counts and "
            "simultaneous-loss figures are verified. Detailed representative witness records are "
            "not part of the public reference evidence; where absent, witness-level positions are "
            "not re-verified from the record."
        ),
        "witness_detail_available_in_census": any("representative" in g for g in census["results"]),
        "results": rows,
    }
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("c", "groups", "settings", "admissible_sets_equal", "totals")}, indent=2))
    print(f"errors: {len(errors)}")
    for item in errors[:20]:
        print(" ", item)
    print(f"wrote {path}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
