"""Single-addition census for coalescing, via the effective merge-gap identity.

**Equivalence.** For a regular eventizer (``m <= d+1``) and a horizon long enough
that the minimum-length filter is inert (``m <= 2d+1`` always holds here), the
coalesced alarm list equals the stage construction with merge gap
``g_eff = max(g, c)``:

* stage construction merges adjacent dilated runs whose gap is at most the merge
  parameter, and the result is the maximal chain of runs with consecutive gaps
  under that parameter;
* coalescing emits a new alarm only when the gap to the last emitted end exceeds
  ``c``, otherwise extending it - the same maximal-chain operation with parameter
  ``c``;
* applying merge parameter ``g`` and then ``c`` yields the maximal chains with
  parameter ``max(g, c)``, because merging never changes the gaps between the
  surviving intervals;
* the minimum-length filter removes intervals shorter than ``m``, and every
  dilated interval has length at least ``min(m, 2d+1)``, so for ``m <= d+1`` the
  filter is inert (also at the horizon, where clipping still leaves ``d+1``
  positions on each side unless the whole stream is shorter).

So the perturbed alarm list is the *stage* list with the affected block replaced,
which is exactly what the validated stage-locality routine ``affected`` computes.
This is verified against an independent brute-force eventization in
the coalescing census regression tests (exact emitted intervals, 5,301 additions, exhaustive
small horizons and targeted cases). Outside ``m <= d+1`` the identity is not
claimed and the caller falls back to full recomputation.

**Loss structure.** Coverage under coalescing is monotone under additions, so
overlap and near-onset detection cannot be lost. Strict post-onset credit can be
lost only when a baseline alarm *start* disappears - a merge, or a block starting
left of its own interval. Those additions are materialised; pure right-extensions
return the baseline list, which is exact for every loss metric.
"""
from __future__ import annotations

from .census_kernel import affected
from .suppression_reference import stage_from_points


def coal_emit(stage, c):
    """Coalesced alarms by direct emission (reference path, used by the tests)."""
    out = []
    for a, b in stage:
        if not out or a - out[-1][1] - 1 > c:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return [(a, b) for a, b in out]


def census_events(pts, T, d, g, m, c):
    """Yield (p, baseline_events, perturbed_events) for every p not in the support.

    Every perturbed list is materialised by replacing the affected stage block;
    there is no shortcut and no propagation argument. Outer loss checks rely only
    on the emitted lists.
    """
    pts = sorted(pts)
    points = set(pts)
    if m > d + 1:
        # Identity not claimed outside the regular eventizer: recompute exactly.
        base = coal_emit(stage_from_points(pts, T, d, g, m), c)
        for p in range(T):
            if p in points:
                continue
            new_stage = stage_from_points(sorted(pts + [p]), T, d, g, m)
            yield p, base, coal_emit(new_stage, c)
        return

    geff = max(g, c)
    stage = stage_from_points(pts, T, d, geff, m)
    starts = [a for a, _b in stage]
    base = list(stage)
    for p in range(T):
        if p in points:
            continue
        aff = affected(stage, starts, T, d, geff, m, p)
        if aff is None:
            yield p, base, base
            continue
        first, last, block = aff
        # `affected` returns stage[first:last+1] replaced by `block`; an insertion
        # has last == first - 1, which the same splice expresses.
        yield p, base, base[:first] + [block] + base[last + 1:]
