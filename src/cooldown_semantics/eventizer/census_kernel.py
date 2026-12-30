"""Stage-locality kernel and exact finite-horizon reference routines.

``affected`` returns the local stage change caused by one added support position;
``delta_full``, ``delta_native_full``, ``enumerate_cell`` and the coverage helpers
are exact set-level references. Native quantities are always obtained by
differencing in native space, never by expanding score-index losses.
"""
from bisect import bisect_right

NEG = float("-inf")


def stage_from_points(pts, T, d, g, m):
    if not pts:
        return []
    runs, a, b = [], pts[0], pts[0]
    for p in pts[1:]:
        if p == b + 1:
            b = p
        else:
            runs.append((a, b)); a = b = p
    runs.append((a, b))
    out = []
    for a, b in runs:
        aa, bb = max(0, a - d), min(T - 1, b + d)
        if out and aa - out[-1][1] - 1 <= g:
            out[-1][1] = max(out[-1][1], bb)
        else:
            out.append([aa, bb])
    return [(a, b) for a, b in out if b - a + 1 >= m]


def emit(stage, c, incoming=NEG, mu=1):
    """TR emission; a discarded interval does not advance the anchor."""
    res, prev = [], incoming
    for a, b in stage:
        if prev is NEG:
            if b - a + 1 >= mu:
                res.append((a, b)); prev = b
            continue
        if a - prev - 1 > c:
            if b - a + 1 >= mu:
                res.append((a, b)); prev = b
            continue
        q = prev + c + 1
        if q <= b and b - q + 1 >= mu:
            res.append((q, b)); prev = b
    return res


def cover(iv):
    s = set()
    for a, b in iv:
        s.update(range(a, b + 1))
    return s


def expand(iv, T_native, stride, width):
    """Native expansion, as `expand_events` in the historical harness."""
    out = []
    for a, b in iv:
        left = stride * a
        right = stride * b + width - 1
        if left >= T_native:
            continue
        out.append((left, min(T_native - 1, right)))
    return out


# ---------------------------------------------------------------- full reference
def delta_full(pts, T, d, g, m, c, p):
    """Exact (lost, gained) score-index sets, by full recomputation."""
    old = cover(emit(stage_from_points(pts, T, d, g, m), c))
    new = cover(emit(stage_from_points(sorted(pts + [p]), T, d, g, m), c))
    return old - new, new - old


def delta_native_full(pts, T, d, g, m, c, p, T_native, stride, width):
    """Exact (lost, gained) NATIVE sets, differenced in native space."""
    e_old = emit(stage_from_points(pts, T, d, g, m), c)
    e_new = emit(stage_from_points(sorted(pts + [p]), T, d, g, m), c)
    co = cover(expand(e_old, T_native, stride, width))
    cn = cover(expand(e_new, T_native, stride, width))
    return co - cn, cn - co


def emitted_full(pts, T, d, g, m, c, p=None):
    """Emitted TR interval list, for X or for X + {p}."""
    q = sorted(pts + [p]) if p is not None else sorted(pts)
    return emit(stage_from_points(q, T, d, g, m), c)


def new_native_full(pts, T, d, g, m, c, p, T_native, stride, width):
    """Exact C_native(X + {p}), by full recomputation."""
    return cover(expand(emitted_full(pts, T, d, g, m, c, p),
                        T_native, stride, width))


# ---------------------------------------------------------------- local kernel
def affected(stage, starts, T, d, g, m, p):
    """The local change: (i_lo, i_hi, new_block) with stage[i_lo:i_hi+1] replaced
    by new_block, or None when the stage output is unchanged."""
    lo, hi = max(0, p - d), min(T - 1, p + d)
    n = len(stage)
    j = bisect_right(starts, hi) - 1
    first = last = None
    for idx in (j - 1, j, j + 1):
        if 0 <= idx < n:
            a, b = stage[idx]
            if a <= hi + g + 1 and b >= lo - g - 1:
                if first is None:
                    first = idx
                last = idx
    if first is None:
        if hi - lo + 1 < m:
            return None
        ins = bisect_right(starts, hi)
        return ins, ins - 1, (lo, hi)
    a0 = min(stage[first][0], lo)
    b0 = max(stage[last][1], hi)
    if (a0, b0) == stage[first] and first == last:
        return None
    return first, last, (a0, b0)


def segments(stage, starts, T, d, g, m, c, p):
    """The affected emitted segments, before and after adding p, with the incoming
    anchor. Returns (old_emitted, new_emitted) or None if the stage is unchanged."""
    aff = affected(stage, starts, T, d, g, m, p)
    if aff is None:
        return None
    i_lo, i_hi, block = aff
    succ = stage[i_hi + 1 : i_hi + 2]
    old_seg = list(stage[i_lo : i_hi + 1]) + list(succ)
    new_seg = [block] + list(succ)
    incoming = stage[i_lo - 1][1] if i_lo > 0 else NEG
    return emit(old_seg, c, incoming), emit(new_seg, c, incoming)


def delta_local(stage, starts, T, d, g, m, c, p):
    """Exact lost score-index set."""
    seg = segments(stage, starts, T, d, g, m, c, p)
    if seg is None:
        return set()
    return cover(seg[0]) - cover(seg[1])


def gained_local(stage, starts, T, d, g, m, c, p):
    """Exact gained score-index set."""
    seg = segments(stage, starts, T, d, g, m, c, p)
    if seg is None:
        return set()
    return cover(seg[1]) - cover(seg[0])


def native_sets_local(stage, starts, T, d, g, m, c, p,
                      base_native, T_native, stride, width):
    """(lost_native, gained_native, C_native(X + {p})) from the affected segment.

    Locally sound: consecutive EMITTED TR intervals are separated by at least c
    score indices, and stride*c > width - 1 at the published parameters, so
    distinct emitted events have disjoint native expansions.  Coverage outside the
    affected segment is therefore unchanged, and
        C_new = (C_old - expand(old_seg)) | expand(new_seg).
    """
    seg = segments(stage, starts, T, d, g, m, c, p)
    if seg is None:
        return set(), set(), base_native
    e_old, e_new = seg
    n_old = cover(expand(e_old, T_native, stride, width))
    n_new = cover(expand(e_new, T_native, stride, width))
    c_new = (base_native - n_old) | n_new
    return (base_native - c_new), (c_new - base_native), c_new


def delta_native_local(stage, starts, T, d, g, m, c, p,
                       T_native, stride, width, base_native=None):
    if base_native is None:
        base_native = cover(expand(emit(stage, c), T_native, stride, width))
    return native_sets_local(stage, starts, T, d, g, m, c, p,
                             base_native, T_native, stride, width)[0]


def new_native_local(stage, starts, T, d, g, m, c, p,
                     base_native, T_native, stride, width):
    return native_sets_local(stage, starts, T, d, g, m, c, p,
                             base_native, T_native, stride, width)[2]


# ---------------------------------------------------------------- outcomes
def episodes_from_mask(mask_set, T_native):
    """Maximal contiguous positive runs, as `runs_from_mask` in the harness."""
    eps, start = [], None
    for t in range(T_native + 1):
        on = t < T_native and t in mask_set
        if on and start is None:
            start = t
        elif not on and start is not None:
            eps.append((start, t - 1)); start = None
    return eps


def detected(native_cover, episodes):
    """Primary overlap-credited rule: detected iff some covered sample lies in it."""
    return {k for k, (a, b) in enumerate(episodes)
            if any(t in native_cover for t in range(a, b + 1))}


def enumerate_cell(pts, T, d, g, m, c, T_native, stride, width,
                   attack_set=None, episodes=None, lam=None, native_cap=None):
    """Exact census quantities for one support, enumerating every admissible p.

    FOUR separate maximisations with FOUR separate argmaxes : the
    argmax of one objective is never reused for another.  Tie-break: smallest
    admissible p; an argmax is null only when no admissible addition exists.

    D is computed from the ACTUAL post-addition cover C_new , not
    from C_old - lost, which is C_old & C_new and ignores gained coverage.

    Fail-closed on out-of-contract values : a score loss above lam or a
    native loss above native_cap raises instead of being silently re-bucketed.
    """
    stage = stage_from_points(sorted(pts), T, d, g, m)
    starts = [a for a, _ in stage]
    C_old = cover(expand(emit(stage, c), T_native, stride, width))
    det_old = detected(C_old, episodes) if episodes else set()
    pset = set(pts)
    hist_score = [0] * 5
    hist_native = {"0": 0, "1-4": 0, "5-32": 0, "33-88": 0}
    best = {"score": 0, "native": 0, "attack": 0, "D": 0}
    arg = {"score": None, "native": None, "attack": None, "D": None}
    n_adm = 0
    for p in range(T):
        if p in pset:
            continue
        n_adm += 1
        ls_set = delta_local(stage, starts, T, d, g, m, c, p)
        ln_set, gn_set, C_new = native_sets_local(
            stage, starts, T, d, g, m, c, p, C_old, T_native, stride, width)
        ls, ln = len(ls_set), len(ln_set)
        if lam is not None and ls > lam:
            raise AssertionError("score loss %d exceeds lambda %d at p=%d" % (ls, lam, p))
        if native_cap is not None and ln > native_cap:
            raise AssertionError("native loss %d exceeds cap %d at p=%d" % (ln, native_cap, p))
        hist_score[ls] += 1
        hist_native["0" if ln == 0 else "1-4" if ln <= 4 else "5-32" if ln <= 32
                    else "33-88"] += 1
        vals = {"score": ls, "native": ln,
                "attack": len(ln_set & attack_set) if attack_set is not None else 0,
                "D": len(det_old - detected(C_new, episodes)) if episodes else 0}
        for key, v in vals.items():
            if arg[key] is None or v > best[key]:        # smallest p wins ties
                best[key], arg[key] = v, p
    return dict(n_admissible=n_adm,
                L_total_score=best["score"], L_total_native=best["native"],
                L_attack=best["attack"], D=best["D"],
                argmax_score=arg["score"], argmax_native=arg["native"],
                argmax_attack=arg["attack"], argmax_D=arg["D"],
                hist_score=hist_score, hist_native=hist_native,
                no_admissible_addition=(n_adm == 0))


# =====================================================================
# Fast path.  The exact-set routines above stay as the VALIDATION
# REFERENCE; they materialise C_new per candidate, which costs
# O(T * |C_native|) over a cell and is unusable at the real horizons
# (measured: 29.7 s at T = 21,593, the smallest one).
#
# Nothing here changes a definition.  D is still
#     | det(C_native(X)) \ det(C_native(X u {p})) |
# but "is this episode still detected" is answered by interval
# intersection against the new emitted list instead of by building the
# new coverage set.  Validated against the reference in
# validate_kernel_fast.py.
# =====================================================================
def _ivlen(iv):
    return sum(b - a + 1 for a, b in iv)


def _overlap_len(xs, ys):
    """Total length of the intersection of two sorted disjoint interval lists."""
    i = j = tot = 0
    while i < len(xs) and j < len(ys):
        a, b = xs[i]; cc, dd = ys[j]
        lo, hi = max(a, cc), min(b, dd)
        if lo <= hi:
            tot += hi - lo + 1
        if b < dd: i += 1
        else: j += 1
    return tot


def _hits(iv, a, b):
    """Does any interval in the sorted disjoint list iv intersect [a,b]?"""
    lo, hi = 0, len(iv)
    while lo < hi:
        mid = (lo + hi) // 2
        if iv[mid][1] < a: lo = mid + 1
        else: hi = mid
    return lo < len(iv) and iv[lo][0] <= b


def _sub(xs, ys):
    """xs \\ ys for sorted disjoint interval lists."""
    out = []
    for a, b in xs:
        cur = [(a, b)]
        for cc, dd in ys:
            nxt = []
            for s, e in cur:
                if dd < s or cc > e: nxt.append((s, e)); continue
                if cc > s: nxt.append((s, cc - 1))
                if dd < e: nxt.append((dd + 1, e))
            cur = nxt
            if not cur: break
        out.extend(cur)
    return out


def enumerate_cell_fast(pts, T, d, g, m, c, T_native, stride, width,
                        attack_iv=None, episodes=None, lam=None, native_cap=None):
    """Same outputs and conventions as enumerate_cell, without materialising
    C_new.  `attack_iv` is the attack mask as a sorted disjoint interval list."""
    stage = stage_from_points(sorted(pts), T, d, g, m)
    starts = [a for a, _ in stage]
    ev_old = emit(stage, c)
    nat_old = expand(ev_old, T_native, stride, width)
    det_old = [k for k, (a, b) in enumerate(episodes or []) if _hits(nat_old, a, b)]
    pset = set(pts)
    hist_score = [0] * 5
    hist_native = {"0": 0, "1-4": 0, "5-32": 0, "33-88": 0}
    best = {"score": 0, "native": 0, "attack": 0, "D": 0}
    arg = {"score": None, "native": None, "attack": None, "D": None}
    # emitted-event index range covered by each stage index, for the "outside the
    # affected segment" test: TR emits at most one event per stage interval, in order.
    n_adm = 0
    for p in range(T):
        if p in pset:
            continue
        n_adm += 1
        aff = affected(stage, starts, T, d, g, m, p)
        if aff is None:
            ls = ln = la = dd_ = 0
        else:
            i_lo, i_hi, block = aff
            succ = stage[i_hi + 1:i_hi + 2]
            old_seg = list(stage[i_lo:i_hi + 1]) + list(succ)
            new_seg = [block] + list(succ)
            incoming = stage[i_lo - 1][1] if i_lo > 0 else NEG
            e_old = emit(old_seg, c, incoming)
            e_new = emit(new_seg, c, incoming)
            lost_s = _sub(e_old, e_new)
            ls = _ivlen(lost_s)
            n_o = expand(e_old, T_native, stride, width)
            n_n = expand(e_new, T_native, stride, width)
            lost_n = _sub(n_o, n_n)
            ln = _ivlen(lost_n)
            la = _overlap_len(lost_n, attack_iv) if attack_iv else 0
            dd_ = 0
            if episodes and lost_n:
                # events of the old emitted list that lie outside the affected span
                # Events OUTSIDE the affected segment, identified by membership in
                # e_old -- not by a native-span test.  With width > stride the
                # expansion of the next event overlaps the segment's native span,
                # so a span test wrongly discards it and invents an episode loss.
                seg_set = set(e_old)
                outside = expand([iv for iv in ev_old if iv not in seg_set],
                                 T_native, stride, width)
                for k in det_old:
                    a, b = episodes[k]
                    if not (_hits(outside, a, b) or _hits(n_n, a, b)):
                        dd_ += 1
        if lam is not None and ls > lam:
            raise AssertionError("score loss %d > lambda %d at p=%d" % (ls, lam, p))
        if native_cap is not None and ln > native_cap:
            raise AssertionError("native loss %d > cap %d at p=%d" % (ln, native_cap, p))
        hist_score[ls] += 1
        hist_native["0" if ln == 0 else "1-4" if ln <= 4 else "5-32" if ln <= 32
                    else "33-88"] += 1
        for key, v in (("score", ls), ("native", ln), ("attack", la), ("D", dd_)):
            if arg[key] is None or v > best[key]:
                best[key], arg[key] = v, p
    return dict(n_admissible=n_adm,
                L_total_score=best["score"], L_total_native=best["native"],
                L_attack=best["attack"], D=best["D"],
                argmax_score=arg["score"], argmax_native=arg["native"],
                argmax_attack=arg["attack"], argmax_D=arg["D"],
                hist_score=hist_score, hist_native=hist_native,
                no_admissible_addition=(n_adm == 0))
