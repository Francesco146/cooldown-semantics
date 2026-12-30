#!/usr/bin/env python3
"""The pre-registered scientific contract, applied to every census cell.

Two separate functions, on purpose:

  build_report(...)     assembles the reporting schema of protocol sections 4-6 from the
                        kernel's outcomes, and RECONSTRUCTS every witness from the
                        objects at its position (stage intervals involved, emitted
                        segment before and after, lost score set, lost native set,
                        gained native set, mechanism).  No placeholder survives.
  validate_report(...)  checks a report against an INDEPENDENT per-position pass that
                        recomputes all four objectives at every admissible p.  It never
                        trusts a reported maximum, argmax, histogram, descriptor or
                        witness: each is recomputed and compared.

The previous version declared fifteen invariants and enforced few of them: argmaxes
set to 1,000,000 on a T = 40 cell produced zero violations.  That class of failure is
the reason validation recomputes rather than inspects.

Independent pass, and the one structural fact it relies on.  For each admissible p the
pass takes the affected emitted segment before and after the addition (kernel
primitives `affected`, `segments`, `emit`, `expand`, `cover`, all exact-object
validated by B0) and derives:
    score loss   |cover(seg_old) - cover(seg_new)|
    native loss  |N_old - N_new|, attack loss |(N_old - N_new) ∩ A|
    D            episodes detected before and not after, from the POST-ADDITION
                 coverage (C_old - lost) ∪ gained -- never from the lost set alone
where N = native expansion of the segment.  Restricting to the segment is valid only if
distinct emitted events have DISJOINT native expansions, which holds when
stride*c > width - 1.  That precondition is CHECKED on every cell, not assumed.

Kernel unchanged.  Nothing here modifies `census_kernel.py`.
"""
import bisect

LAMBDA = lambda c, g: max(0, c - g - 1)
NATIVE_BUCKETS = ["0", "1-4", "5-32", "33-88"]
MECHANISMS = ("predecessor extension", "inserted interval", "inserted prefix", "none")
OBJECTIVES = {"score": ("L_total_score", "argmax_score"),
              "native": ("L_total_native", "argmax_native"),
              "attack": ("L_attack", "argmax_attack"),
              "D": ("D", "argmax_D")}
WITNESS_FIELDS = ["p", "value", "stage_intervals_old", "new_block", "successor",
                  "emitted_segment_before", "emitted_segment_after",
                  "lost_score", "lost_native", "gained_native", "mechanism"]
SWAT_PCA_CAVEAT = ("SWaT PCA-SPE provenance caveat: the correlation-corrected SPE stream is "
                   "a derived detector output, not a published baseline; outcomes on it are "
                   "reported as such and are not compared with published SWaT numbers.")
REQUIRED_META = ["cell_key", "stream", "candidate_domain", "budget_per_hour",
                 "threshold_source", "selection_policy", "policy_evaluated",
                 "threshold_hex", "candidate_index", "role", "stride", "width", "T",
                 "episode_source", "tr_feasibility"]
FEAS_OK = {"FEASIBLE", "INFEASIBLE"}
# A crossed cell may carry NOT_RECONSTRUCTIBLE, and only with
# this reason -- its pinned source holds no recorded TR measurement at its index.  Never a
# self cell, never without the reason, never defaulted.
NR_STATUS, NR_REASON = "NOT_RECONSTRUCTIBLE", "no_recorded_tr_measurement"


# ------------------------------------------------------------------ helpers
def merge(ivs):
    out = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlap_count(ivs, starts, a, b):
    """|union(ivs) ∩ [a,b]| for sorted disjoint ivs."""
    i = max(0, bisect.bisect_right(starts, b) - 1)
    tot = 0
    while i >= 0 and ivs and ivs[i][1] >= a:
        x, y = ivs[i]
        lo, hi = max(x, a), min(y, b)
        if lo <= hi:
            tot += hi - lo + 1
        i -= 1
    return tot


def in_ivs(ivs, starts, t):
    i = bisect.bisect_right(starts, t) - 1
    return i >= 0 and ivs[i][0] <= t <= ivs[i][1]


def native_bucket(x):
    return "0" if x == 0 else "1-4" if x <= 4 else "5-32" if x <= 32 else "33-88"


def structural_descriptors(stage, d, g, lam):
    gaps = [stage[j + 1][0] - stage[j][1] - 1 for j in range(len(stage) - 1)]
    ceilings = [max(0, min(G - g - 1, lam)) for G in gaps]
    n_pair = sum(1 for G in gaps if G >= g + 2)
    i_prefix = 1 if stage and stage[0][0] >= g + d + 2 else 0
    return {"N_pair": n_pair, "I_prefix": i_prefix, "pair_ceilings": ceilings,
            "max_pair_ceiling": max(ceilings) if ceilings else 0,
            "flag": bool(n_pair > 0 or i_prefix == 1)}


# ------------------------------------------------------------------ independent pass
class Cell:
    """Everything the pass and the witnesses need, computed once per support."""

    def __init__(self, K, pts, T, stride, width, attack_iv, episodes, d=2, g=5, m=2, c=10):
        self.K, self.T, self.stride, self.width = K, T, stride, width
        self.d, self.g, self.m, self.c = d, g, m, c
        self.pts = sorted(pts); self.pset = set(pts)
        self.TN = (T - 1) * stride + width
        self.stage = K.stage_from_points(self.pts, T, d, g, m)
        self.starts = [a for a, _ in self.stage]
        self.ev = [tuple(x) for x in K.emit(self.stage, c)]
        nat = [tuple(x) for x in K.expand(self.ev, self.TN, stride, width)]
        self.C = merge(nat); self.Cs = [a for a, _ in self.C]
        self.A = merge(attack_iv or []); self.As = [a for a, _ in self.A]
        self.eps = [tuple(e) for e in (episodes or [])]
        self.det0 = [e for e in self.eps if overlap_count(self.C, self.Cs, e[0], e[1]) > 0]
        # precondition for segment-local native accounting: disjoint expansions
        self.disjoint = all(nat[i][1] < nat[i + 1][0] for i in range(len(nat) - 1))

    def at(self, p):
        """(score, native, attack, D, lost_s, lost_n, gained_n, aff, seg) at position p."""
        K = self.K
        aff = K.affected(self.stage, self.starts, self.T, self.d, self.g, self.m, p)
        if aff is None:
            return 0, 0, 0, 0, set(), set(), set(), None, None
        seg = K.segments(self.stage, self.starts, self.T, self.d, self.g, self.m, self.c, p)
        e_old, e_new = seg
        lost_s = K.cover(e_old) - K.cover(e_new)
        n_old = K.cover(K.expand(e_old, self.TN, self.stride, self.width))
        n_new = K.cover(K.expand(e_new, self.TN, self.stride, self.width))
        lost_n, gained_n = n_old - n_new, n_new - n_old
        att = sum(1 for t in lost_n if self.A and in_ivs(self.A, self.As, t))
        D = 0
        for e in self.det0:
            had = overlap_count(self.C, self.Cs, e[0], e[1])
            lost_here = sum(1 for t in lost_n if e[0] <= t <= e[1])
            gained_here = any(e[0] <= t <= e[1] for t in gained_n)
            if lost_here == had and not gained_here:
                D += 1
        return len(lost_s), len(lost_n), att, D, lost_s, lost_n, gained_n, aff, seg


def per_position(cell, role):
    """Every admissible p: the four objective vectors and both histograms, exactly."""
    vals = {"score": [], "native": [], "attack": [], "D": []}
    pos = []
    for p in range(cell.T):
        if p in cell.pset:
            continue
        s, n, a, Dv, *_ = cell.at(p)
        pos.append(p)
        vals["score"].append(s); vals["native"].append(n)
        vals["attack"].append(a); vals["D"].append(Dv)
    hs = [0] * (LAMBDA(cell.c, cell.g) + 1)
    hn = {k: 0 for k in NATIVE_BUCKETS}
    overflow = []
    for s, n in zip(vals["score"], vals["native"]):
        if s < len(hs):
            hs[s] += 1
        else:
            overflow.append(("score", s))
        hn[native_bucket(n)] += 1 if n <= 88 else 0
        if n > 88:
            overflow.append(("native", n))
    best = {}
    for k, v in vals.items():
        if not v:
            best[k] = (0, None)
            continue
        mx = max(v)
        best[k] = (mx, pos[v.index(mx)])          # first occurrence = smallest p
    return {"positions": pos, "vals": vals, "hist_score": hs, "hist_native": hn,
            "best": best, "overflow": overflow}


# ------------------------------------------------------------------ witnesses
def mechanism(aff, n_stage, value):
    if aff is None or value == 0:
        return "none"
    i_lo, i_hi, _ = aff
    if i_hi == i_lo - 1:                      # pure insertion, touched no interval
        return "inserted prefix" if i_lo == 0 else "inserted interval"
    return "predecessor extension"


def witness(cell, p, objective):
    if p is None:
        return None
    s, n, a, Dv, lost_s, lost_n, gained_n, aff, seg = cell.at(p)
    value = {"score": s, "native": n, "attack": a, "D": Dv}[objective]
    if aff is None:
        old, blk, succ = [], None, None
    else:
        i_lo, i_hi, blk = aff
        old = cell.stage[i_lo:i_hi + 1]
        succ = cell.stage[i_hi + 1] if i_hi + 1 < len(cell.stage) else None
    return {"p": p, "value": value,
            "stage_intervals_old": [list(x) for x in old],
            "new_block": list(blk) if blk else None,
            "successor": list(succ) if succ else None,
            "emitted_segment_before": [list(x) for x in (seg[0] if seg else [])],
            "emitted_segment_after": [list(x) for x in (seg[1] if seg else [])],
            "lost_score": sorted(lost_s), "lost_native": sorted(lost_n),
            "gained_native": sorted(gained_n),
            "mechanism": mechanism(aff, len(cell.stage), value)}


# ------------------------------------------------------------------ report
def build_report(res, meta, cell, mono=None):
    lam = LAMBDA(cell.c, cell.g)
    nb = lam if (cell.stride, cell.width) == (1, 1) else cell.stride * (lam - 1) + cell.width
    nominal = meta["role"] == "nominal"
    n_adm = res["n_admissible"]
    out = {k: meta.get(k) for k in REQUIRED_META}
    out.update({"lambda": lam, "native_bound": nb, "n_admissible": n_adm,
                "no_admissible_addition": bool(res.get("no_admissible_addition")),
                "hist_score": list(res["hist_score"]), "hist_native": dict(res["hist_native"]),
                "structural": structural_descriptors(cell.stage, cell.d, cell.g, lam),
                "coalescing_monotonicity": mono,
                "provenance_caveat": SWAT_PCA_CAVEAT if meta["stream"] == "swat_pca_spe_corr" else None,
                "native_disjointness_precondition": cell.disjoint})
    witnesses = {}
    for obj, (vkey, akey) in OBJECTIVES.items():
        applicable = not (nominal and obj in ("attack", "D"))
        if not applicable:
            out[vkey] = None; out[akey] = None; witnesses[obj] = None
            continue
        if n_adm == 0:
            out[vkey] = 0; out[akey] = None; witnesses[obj] = None
            continue
        out[vkey] = res[vkey]; out[akey] = res[akey]
        witnesses[obj] = witness(cell, res[akey], obj)
    out["witnesses"] = witnesses
    return out


# ------------------------------------------------------------------ validation
def validate_report(rep, cell, pp, meta):
    v = []
    nominal = rep.get("role") == "nominal"
    T, pset = cell.T, cell.pset
    lam, nb = rep.get("lambda"), rep.get("native_bound")

    # metadata (I10), episode source (I15), caveat (I12), crossed feasibility (I11)
    for k in REQUIRED_META:
        if rep.get(k) is None:
            v.append("I10 metadata field %r missing" % k)
    allowed = {"attack": {"authoritative_labels"}, "nominal": {"none_nominal_stream"}}
    if rep.get("episode_source") not in allowed.get(rep.get("role"), set()):
        v.append("I15 episode_source %r is not allowed for role %r"
                 % (rep.get("episode_source"), rep.get("role")))
    if rep.get("stream") == "swat_pca_spe_corr" and not rep.get("provenance_caveat"):
        v.append("I12 SWaT PCA-SPE provenance caveat missing")
    tf = rep.get("tr_feasibility") or {}
    fs = tf.get("status")
    nr_ok = (fs == NR_STATUS and rep.get("threshold_source") == "crossed"
             and tf.get("reason") == NR_REASON)
    if fs not in FEAS_OK and not nr_ok:
        v.append("I11 TR feasibility status %r (source %r, reason %r) is not admissible: "
                 "FEASIBLE or INFEASIBLE, or -- crossed cells only -- NOT_RECONSTRUCTIBLE "
                 "with reason %r; never defaulted"
                 % (fs, rep.get("threshold_source"), tf.get("reason"), NR_REASON))

    # precondition of the independent pass
    if not rep.get("native_disjointness_precondition"):
        v.append("P0 native expansions of distinct emitted events overlap; the "
                 "segment-local accounting is not valid for this cell")

    # empty admissible set vs zero maximum (I14)
    n_adm = rep.get("n_admissible")
    if n_adm != len(pp["positions"]):
        v.append("I14 n_admissible %r != recomputed %d" % (n_adm, len(pp["positions"])))
    if n_adm == 0:
        if not rep.get("no_admissible_addition"):
            v.append("I14 empty admissible set without the no_admissible_addition flag")
        for obj, (vk, ak) in OBJECTIVES.items():
            if nominal and obj in ("attack", "D"):
                continue
            if rep.get(vk) != 0:
                v.append("I14 %s must be recorded as 0 on an empty admissible set" % vk)
            if rep.get(ak) is not None or rep["witnesses"].get(obj) is not None:
                v.append("I14 %s and its witness must be null on an empty admissible set" % ak)
    elif rep.get("no_admissible_addition"):
        v.append("I14 no_admissible_addition set while %d positions are admissible" % n_adm)

    # the four maximisations (I07): value, argmax range, support, tie-break, witness
    for obj, (vk, ak) in OBJECTIVES.items():
        if nominal and obj in ("attack", "D"):
            if rep.get(vk) is not None or rep.get(ak) is not None or rep["witnesses"].get(obj) is not None:
                v.append("I13 %s / %s / witness must be null on a nominal stream" % (vk, ak))
            continue
        if n_adm == 0:
            continue
        mx, first = pp["best"][obj]
        got, arg = rep.get(vk), rep.get(ak)
        if got != mx:
            v.append("I07 %s reported %r, recomputed maximum %r" % (vk, got, mx))
        if arg is None:
            v.append("I07 %s is null with %d admissible positions; null is reserved for the "
                     "empty set, never for an all-zero objective" % (ak, n_adm))
            continue
        if not isinstance(arg, int) or not (0 <= arg < T):
            v.append("I07 %s = %r lies outside [0, %d)" % (ak, arg, T)); continue
        if arg in pset:
            v.append("I07 %s = %d lies inside the support X" % (ak, arg)); continue
        if arg != first:
            v.append("I07 %s = %d but the smallest admissible p attaining the maximum is %r"
                     % (ak, arg, first))
        w = rep["witnesses"].get(obj)
        if w is None:
            v.append("I09 witness for %s missing" % obj); continue
        miss = [f for f in WITNESS_FIELDS if f not in w]
        if miss:
            v.append("I09 witness for %s incomplete, missing %s" % (obj, miss)); continue
        if w["p"] != arg:
            v.append("I09 witness for %s is at p=%r, argmax is %r" % (obj, w["p"], arg))
        re = witness(cell, arg, obj)
        if w["value"] != got or re["value"] != w["value"]:
            v.append("I09 witness for %s has value %r; maximum %r; recomputed at p %r"
                     % (obj, w["value"], got, re["value"]))
        for f in ("lost_score", "lost_native", "gained_native", "stage_intervals_old",
                  "new_block", "mechanism"):
            if w[f] != re[f]:
                v.append("I09 witness for %s: %s does not match the objects at p=%d"
                         % (obj, f, arg))
        if w["mechanism"] not in MECHANISMS:
            v.append("I09 witness for %s: unknown mechanism %r" % (obj, w["mechanism"]))

    # histograms (I03) and bounds (I01, I02)
    if rep.get("hist_score") != pp["hist_score"]:
        v.append("I03 hist_score %r != recomputed %r" % (rep.get("hist_score"), pp["hist_score"]))
    if rep.get("hist_native") != pp["hist_native"]:
        v.append("I03 hist_native %r != recomputed %r" % (rep.get("hist_native"), pp["hist_native"]))
    if sum(rep.get("hist_score") or []) != n_adm:
        v.append("I03 hist_score does not sum to n_admissible")
    if pp["overflow"]:
        v.append("I01/I02 values outside the closed histogram supports: %r" % pp["overflow"][:3])
    if rep.get("L_total_score") is not None and rep["L_total_score"] > lam:
        v.append("I01 L_total_score %r > lambda %r" % (rep["L_total_score"], lam))
    if rep.get("L_total_native") is not None and rep["L_total_native"] > nb:
        v.append("I02 L_total_native %r > native bound %r" % (rep["L_total_native"], nb))

    # structural descriptors (I08) and necessity (I05), recomputed
    sd = structural_descriptors(cell.stage, cell.d, cell.g, lam)
    if rep.get("structural") != sd:
        v.append("I08 structural descriptors %r != recomputed %r" % (rep.get("structural"), sd))
    if rep.get("L_total_score", 0) and not sd["flag"]:
        v.append("I05 L_total_score > 0 while no structural flag fires")
    for obj, w in (rep.get("witnesses") or {}).items():
        if w and w.get("mechanism") == "inserted prefix" and sd["I_prefix"] != 1:
            v.append("I08 witness %s claims an inserted prefix but I_prefix = 0" % obj)

    # I04
    if not nominal and rep.get("D") and rep.get("L_attack") == 0:
        v.append("I04 D = %r with L_attack = 0" % rep["D"])

    # I06 coalescing monotonicity, exact inclusion at every admissible p
    mono = rep.get("coalescing_monotonicity")
    if not mono or mono.get("checked") != n_adm or mono.get("violations"):
        v.append("I06 coalescing monotonicity not established at every admissible p: %r" % mono)
    return v


def check_perimeter(reports):
    v = []
    seen = [(r["cell_key"], r["role"]) for r in reports]
    if len(seen) != len(set(seen)):
        v.append("P1 duplicate (cell, role) pairs")
    if {r["threshold_source"] for r in reports} != {"self", "crossed"}:
        v.append("P2 threshold sources are not exactly {self, crossed}")
    if {r["role"] for r in reports} != {"attack", "nominal"}:
        v.append("P3 roles are not exactly {attack, nominal}")
    for src in ("self", "crossed"):
        n = len({(r["cell_key"], r["role"]) for r in reports if r["threshold_source"] == src})
        if n != 96:
            v.append("P4 %d %s (cell, role) pairs; the pre-registered perimeter is 48 x 2" % (n, src))
    prim = [r for r in reports if r["threshold_source"] == "self" and r["role"] == "attack"]
    if len(prim) != 48:
        v.append("P5 %d attack self cells; the primary scientific perimeter is 48" % len(prim))
    return v


def check_feasibility_ledger(reports, ledger):
    """Completeness and non-relabelling of the feasibility classification.  `ledger` maps every
    cell key classified to the status assigned.  Every such cell must be reported on BOTH
    supports, with that status and no other; no report may name a cell that was not classified.
    This is what
    keeps a crossed cell whose feasibility is not recorded from being dropped, or folded
    silently into FEASIBLE or INFEASIBLE."""
    v = []
    got = {}
    for r in reports:
        got.setdefault(r["cell_key"], {})[r["role"]] = (r.get("tr_feasibility") or {}).get("status")
    for k, st in sorted(ledger.items()):
        roles = got.get(k, {})
        for role in ("attack", "nominal"):
            if role not in roles:
                v.append("cell %s (feasibility status %s) is not reported on its %s support"
                         % (k, st, role))
            elif roles[role] != st:
                v.append("cell %s/%s reported with status %r; classification assigned %r"
                         % (k, role, roles[role], st))
    for k in sorted(set(got) - set(ledger)):
        v.append("cell %s reported but never classified" % k)
    return v
