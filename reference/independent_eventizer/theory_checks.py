#!/usr/bin/env python3
"""Finite regression checks for the cooldown-semantics results.

An independent reference implementation of the eventizer (dilation d, gap merge g,
minimum length m, cooldown c) and of three cooldown dispositions: coalescing,
truncate-and-resume (with or without post-clipping revalidation) and whole-event
suppression. The script checks (i) the stated bounds exhaustively on all supports of
small horizons and (ii) the attaining witnesses and constructions explicitly.
Finite checks are regression evidence, not proofs of the all-horizon statements.
Usage: python3 theory_checks.py            (about one to two minutes)
"""
import itertools, sys

def stage(X, T, d, g, m):
    iv = []
    for p in sorted(X):
        a, b = max(0, p - d), min(T - 1, p + d)
        if iv and a - iv[-1][1] - 1 <= g:
            iv[-1][1] = max(iv[-1][1], b)
        else:
            iv.append([a, b])
    return [tuple(i) for i in iv if i[1] - i[0] + 1 >= m]

def tr(S, c, m=1, reval=False):
    out, rho = [], None
    for a, b in S:
        if rho is None:
            out.append((a, b)); rho = b; continue
        q = max(a, rho + c + 1)
        if q <= b and (not reval or b - q + 1 >= m):
            out.append((q, b)); rho = b
    return out

def coal(S, c):
    out = []
    for a, b in S:
        if out and a - out[-1][1] - 1 <= c:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out

def supp(S, c):
    out = []
    for a, b in S:
        if out and a - out[-1][1] - 1 <= c:
            continue
        out.append((a, b))
    return out

def cov(o):
    return {t for a, b in o for t in range(a, b + 1)}

FAIL = []
def check(cond, msg):
    if not cond:
        FAIL.append(msg)

def run(X, T, d, g, m, c):
    S = stage(X, T, d, g, m)
    return {"tr": tr(S, c), "coal": coal(S, c), "supp": supp(S, c)}

# ---- Theorem 1: agreement for c <= g -------------------------------------------
for d, g, m in itertools.product(range(3), range(3), range(1, 4)):
    for c in range(g + 1):
        for T in range(1, 10):
            for bits in range(1 << T):
                X = [i for i in range(T) if bits >> i & 1]
                S = stage(X, T, d, g, m); o = run(X, T, d, g, m, c)
                check(o["tr"] == o["coal"] == o["supp"] == S, f"Thm1 {d,g,m,c,T,X}")
print("Theorem 1 (agreement for c<=g): exhaustive T<=9 checked")

# ---- Corollary 2 and Remark 1 at (2,5,2,10) ---------------------------------------
d, g, m, c = 2, 5, 2, 10
S = stage([0, 12, 23], 26, d, g, m)
sig = lambda o: (len(cov(o)), len(o))
sigs = (sig(coal(S, c)), sig(tr(S, c)), sig(supp(S, c)), sig(tr(S, c, m, reval=True)))
check(S == [(0, 2), (10, 14), (21, 25)], "Cor2 stage")
check(sigs == ((26, 1), (6, 3), (8, 2), (5, 2)), f"Cor2 signatures {sigs}")
S = stage([2, 13, 24, 35], 38, d, g, m)
check(len(cov(coal(S, c))) == 38 and len(cov(tr(S, c))) == 8, "Remark 1")
print("Corollary 2 signatures:", sigs, "| Remark 1 checked")

# ---- Theorem 3 witness family at the published parameters --------------------------
for n in range(2, 8):
    r = max(1, m - 2 * d); h = r + 2 * d; P = h + g + 1; T = (n - 1) * P + h
    X = [d + j * P + i for j in range(n) for i in range(r)]
    o = run(X, T, d, g, m, c)
    check(cov(o["coal"]) == set(range(T)), f"Thm3 coal full n={n}")
    check(len(cov(o["coal"]) - cov(o["tr"])) == 10 * (n - 1), f"Thm3 10(n-1) n={n}")
print("Theorem 3 family: difference 10(n-1) checked for n=2..7")

# ---- Stable-regime bounds: Thm 5, Prop 1, Prop 2, Cor 4 (exhaustive, one addition) ---
cases = 0
for d in range(2):
    for g in range(3):
        for m in range(1, d + 2):
            for c in range(0, 2 * d + g + 2):          # stable regime c < 2d+g+2
                K = max(2 * (d + g) + 1, c + 2 * d)
                kap = 2 * max(g, c) + 2 * d + 1
                lam = max(0, c - g - 1)
                for T in range(d + 1, 11):
                    for bits in range(1 << T):
                        X = [i for i in range(T) if bits >> i & 1]
                        o = run(X, T, d, g, m, c)
                        ct, cc = cov(o["tr"]), cov(o["coal"])
                        for p in range(T):
                            if bits >> p & 1:
                                continue
                            o2 = run(sorted(X + [p]), T, d, g, m, c)
                            ct2, cc2 = cov(o2["tr"]), cov(o2["coal"])
                            cases += 1
                            check(len(ct ^ ct2) <= K, f"Thm5 {d,g,m,c,T,X,p}")
                            check(len(cc ^ cc2) <= kap, f"Prop1 {d,g,m,c,T,X,p}")
                            check(len(ct - ct2) <= lam, f"Prop2 TR {d,g,m,c,T,X,p}")
                            check(not (cc - cc2), f"Prop2 coal {d,g,m,c,T,X,p}")
                            check(abs(len(o["tr"]) - len(o2["tr"])) <= 1, f"Cor4 {d,g,m,c,T,X,p}")
print(f"Stable-regime bounds (Thm5, Prop1, Prop2, Cor4): {cases} one-addition cases checked")

# ---- Attainment witnesses ------------------------------------------------------------
for d, g, c in [(1, 1, 3), (2, 5, 10), (1, 0, 2), (2, 2, 6)]:
    m = 1
    if not c < 2 * d + g + 2:
        continue
    P = 2 * d + g + 1; A = 2 * (d + g) + 1; lam = max(0, c - g - 1)
    X = [d, d + 2 * P]; T = 2 * P + 2 * d + 1
    o1, o2 = run(X, T, d, g, m, c), run(X + [d + P], T, d, g, m, c)
    check(len(cov(o1["tr"]) ^ cov(o2["tr"])) == A, f"K* merge witness {d,g,c}")
    X = [d, d + 2 * P + 1]; T = 2 * P + 2 * d + 2
    o1, o2 = run(X, T, d, g, m, c), run(X + [d + P], T, d, g, m, c)
    gain = len(cov(o2["tr"]) - cov(o1["tr"])); loss = len(cov(o1["tr"]) - cov(o2["tr"]))
    check(gain == P and loss == lam, f"K* extension witness {d,g,c}: gain={gain} loss={loss}")
    Lam = 2 * d + max(g, c) + 1; X = [d, d + 2 * Lam]; T = 2 * Lam + 2 * d + 1
    o1, o2 = run(X, T, d, g, m, c), run(X + [d + Lam], T, d, g, m, c)
    check(len(cov(o1["coal"]) ^ cov(o2["coal"])) == 2 * max(g, c) + 2 * d + 1, f"kappa witness {d,g,c}")
print("Attainment witnesses for K*, kappa_coal and the masking loss checked")

# ---- Corollary 5: k additions lose exactly 4k at the published parameters -------------
d, g, m, c = 2, 5, 2, 10
P = 2 * d + g + 1; base = [d, d + 2 * P + 1]; add = d + P; span = 2 * P + 2 * d + 2 + c + g + 2
for k in range(1, 5):
    X = [x + j * span for j in range(k) for x in base]; Y = sorted(X + [add + j * span for j in range(k)])
    T = k * span
    check(len(cov(run(X, T, d, g, m, c)["tr"]) - cov(run(Y, T, d, g, m, c)["tr"])) == 4 * k, f"Cor5 k={k}")
print("Corollary 5: loss 4k attained for k=1..4")

# ---- Unstable branch (Theorem 4, Proposition 2): loss grows with the horizon ----------
d, g, m = 2, 5, 2
for c in (11, 13):
    L = 2 * d + g + 2; H = 2 * d + 1; J = c // L + 1; h = min(H, J * L - c)
    for n in (10, 20, 40):
        X = [d + k * L for k in range(n)]; Y = sorted(X + [d + L - 1]); T = (n - 1) * L + H
        loss = len(cov(run(X, T, d, g, m, c)["tr"]) - cov(run(Y, T, d, g, m, c)["tr"]))
        check(loss == h * ((n - 1) // J), f"unstable c={c} n={n}: {loss}")
print("Unstable family: one-addition loss h*floor((n-1)/J) checked for c=11,13")

# ---- Theorem 6: suppression substitution -----------------------------------------------
for d, g, m, c in [(2, 5, 2, 10), (1, 1, 1, 2), (0, 0, 1, 1)]:
    e1 = max(2 * d, m - 1); ell = max(0, m - 2 * d - 1); q = e1 + g + 2 + d
    for Lr in (max(1, m - 2 * d), 7, 20):
        T = e1 + g + 2 + Lr + 2 * d
        X = list(range(d, d + ell)) + list(range(q, q + Lr)); Y = sorted(X + [d + ell])
        sX, sY = run(X, T, d, g, m, c)["supp"], run(Y, T, d, g, m, c)["supp"]
        check(len(sX) == len(sY) == 1 and len(cov(sX) ^ cov(sY)) == T - g - 1, f"Thm6 {d,g,m,c,Lr}")
print("Theorem 6 construction checked")

# ---- Theorem 7: selection fragility under TR, invariance under coalescing --------------
d, g, m, c = 2, 5, 2, 10
for N in (3, 5, 8):
    T = 10 * N + 1000
    s = [0] * T; s[100] = s[112] = N - 2
    for i in range(N - 2):
        s[300 + i] = i + 1
    s2 = list(s); s2[106] = N - 2
    def select(scores, pol):
        res = []
        for tau in range(N):
            X = [t for t in range(T) if scores[t] >= tau]
            o = run(X, T, d, g, m, c)[pol]
            res.append((len(o), len(cov(o))))
        sel = next(i for i, (E, C) in enumerate(res) if E <= 2 and C / T <= 0.25)
        return sel, res
    t1, r1 = select(s, "tr"); t2, r2 = select(s2, "tr")
    c1, rc1 = select(s, "coal"); c2, rc2 = select(s2, "coal")
    check((t1, t2) == (N - 1, 1) and c1 == c2 == 1, f"Thm7 N={N}: {t1,t2,c1,c2}")
    check(all(abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 15 for a, b in zip(r1, r2)), f"Thm7 bounds N={N}")
    check(rc1 == rc2, f"Thm7 coal identical N={N}")
print("Theorem 7 construction checked for N=3,5,8")

print("\nRESULT:", "PASS" if not FAIL else f"FAIL ({len(FAIL)})")
for f in FAIL[:20]:
    print("  ", f)
sys.exit(1 if FAIL else 0)
