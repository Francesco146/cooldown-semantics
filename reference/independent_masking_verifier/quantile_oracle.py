#!/usr/bin/env python3
"""Independent oracle for the candidate domains.

The synthetic fixture must not be built by the same function it is meant to test,
otherwise a defect shared by the fixture and the runner cancels out.  The previous
round showed exactly that: the fixture and the runner both used 97 quantiles, and the
fixture even DESCRIBED the domain as 5,000 while computing 97.

This oracle is written from the protocol's text, in pure Python, without np.quantile,
np.linspace or np.unique.  It reproduces numpy's arithmetic for `linspace` and for
`quantile(method="linear")` operation by operation, because the panel stores thresholds
as `float.hex()` and the check is bitwise: a one-ulp difference would be a failure.

  linspace(a, b, n):   step = (b - a) / (n - 1);  q_i = i*step + a;  q_{n-1} = b
  linear quantile:     h = (n - 1) * q;  lo = floor(h);  t = h - lo
                       t <  0.5 :  x_lo + (x_hi - x_lo) * t
                       t >= 0.5 :  x_hi - (x_hi - x_lo) * (1 - t)
  exhaustive:          sorted distinct values, then nextafter(max, +inf)

`selfcheck()` compares the oracle bitwise with numpy on the arrays it is given and
raises on any disagreement, so the oracle cannot silently diverge either.
"""
import math


def linspace(a, b, n):
    if n == 1:
        return [float(a)]
    step = (b - a) / (n - 1)
    out = [i * step + a for i in range(n)]
    out[-1] = float(b)
    return out


def _quantile_sorted(xs, q):
    n = len(xs)
    h = (n - 1) * q
    lo = math.floor(h)
    if lo >= n - 1:
        return xs[-1]
    t = h - lo
    a, b = xs[lo], xs[lo + 1]
    d = b - a
    return (b - d * (1.0 - t)) if t >= 0.5 else (a + d * t)


def _unique_sorted(vals):
    out = []
    for v in sorted(vals):
        if not out or v != out[-1]:
            out.append(v)
    return out


def published_grid(values, size=5000):
    xs = sorted(float(v) for v in values)
    return _unique_sorted(_quantile_sorted(xs, q) for q in linspace(0.05, 0.9999, size))


def exhaustive(values):
    u = _unique_sorted(float(v) for v in values)
    return u + [math.nextafter(u[-1], math.inf)]


def selfcheck(values):
    """Bitwise agreement with numpy, for the arrays the fixture actually uses."""
    import numpy as np
    a = np.asarray(values, dtype=float)
    pg_np = np.unique(np.quantile(a, np.linspace(0.05, 0.9999, 5000), method="linear"))
    ex_np = np.append(np.unique(a), np.nextafter(np.unique(a)[-1], np.inf))
    pg_or, ex_or = published_grid(values), exhaustive(values)
    if [float(x).hex() for x in pg_np] != [x.hex() for x in pg_or]:
        raise SystemExit("oracle disagrees with numpy on the published grid "
                         "(%d vs %d candidates)" % (len(pg_np), len(pg_or)))
    if [float(x).hex() for x in ex_np] != [x.hex() for x in ex_or]:
        raise SystemExit("oracle disagrees with numpy on the exhaustive domain")
    return len(pg_or), len(ex_or)
