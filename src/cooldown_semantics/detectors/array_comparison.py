#!/usr/bin/env python3
"""Compare regenerated score arrays with a directory of reference arrays.

Usage: python3 compare_arrays.py <regenerated_dir> <reference_dir>
Prints, for each of the twelve streams, whether the arrays are bit-identical
and otherwise the maximum absolute and relative difference.
"""
import sys
from pathlib import Path
import numpy as np

out, ref = Path(sys.argv[1]), Path(sys.argv[2])
names = [f"{d}_{p}_{s}.npy" for d in ("swat", "wadi") for p in ("nominal", "attack")
         for s in ("pointwise", "windowed", "pca_spe_corr")]
for n in names:
    a, b = out / n, ref / n
    if not a.exists() or not b.exists():
        print(f"{n:34s} MISSING (regenerated={a.exists()}, reference={b.exists()})")
        continue
    x, y = np.load(a), np.load(b)
    if x.shape != y.shape:
        print(f"{n:34s} SHAPE {x.shape} vs {y.shape}")
        continue
    if np.array_equal(x, y):
        print(f"{n:34s} IDENTICAL")
        continue
    d = float(np.max(np.abs(x.astype(float) - y.astype(float))))
    rel = d / max(float(np.max(np.abs(y))), 1e-300)
    print(f"{n:34s} differs  max|diff|={d:.3e}  rel={rel:.3e}")
