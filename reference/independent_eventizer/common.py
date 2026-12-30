"""Independent alarm-layer implementation used as a reference oracle.

Implements the support, stage, cooldown-policy, interval, native-expansion and
episode-matching definitions from scratch with the Python standard library only.
It does not import the production package.
"""
from __future__ import annotations

import ast
import struct
from bisect import bisect_left

def load_npy_1d(path):
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"not a npy file: {path}")
        version = f.read(2)
        if version == b"\x01\x00":
            hlen = struct.unpack("<H", f.read(2))[0]
        elif version == b"\x02\x00":
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"unsupported npy version: {version!r}")
        header = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        if header.get("fortran_order") or header["descr"] != "<f8" or len(header["shape"]) != 1:
            raise ValueError(f"unsupported header: {header}")
        n = int(header["shape"][0])
        data = f.read(8 * n)
        return struct.unpack(f"<{n}d", data)



D, G, M = 2, 5, 2
POLICIES = ("tr", "coal", "supp")
WIDTHS = (10, 6)


# --------------------------------------------------------------------------
# npy loading (1-D little-endian float64)
# --------------------------------------------------------------------------
def load_npy_1d(path):
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"not a npy file: {path}")
        version = f.read(2)
        if version == b"\x01\x00":
            hlen = struct.unpack("<H", f.read(2))[0]
        elif version == b"\x02\x00":
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"unsupported npy version: {version!r}")
        header = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        if header.get("fortran_order") or header["descr"] != "<f8" or len(header["shape"]) != 1:
            raise ValueError(f"unsupported header: {header}")
        n = int(header["shape"][0])
        data = f.read(8 * n)
        return struct.unpack(f"<{n}d", data)


# --------------------------------------------------------------------------
# Eventizer and policies
# --------------------------------------------------------------------------
def support_points(scores, tau):
    return [i for i, s in enumerate(scores) if s >= tau]


def stage_from_points(pts, T, d=D, g=G, m=M):
    """S_{d,g,m}(X): dilate runs by d, merge gaps <= g, drop length < m."""
    pts = list(pts)
    if not pts:
        return []
    for i in range(1, len(pts)):
        if pts[i] <= pts[i - 1]:
            raise ValueError("support points must be strictly ascending")
    runs = []
    a = b = pts[0]
    for p in pts[1:]:
        if p == b + 1:
            b = p
        else:
            runs.append((a, b))
            a = b = p
    runs.append((a, b))
    merged = []
    for a, b in runs:
        aa, bb = max(0, a - d), min(T - 1, b + d)
        if merged and aa - merged[-1][1] - 1 <= g:
            merged[-1] = [merged[-1][0], max(merged[-1][1], bb)]
        else:
            merged.append([aa, bb])
    return [(a, b) for a, b in merged if b - a + 1 >= m]


def tr_emit(stage, c):
    """Truncate-and-resume, mu = 1.  rho = end of last emitted alarm."""
    out = []
    rho = None
    for a, b in stage:
        if rho is None or a - rho - 1 > c:
            out.append((a, b))
            rho = b
            continue
        q = max(a, rho + c + 1)
        if q <= b:
            out.append((q, b))
            rho = b
    return out


def coal_emit(stage, c):
    out = []
    for a, b in stage:
        if not out or a - out[-1][1] - 1 > c:
            out.append([a, b])
        elif b > out[-1][1]:
            out[-1][1] = b
    return [(a, b) for a, b in out]


def supp_emit(stage, c):
    out = []
    anchor = None
    for a, b in stage:
        if anchor is None or a - anchor - 1 > c:
            out.append((a, b))
            anchor = b
    return out


def emit(policy, stage, c):
    if policy == "tr":
        return tr_emit(stage, c)
    if policy == "coal":
        return coal_emit(stage, c)
    if policy == "supp":
        return supp_emit(stage, c)
    raise ValueError(policy)


def lam(c, g=G):
    return max(0, c - g - 1)


def stable_tr(c, d=D, g=G):
    return c < 2 * d + g + 2


def regular(m, d):
    return m <= d + 1


# --------------------------------------------------------------------------
# Intervals, coverage, mapping
# --------------------------------------------------------------------------
def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def intervals_to_mask(intervals, T):
    mask = 0
    for a, b in intervals:
        a = max(0, a)
        b = min(T - 1, b)
        if a <= b:
            mask |= ((1 << (b - a + 1)) - 1) << a
    return mask


def mask_size(mask):
    return mask.bit_count()


def intersect_count(intervals, lo, hi):
    """Distinct positions in union(intervals) cap [lo,hi]."""
    if hi < lo:
        return 0
    total = 0
    for a, b in merge_intervals(intervals):
        if b < lo:
            continue
        if a > hi:
            break
        total += max(0, min(b, hi) - max(a, lo) + 1)
    return total


def expand_events(events, T_native, stride, width):
    """One native interval per emitted event, clipped, never merged."""
    out = []
    for a, b in events:
        left = int(a) * int(stride)
        right = int(b) * int(stride) + int(width) - 1
        if left >= T_native:
            continue
        out.append((left, min(T_native - 1, right)))
    return out


def episode_score_interval(episode, stride, width, T_native, T_score):
    onset, end = int(episode[0]), int(episode[1])
    if int(stride) > int(width):
        raise AssertionError("stride > width breaks score/native equivalence")
    hi = min(T_score - 1, end // stride)
    lo = max(0, (onset - width + 1 + stride - 1) // stride)
    if lo > hi:
        return None
    return (lo, hi)


def hit(events, episode, rule="overlap"):
    onset, end = episode
    for l, r in events:
        if rule == "overlap":
            if l <= end and r >= onset:
                return True
        elif rule == "strict":
            if l <= end and r >= onset and l >= onset:
                return True
        elif rule == "near30":
            if l <= end and r >= onset - 30:
                return True
        else:
            raise ValueError(rule)
    return False


def masking_immune_suffixes(stage, c, g=G):
    """[a(I)+lambda, b(I)] positions immune to every addition (TR, mu=1)."""
    L = lam(c, g)
    return [(a + L, b) for a, b in stage if a + L <= b], L
