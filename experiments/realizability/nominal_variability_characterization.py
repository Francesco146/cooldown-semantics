"""Aggregate nominal-variability and PCA-SPE channel-concentration characterization.

Run from the extracted artifact root (or pass --artifact-root):
  python3 fdi_realizability/extended/procedures/nominal_pca.py \
      --data-dir <itrust-data-dir>

The official iTrust records are not redistributed. The procedure writes only
aggregate statistics: no channel names, replacement values, positions, or
targeting information are exported.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

ARTIFACT_ROOT = ROOT


def load_generator(path):
    spec = importlib.util.spec_from_file_location("score_generator", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


def load(gen, ds, data_dir, root):
    if ds == "swat":
        cfg = json.loads((root / "configs/datasets/swat_config_frozen_v7.json").read_text())
        return gen.load_swat(data_dir / "SWaT_Dataset_Normal_v1.xlsx",
                             data_dir / "SWaT_Dataset_Attack_v0.xlsx", cfg)
    cfg = json.loads((root / "configs/datasets/wadi_config_frozen_v1_1.json").read_text())
    return gen.load_wadi(data_dir / "WADI_14days.csv",
                         data_dir / "WADI_attackdataLABLE.csv", cfg)


def runs(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts, len(idx) - 1]
    return [(int(idx[a]), int(idx[b])) for a, b in zip(starts, ends)]


def agg(values):
    v = np.asarray(values, dtype=float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def nominal_stats(A):
    fit = np.asarray(A.fit, dtype=float)
    nominal = np.asarray(A.nominal, dtype=float)
    both = np.vstack([fit, nominal])
    med = np.median(fit, axis=0)
    mad = np.median(np.abs(fit - med), axis=0)
    scale = 1.4826 * mad + 1e-8
    z = np.abs(both - med) / scale
    n = fit.shape[1]
    distinct = np.array([np.unique(both[:, k]).size for k in range(n)])
    stats = {
        "within1": np.mean(z <= 1.0, axis=0),
        "within3": np.mean(z <= 3.0, axis=0),
        "gt3": np.mean(z > 3.0, axis=0),
        "gt5": np.mean(z > 5.0, axis=0),
        "gt10": np.mean(z > 10.0, axis=0),
        "gt100": np.mean(z > 100.0, axis=0),
        "p50": np.percentile(z, 50, axis=0),
        "p90": np.percentile(z, 90, axis=0),
        "p99": np.percentile(z, 99, axis=0),
        "p999": np.percentile(z, 99.9, axis=0),
        "p9999": np.percentile(z, 99.99, axis=0),
        "zmax": z.max(axis=0),
    }
    cal_med = np.median(nominal, axis=0)
    cal_mad = np.median(np.abs(nominal - cal_med), axis=0)
    cal_ratio = (cal_mad + 1e-12) / (mad + 1e-12)
    isolated = multi = total_runs = 0
    max_run = 0
    for k in range(n):
        rs = runs(z[:, k] > 10.0)
        total_runs += len(rs)
        isolated += sum(1 for a, b in rs if b == a)
        multi += sum(1 for a, b in rs if b > a)
        max_run = max(max_run, max((b - a + 1 for a, b in rs), default=0))
    return {
        "channels": int(n),
        "fit_samples": int(len(fit)),
        "calibration_samples": int(len(nominal)),
        "distinct_values": agg(distinct),
        "fraction_within_1_mad": agg(stats["within1"]),
        "fraction_within_3_mad": agg(stats["within3"]),
        "fraction_gt_3": agg(stats["gt3"]),
        "fraction_gt_5": agg(stats["gt5"]),
        "fraction_gt_10": agg(stats["gt10"]),
        "fraction_gt_100": agg(stats["gt100"]),
        "standardized_deviation_percentiles": {
            "p50": agg(stats["p50"]), "p90": agg(stats["p90"]),
            "p99": agg(stats["p99"]), "p99_9": agg(stats["p999"]),
            "p99_99": agg(stats["p9999"]), "max": agg(stats["zmax"]),
        },
        "runs_above_10_mad": {
            "total_runs": int(total_runs), "isolated_runs": int(isolated),
            "multi_sample_runs": int(multi), "longest_run": int(max_run),
            "channels_with_any_run": int(sum(1 for k in range(n) if np.any(z[:, k] > 10.0))),
        },
        "calibration_to_fit_mad_ratio": agg(cal_ratio),
        "note": "Aggregate only; no channel names, replacement values, or sample coordinates are exported.",
    }


def pca_concentration(A, thresholds):
    fit = np.asarray(A.fit, dtype=float)
    attack = np.asarray(A.attack, dtype=float)
    scaler = StandardScaler(with_mean=True, with_std=True).fit(fit)
    pca = PCA(n_components=0.95, svd_solver="full").fit(scaler.transform(fit))
    comp = pca.components_
    q = 1.0 - (comp ** 2).sum(axis=0)
    z = scaler.transform(attack)
    resid = z - pca.inverse_transform(pca.transform(z))
    spe = np.einsum("ij,ij->i", resid, resid)
    lo = np.min(np.vstack([fit, A.nominal]), axis=0)
    hi = np.max(np.vstack([fit, A.nominal]), axis=0)
    zlo = (lo - scaler.mean_) / scaler.scale_
    zhi = (hi - scaler.mean_) / scaler.scale_
    chan_max = np.zeros(len(q))
    for zend in (zlo, zhi):
        a = zend[None, :] - z
        cand = (spe[:, None] + 2 * a * resid + a * a * q[None, :]).max(axis=0)
        chan_max = np.maximum(chan_max, cand)
    order = np.argsort(chan_max)[::-1]
    rows = [{"threshold": float(t),
             "channels_reaching_anywhere": int((chan_max >= float(t)).sum()),
             "channel_fraction": float((chan_max >= float(t)).mean())}
            for t in sorted(set(float(x) for x in thresholds))]
    return {
        "pca_components": int(comp.shape[0]),
        "channels": int(len(chan_max)),
        "thresholds": rows,
        "channels_reaching_min": min(r["channels_reaching_anywhere"] for r in rows),
        "channels_reaching_max": max(r["channels_reaching_anywhere"] for r in rows),
        "top1_over_top2": float(chan_max[order[0]] / max(chan_max[order[1]], 1e-300)),
        "top1_over_median": float(chan_max[order[0]] / max(np.median(chan_max), 1e-300)),
        "scope": "Per-channel global maximum over all attack positions; aggregate counts only, no channel names or positions.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory containing the four official iTrust records")
    ap.add_argument("--fdi-results", type=Path,
                    default=ROOT / "results" / "realizability" / "fdi_results_extended.json")
    ap.add_argument("--out", type=Path, required=True,
                    help="output JSON path (write outside results/ to keep reference evidence immutable)")
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    out = args.out
    gen = load_generator(ROOT / "src" / "cooldown_semantics" / "detectors" / "baseline_scores.py")
    fdi = json.loads(args.fdi_results.read_text(encoding="utf-8"))
    result = {}
    for ds in ("swat", "wadi"):
        A = load(gen, ds, data_dir, ROOT)
        thresholds = [s["threshold"] for s in fdi["per_setting"]
                      if s["dataset"] == ds and s["kind"] == "pca_spe_corr"]
        result[ds] = {"nominal": nominal_stats(A), "pca_spe": pca_concentration(A, thresholds)}
        print(ds, "nominal done; pca channels", result[ds]["pca_spe"]["channels"],
              "reach min/max", result[ds]["pca_spe"]["channels_reaching_min"],
              result[ds]["pca_spe"]["channels_reaching_max"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
