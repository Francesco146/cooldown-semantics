"""Single-sample false-data-injection (FDI) realizability of tested additions.

For every threshold selected by TR, coalescing and suppression in the main experiments
(c = 10 and c = 6, both domains, all budgets), on the pointwise max-z and
PCA-SPE streams, the script checks whether every admissible addition position
of the attack stream (score below the threshold) can be pushed to or above the
threshold by changing ONE sensor reading at ONE sample to a value within that
sensor's range observed in normal operation (fit + calibration segments).
All other samples, and therefore all other scores, are unchanged, so the
change is exactly one addition in the sense of the paper.

Scores are rebuilt with the canonical generator (src/cooldown_semantics/detectors/baseline_scores.py). As a
correctness gate, the rebuilt attack support density at every selected
threshold must equal the value recorded in the crossed-detection CSVs;
otherwise the script stops without writing results.

Windowed max-z streams are out of scope: one native sample enters up to eight
windows and can therefore produce several additions.

Only aggregate numbers are written; no data or arrays are exported.

Usage:
  python verify_realizability_extended.py \
      --generator src/cooldown_semantics/detectors/baseline_scores.py \
      --configs-dir configs/datasets --data-dir <itrust-data-dir> \
      --results-dir results/detection --frozen-dir <arrays-dir> --out <out.json>
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

STREAMS = ("pointwise", "pca_spe_corr")


def load_generator(path: Path):
    spec = importlib.util.spec_from_file_location("score_generator", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


def selected_thresholds(results_dir: Path):
    rows = []
    for c in (10, 6):
        with open(results_dir / f"c{c}_crossed_detection.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["diagonal"] != "True" or r["policy"] not in ("tr", "coal", "supp"):
                    continue
                ds, kind = r["stream"].split("_", 1)
                if kind not in STREAMS:
                    continue
                rows.append(dict(c=c, dataset=ds, kind=kind, domain=r["domain"],
                                 budget=r["budget"], policy=r["policy"],
                                 threshold=float(r["threshold"]),
                                 density=float(r["attack_support_density"])))
    return rows


def analyse(gen, ds: str, configs: Path, data: Path, frozen_dir: Path):
    if ds == "swat":
        cfg = json.loads((configs / "swat_config_frozen_v7.json").read_text())
        A = gen.load_swat(data / "SWaT_Dataset_Normal_v1.xlsx",
                          data / "SWaT_Dataset_Attack_v0.xlsx", cfg)
    else:
        cfg = json.loads((configs / "wadi_config_frozen_v1_1.json").read_text())
        A = gen.load_wadi(data / "WADI_14days.csv",
                          data / "WADI_attackdataLABLE.csv", cfg)
    normal = np.vstack([A.fit, A.nominal])
    lo, hi = normal.min(axis=0), normal.max(axis=0)

    # pointwise max-z, exactly as robust_maxz in the generator
    med = np.median(A.fit, axis=0)
    mad = np.median(np.abs(A.fit - med), axis=0)
    scale = 1.4826 * mad + 1e-8
    attack_maxz = np.max(np.abs((A.attack - med) / scale), axis=1)
    reach = np.maximum(np.abs(hi - med), np.abs(lo - med)) / scale  # per channel

    # PCA-SPE, exactly as pca_spe in the generator (svd_solver="full")
    scaler = StandardScaler(with_mean=True, with_std=True).fit(A.fit)
    pca = PCA(n_components=0.95, svd_solver="full").fit(scaler.transform(A.fit))
    comp = pca.components_
    q = 1.0 - (comp ** 2).sum(axis=0)          # ||(I - P^T P) e_k||^2 per channel
    z = scaler.transform(A.attack)
    resid = z - pca.inverse_transform(pca.transform(z))
    spe = np.einsum("ij,ij->i", resid, resid)
    zlo = (lo - scaler.mean_) / scaler.scale_
    zhi = (hi - scaler.mean_) / scaler.scale_
    best_spe = np.zeros(len(z))
    for zend in (zlo, zhi):  # SPE is convex in the changed coordinate: check endpoints
        a = zend[None, :] - z
        best_spe = np.maximum(best_spe,
                              (spe[:, None] + 2 * a * resid + a * a * q[None, :]).max(axis=1))
    frozen_pointwise = np.load(frozen_dir / f"{ds}_attack_pointwise.npy")
    frozen_pca = np.load(frozen_dir / f"{ds}_attack_pca_spe_corr.npy")
    return dict(attack_maxz=attack_maxz, reach=reach, spe=spe, best_spe=best_spe,
                q=q, n_components=int(comp.shape[0]), features=list(A.features),
                frozen_pointwise=frozen_pointwise, frozen_pca=frozen_pca,
                bitwise_pointwise=bool(np.array_equal(attack_maxz, frozen_pointwise)),
                bitwise_pca=bool(np.array_equal(spe, frozen_pca)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", type=Path, required=True)
    ap.add_argument("--configs-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True,
                    help="directory containing c10_crossed_detection.csv and c6_crossed_detection.csv")
    ap.add_argument("--frozen-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gen = load_generator(args.generator)
    thr = selected_thresholds(args.results_dir)
    data = {ds: analyse(gen, ds, args.configs_dir, args.data_dir, args.frozen_dir) for ds in ("swat", "wadi")}

    per_setting, mismatches = [], []
    for t in thr:
        d = data[t["dataset"]]
        score = d["attack_maxz"] if t["kind"] == "pointwise" else d["spe"]
        support = score >= t["threshold"]
        frozen_score = d["frozen_pointwise"] if t["kind"] == "pointwise" else d["frozen_pca"]
        frozen_support = frozen_score >= t["threshold"]
        support_mismatch = int(np.count_nonzero(support != frozen_support))
        density = float(support.mean())
        if abs(density - t["density"]) > 1e-12:
            mismatches.append({**t, "rebuilt_density": density})
        admissible = ~support
        if t["kind"] == "pointwise":
            feasible = admissible if d["reach"].max() >= t["threshold"] else np.zeros_like(admissible)
            channels_reaching = int((d["reach"] >= t["threshold"]).sum())
        else:
            feasible = admissible & (d["best_spe"] >= t["threshold"])
            channels_reaching = None
        per_setting.append({**t, "admissible": int(admissible.sum()),
                            "fdi_realizable": int(feasible.sum()),
                            "channels_reaching_threshold": channels_reaching,
                            "support_mismatch": support_mismatch})

    if mismatches:
        print(f"GATE FAILED: {len(mismatches)} rebuilt densities differ from the artifact")
        for m in mismatches[:5]:
            print("  ", m)
        sys.exit(1)

    groups = defaultdict(lambda: {"settings": 0, "admissible": 0, "fdi_realizable": 0})
    for r in per_setting:
        g = groups[f"c={r['c']} {r['dataset']}_{r['kind']} {r['policy']}"]
        g["settings"] += 1
        g["admissible"] += r["admissible"]
        g["fdi_realizable"] += r["fdi_realizable"]

    summary = {
        "gate": "rebuilt attack support densities match the artifact at all "
                f"{len(per_setting)} selected thresholds",
        "range_criterion": "per-channel [min, max] over fit + calibration segments",
        "datasets": {ds: {"channels": len(d["features"]),
                          "pca_components": d["n_components"],
                          "min_pca_residual_norm_sq": float(d["q"].min()),
                          "max_in_range_maxz": float(d["reach"].max())}
                     for ds, d in data.items()},
        "settings": len(per_setting),
        "groups_count": len(groups),
        "groups": dict(sorted(groups.items())),
        "all_admissible_additions_realizable": all(
            r["admissible"] == r["fdi_realizable"] for r in per_setting),
        "exact_support_equality": all(r["support_mismatch"] == 0 for r in per_setting),
        "total_support_mismatches": sum(r["support_mismatch"] for r in per_setting),
        "stream_bitwise_equality": {
            ds: {"pointwise": d["bitwise_pointwise"], "pca_spe_corr": d["bitwise_pca"]}
            for ds, d in data.items()},
        "per_setting": per_setting,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    for k, g in summary["groups"].items():
        print(f"{k}: {g['fdi_realizable']}/{g['admissible']} additions realizable "
              f"({g['settings']} settings)")
    print("all admissible additions realizable:", summary["all_admissible_additions_realizable"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
