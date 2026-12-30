"""Exact support-equality verification at the authoritative selected thresholds.

Run from the artifact root:
  python experiments/realizability/verify_support_equality.py \
      --data-dir <itrust-data-dir> --frozen-dir <arrays-dir> --out <out.json>

The official iTrust records and the frozen score arrays are not redistributed.
The procedure writes aggregate equality evidence only: setting keys, thresholds,
admissible counts, and mismatch counts. It exports no raw data, arrays,
positions, replacement values, or channel-level information.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ARTIFACT_ROOT = Path(__file__).resolve().parents[2]


def load_extended(root: Path):
    path = root / "experiments/realizability/verify_realizability_extended.py"
    spec = importlib.util.spec_from_file_location("fdi_check_extended", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory containing the four official iTrust records")
    ap.add_argument("--frozen-dir", type=Path, required=True,
                    help="directory containing the frozen attack score arrays")
    ap.add_argument("--out", type=Path, required=True,
                    help="output JSON path (write outside results/ to keep reference evidence immutable)")
    args = ap.parse_args()
    root = args.artifact_root.resolve()
    data_dir = args.data_dir.resolve()
    frozen_dir = args.frozen_dir.resolve()
    out = args.out

    mod = load_extended(root)
    gen = mod.load_generator(root / "src/cooldown_semantics/detectors/baseline_scores.py")
    thresholds = mod.selected_thresholds(root / "results/detection")
    data = {ds: mod.analyse(gen, ds, root / "configs/datasets",
                            data_dir, frozen_dir)
            for ds in ("swat", "wadi")}

    per_setting = []
    total = 0
    for t in thresholds:
        d = data[t["dataset"]]
        score = d["attack_maxz"] if t["kind"] == "pointwise" else d["spe"]
        frozen = (d["frozen_pointwise"] if t["kind"] == "pointwise"
                  else d["frozen_pca"])
        support = score >= t["threshold"]
        frozen_support = frozen >= t["threshold"]
        mismatch = int(np.count_nonzero(support != frozen_support))
        total += mismatch
        per_setting.append({
            "c": t["c"], "dataset": t["dataset"], "kind": t["kind"],
            "domain": t["domain"], "budget": t["budget"], "policy": t["policy"],
            "threshold": t["threshold"],
            "admissible": int((~support).sum()),
            "support_mismatch": mismatch,
        })

    summary = {
        "purpose": "exact position-by-position support equality at the selected thresholds",
        "threshold_rule": "support = (score >= threshold)",
        "settings": len(per_setting),
        "total_support_mismatches": total,
        "exact_support_equality": total == 0,
        "stream_bitwise_equality": {
            ds: {"pointwise": d["bitwise_pointwise"], "pca_spe_corr": d["bitwise_pca"]}
            for ds, d in data.items()
        },
        "per_setting": per_setting,
        "note": "Aggregate equality evidence only; no raw arrays or positions are exported.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("settings", summary["settings"], "support mismatches", total,
          "exact", summary["exact_support_equality"])
    for ds, flags in summary["stream_bitwise_equality"].items():
        print(ds, flags)
    print("wrote", out)


if __name__ == "__main__":
    main()
