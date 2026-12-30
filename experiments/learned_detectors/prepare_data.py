
#!/usr/bin/env python3
"""Cut the fit, calibration and attack segments exactly as in the paper.

Writes ``swat.npz`` and ``wadi.npz`` to the output directory. These intermediate
arrays derive from the official iTrust records and must not be redistributed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cooldown_semantics.detectors import baseline_scores as gen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="directory containing the four official iTrust records")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs-dir", type=Path, default=ROOT / "configs" / "datasets")
    args = parser.parse_args()
    data = args.data_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    swat_cfg = json.loads((args.configs_dir / "swat_config_frozen_v7.json").read_text())["preprocessing"]
    cols = swat_cfg["features"]["columns"]
    startup = swat_cfg["startup_discard_samples"]
    fit_n = swat_cfg["split"]["fit_samples"]
    cal_n = swat_cfg["split"]["calibration_samples"]

    def read_swat(name, sheet):
        frame = pd.read_excel(data / name, sheet_name=sheet, header=1, engine="calamine")
        frame.columns = [str(k).strip() for k in frame.columns]
        return frame[cols].apply(pd.to_numeric).to_numpy(np.float64)

    normal = read_swat("SWaT_Dataset_Normal_v1.xlsx", 0)
    np.savez(out / "swat.npz",
             fit=normal[startup:startup + fit_n],
             nominal=normal[startup + fit_n:startup + fit_n + cal_n],
             attack=read_swat("SWaT_Dataset_Attack_v0.xlsx", "Combined Data"))
    wadi_cfg = json.loads((args.configs_dir / "wadi_config_frozen_v1_1.json").read_text())
    arrays = gen.load_wadi(data / "WADI_14days.csv", data / "WADI_attackdataLABLE.csv", wadi_cfg)
    np.savez(out / "wadi.npz", fit=arrays.fit, nominal=arrays.nominal, attack=arrays.attack)
    print(f"wrote {out / 'swat.npz'} and {out / 'wadi.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
