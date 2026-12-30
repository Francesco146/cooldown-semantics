#!/usr/bin/env python3
"""Rebuild and validate the six frozen SWaT/WADI score-stream pairs.

This program implements only choices already fixed by the recovered v7/v1.1
configurations and RQ5 manifests.  It never treats a merely plausible stream as
canonical: every output is checked against the P3B structural signatures and
hash prefixes, and the report distinguishes exact, structural-only and failed
matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SCORING_EXTRA_HINT = (
    "the score generator needs the optional scoring extras: pip install -e '.[scoring]'"
)


def _pandas():
    """Import pandas on demand; it is part of the optional scoring extras."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(SCORING_EXTRA_HINT) from exc
    return pd


def _sklearn():
    """Import scikit-learn estimators on demand (optional scoring extras)."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(SCORING_EXTRA_HINT) from exc
    return PCA, StandardScaler


def _installed_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


EXPECTED_INPUTS = {
    "swat_normal": {
        "name": "SWaT_Dataset_Normal_v1.xlsx",
        "size": 130_566_907,
        "sha256": "fb7bb0a9c10f86ad29d8f2ae4fd09284e7db70c76350f5b2afcca58d9ace6c49",
    },
    "swat_attack": {
        "name": "SWaT_Dataset_Attack_v0.xlsx",
        "size": 116_016_616,
        "sha256": "6cc72c24425453879bac1565cae4c6f35ad585a578510ab2a27b325d1bac2e8d",
    },
    "wadi_normal": {
        "name": "WADI_14days.csv",
        "size": 777_536_658,
        "sha256": "a275bf4f6464d2ea12aa58050d878ed9ac99bbbc084b16d0a6ddfe1c32d052d9",
    },
    "wadi_attack": {
        "name": "WADI_attackdataLABLE.csv",
        "size": 109_308_247,
        "sha256": "7c5877b21b8a5b4904e9feb00b1ef184932a6b8b12b3c46ee7d08ec2d3094aa2",
    },
}


@dataclass(frozen=True)
class DatasetArrays:
    fit: np.ndarray
    nominal: np.ndarray
    attack: np.ndarray
    features: tuple[str, ...]


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            h.update(chunk)
    return h.hexdigest()


def raw_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical_header(value: Any) -> str:
    """Canonical form used by the recovered WADI pipeline and for SWaT trim."""
    text = str(value).strip()
    if "\\" in text:
        text = text.rsplit("\\", 1)[-1]
    return text.strip()


def _unique_mapping(columns: Iterable[Any]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    duplicates: list[str] = []
    for original in columns:
        key = canonical_header(original)
        if key in mapping:
            duplicates.append(key)
        else:
            mapping[key] = original
    if duplicates:
        raise ValueError(f"duplicate canonical headers: {sorted(set(duplicates))}")
    return mapping


def _numeric_frame(frame: pd.DataFrame, columns: Sequence[str], context: str) -> pd.DataFrame:
    pd = _pandas()
    out = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    if out.shape[1] != len(columns):
        raise ValueError(f"{context}: unexpected feature count")
    return out


def _load_swat_sheet(path: Path, required: Sequence[str]) -> pd.DataFrame:
    pd = _pandas()
    book = pd.ExcelFile(path, engine="openpyxl")
    preferred = ["Normal.csv", "Combined Data"]
    candidates = [x for x in preferred if x in book.sheet_names] + [
        x for x in book.sheet_names if x not in preferred
    ]
    errors: list[str] = []
    for sheet in candidates:
        for header in (1, 0):
            try:
                probe = pd.read_excel(book, sheet_name=sheet, header=header, nrows=0)
                mapping = _unique_mapping(probe.columns)
                if all(name in mapping for name in required):
                    original = [mapping[name] for name in required]
                    frame = pd.read_excel(
                        book,
                        sheet_name=sheet,
                        header=header,
                        usecols=original,
                        engine="openpyxl",
                    )
                    frame.columns = [canonical_header(x) for x in frame.columns]
                    return _numeric_frame(frame, required, f"SWaT {path.name}")
            except Exception as exc:  # retain diagnostic, try documented alternatives
                errors.append(f"{sheet!r}/header={header}: {exc}")
    raise ValueError(
        f"{path.name}: could not find all {len(required)} frozen features; "
        + " | ".join(errors[-4:])
    )


def load_swat(normal_path: Path, attack_path: Path, config: dict[str, Any]) -> DatasetArrays:
    features = tuple(config["preprocessing"]["features"]["columns"])
    normal = _load_swat_sheet(normal_path, features)
    attack = _load_swat_sheet(attack_path, features)
    if len(normal) != 495_000:
        raise ValueError(f"SWaT normal rows: expected 495000, found {len(normal)}")
    if len(attack) != 449_919:
        raise ValueError(f"SWaT attack rows: expected 449919, found {len(attack)}")
    if normal.isna().any().any() or attack.isna().any().any():
        raise ValueError("SWaT frozen analysis features must contain no missing values")
    values = normal.to_numpy(dtype=np.float64, copy=True)
    attack_values = attack.to_numpy(dtype=np.float64, copy=True)
    start = int(config["preprocessing"]["startup_discard_samples"])
    n_fit = int(config["preprocessing"]["split"]["fit_samples"])
    n_cal = int(config["preprocessing"]["split"]["calibration_samples"])
    fit = values[start : start + n_fit]
    nominal = values[start + n_fit : start + n_fit + n_cal]
    if len(fit) != n_fit or len(nominal) != n_cal:
        raise ValueError("SWaT split arithmetic failed")
    return DatasetArrays(fit, nominal, attack_values, features)


def _read_wadi(
    path: Path,
    header: int,
    features: Sequence[str],
    *,
    attack: bool,
) -> pd.DataFrame:
    # Loader fix: pandas skips the blank metadata line of WADI_14days.csv, so the
    # nominal header index can be off by one; select the row exposing the Row column.
    pd = _pandas()
    for h in (header, header - 1, header + 1):
        if h < 0:
            continue
        try:
            probe = pd.read_csv(path, header=h, nrows=0, low_memory=False)
            mapping = _unique_mapping(probe.columns)
        except Exception:
            continue
        if any(str(x).lower() == "row" for x in mapping):
            header = h
            break
    required = list(features)
    row_key = "Row"
    if row_key not in mapping:
        row_candidates = [x for x in mapping if x.lower() == "row"]
        if len(row_candidates) != 1:
            raise ValueError(f"{path.name}: Row column not uniquely identifiable")
        row_key = row_candidates[0]
    load_keys = required + [row_key]
    if attack:
        label_candidates = [x for x in mapping if "attack" in x.lower() and "lable" in x.lower()]
        if len(label_candidates) != 1:
            raise ValueError(f"{path.name}: attack label column not uniquely identifiable")
        load_keys.append(label_candidates[0])
    missing = [x for x in required if x not in mapping]
    if missing:
        raise ValueError(f"{path.name}: missing frozen WADI features {missing}")
    originals = [mapping[x] for x in load_keys]
    frame = pd.read_csv(path, header=header, usecols=originals, low_memory=False)
    frame.columns = [canonical_header(x) for x in frame.columns]
    row = pd.to_numeric(frame[row_key], errors="coerce")
    if attack:
        frame = frame.loc[row.notna()].copy()
        row = row.loc[row.notna()]
    elif row.isna().any():
        raise ValueError("WADI normal Row contains malformed values")
    expected = np.arange(1, len(frame) + 1, dtype=np.int64)
    if not np.array_equal(row.to_numpy(dtype=np.int64), expected):
        raise ValueError(f"{path.name}: retained Row is not consecutive 1..N")
    return _numeric_frame(frame, features, f"WADI {path.name}")


def _partition_ffill(frame: pd.DataFrame, context: str) -> np.ndarray:
    filled = frame.ffill()
    if filled.isna().any().any():
        raise ValueError(f"{context}: leading missing value remains after independent forward fill")
    return filled.to_numpy(dtype=np.float64, copy=True)


def load_wadi(normal_path: Path, attack_path: Path, config: dict[str, Any]) -> DatasetArrays:
    features = tuple(config["preprocessing"]["features"]["retained"])
    normal = _read_wadi(normal_path, 4, features, attack=False)
    attack = _read_wadi(attack_path, 1, features, attack=True)
    if len(normal) != 1_209_601:
        raise ValueError(f"WADI normal rows: expected 1209601, found {len(normal)}")
    if len(attack) != 172_801:
        raise ValueError(f"WADI attack rows: expected 172801, found {len(attack)}")
    n_fit = int(config["preprocessing"]["split"]["fit_samples"])
    n_cal = int(config["preprocessing"]["split"]["calibration_samples"])
    fit = _partition_ffill(normal.iloc[:n_fit], "WADI fit")
    nominal = _partition_ffill(normal.iloc[n_fit : n_fit + n_cal], "WADI calibration")
    attack_values = _partition_ffill(attack, "WADI attack")
    return DatasetArrays(fit, nominal, attack_values, features)


def robust_maxz(fit: np.ndarray, *parts: np.ndarray) -> tuple[list[np.ndarray], dict[str, Any]]:
    median = np.median(fit, axis=0)
    mad = np.median(np.abs(fit - median), axis=0)
    scale = 1.4826 * mad + 1e-8
    scores = [np.max(np.abs((x - median) / scale), axis=1) for x in parts]
    return scores, {
        "median_sha256_raw": raw_sha256(median),
        "mad_sha256_raw": raw_sha256(mad),
        "scale_sha256_raw": raw_sha256(scale),
        "min_mad": float(mad.min()),
        "min_scale": float(scale.min()),
    }


def windowed_max(pointwise: np.ndarray, window: int = 64, stride: int = 8) -> np.ndarray:
    x = np.asarray(pointwise, dtype=np.float64)
    if x.ndim != 1 or window < 1 or stride < 1 or len(x) < window:
        raise ValueError("invalid windowed Max-Z input")
    windows = np.lib.stride_tricks.sliding_window_view(x, window)
    return np.max(windows[::stride], axis=1)


def pca_spe(
    fit: np.ndarray,
    parts: Sequence[np.ndarray],
    *,
    solver: str,
    variance: float = 0.95,
    block_rows: int = 100_000,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    PCA, StandardScaler = _sklearn()
    scaler = StandardScaler(with_mean=True, with_std=True).fit(fit)
    fit_z = scaler.transform(fit)
    pca = PCA(n_components=variance, svd_solver=solver).fit(fit_z)
    outputs: list[np.ndarray] = []
    for part in parts:
        score = np.empty(len(part), dtype=np.float64)
        for start in range(0, len(part), block_rows):
            stop = min(len(part), start + block_rows)
            z = scaler.transform(part[start:stop])
            reconstructed = pca.inverse_transform(pca.transform(z))
            residual = z - reconstructed
            score[start:stop] = np.einsum("ij,ij->i", residual, residual)
        outputs.append(score)
    return outputs, {
        "solver": solver,
        "n_components": int(pca.n_components_),
        "first_component_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "retained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "scaler_mean_sha256_raw": raw_sha256(scaler.mean_),
        "scaler_scale_sha256_raw": raw_sha256(scaler.scale_),
        "pca_components_sha256_raw": raw_sha256(pca.components_),
    }


def array_signature(path: Path, array: np.ndarray) -> dict[str, Any]:
    return {
        "path": str(path),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "length": int(len(array)),
        "distinct": int(np.unique(array).size),
        "finite": bool(np.isfinite(array).all()),
        "sha256_file": sha256_file(path),
        "sha256_raw_c_order": raw_sha256(array),
    }


def assess_signature(signature: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    prefix = expected["manifest_sha256_prefix"]
    exact_domain = None
    if signature["sha256_file"].startswith(prefix):
        exact_domain = "npy_file"
    elif signature["sha256_raw_c_order"].startswith(prefix):
        exact_domain = "raw_c_order"
    structural = (
        signature["finite"]
        and signature["length"] == expected["length"]
        and signature["distinct"] == expected["distinct"]
    )
    if exact_domain and structural:
        status = "verified_exact"
    elif structural:
        status = "structural_only"
    else:
        status = "failed"
    return {
        "status": status,
        "hash_domain": exact_domain,
        "length_match": signature["length"] == expected["length"],
        "distinct_match": signature["distinct"] == expected["distinct"],
        "finite": signature["finite"],
        "expected_manifest_sha256_prefix": prefix,
    }


def _stream_expectations(contract: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for stream in contract["streams"]:
        sid = stream["stream_id"]
        out[(sid, "nominal")] = stream["nominal"]
        out[(sid, "attack")] = stream["attack"]
    return out


def preflight(input_dir: Path, dataset: str) -> dict[str, Any]:
    keys = {
        "swat": ("swat_normal", "swat_attack"),
        "wadi": ("wadi_normal", "wadi_attack"),
        "all": tuple(EXPECTED_INPUTS),
    }[dataset]
    checks: dict[str, Any] = {}
    for key in keys:
        expected = EXPECTED_INPUTS[key]
        path = input_dir / expected["name"]
        item: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "expected_size": expected["size"],
            "expected_sha256": expected["sha256"],
        }
        if path.is_file():
            item["size"] = path.stat().st_size
            item["size_match"] = item["size"] == expected["size"]
            item["sha256"] = sha256_file(path)
            item["sha256_match"] = item["sha256"] == expected["sha256"]
        else:
            item["size_match"] = False
            item["sha256_match"] = False
        checks[key] = item
    ready = all(x["exists"] and x["size_match"] and x["sha256_match"] for x in checks.values())
    return {"dataset_scope": dataset, "ready": ready, "inputs": checks}


def _save_and_assess(
    output_dir: Path,
    name: str,
    array: np.ndarray,
    expected: dict[str, Any],
) -> dict[str, Any]:
    path = output_dir / name
    np.save(path, np.asarray(array, dtype=np.float64), allow_pickle=False)
    saved = np.load(path, allow_pickle=False)
    signature = array_signature(path, saved)
    return {"signature": signature, "assessment": assess_signature(signature, expected)}


def generate_dataset(
    dataset: str,
    arrays: DatasetArrays,
    output_dir: Path,
    expectations: dict[tuple[str, str], dict[str, Any]],
    solver: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    maxz, robust_meta = robust_maxz(arrays.fit, arrays.nominal, arrays.attack)
    nominal_maxz, attack_maxz = maxz
    nominal_window = windowed_max(nominal_maxz)
    attack_window = windowed_max(attack_maxz)
    pca_scores, pca_meta = pca_spe(arrays.fit, [arrays.nominal, arrays.attack], solver=solver)
    nominal_pca, attack_pca = pca_scores
    produced = {
        f"{dataset}_pointwise": (
            ("nominal", f"{dataset}_nominal_pointwise.npy", nominal_maxz),
            ("attack", f"{dataset}_attack_pointwise.npy", attack_maxz),
        ),
        f"{dataset}_windowed": (
            ("nominal", f"{dataset}_nominal_windowed.npy", nominal_window),
            ("attack", f"{dataset}_attack_windowed.npy", attack_window),
        ),
        f"{dataset}_pca_spe_corr": (
            ("nominal", f"{dataset}_nominal_pca_spe_corr.npy", nominal_pca),
            ("attack", f"{dataset}_attack_pca_spe_corr.npy", attack_pca),
        ),
    }
    stream_report: dict[str, Any] = {}
    for stream_id, parts in produced.items():
        stream_report[stream_id] = {}
        for partition, filename, array in parts:
            stream_report[stream_id][partition] = _save_and_assess(
                output_dir, filename, array, expectations[(stream_id, partition)]
            )
    exact = all(
        part["assessment"]["status"] == "verified_exact"
        for stream in stream_report.values()
        for part in stream.values()
    )
    structural = all(
        part["assessment"]["status"] in {"verified_exact", "structural_only"}
        for stream in stream_report.values()
        for part in stream.values()
    )
    return {
        "dataset": dataset,
        "features": list(arrays.features),
        "shapes": {
            "fit": list(arrays.fit.shape),
            "nominal": list(arrays.nominal.shape),
            "attack": list(arrays.attack.shape),
        },
        "robust_scaling": robust_meta,
        "pca": pca_meta,
        "streams": stream_report,
        "all_exact": exact,
        "all_structural": structural,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--swat-config", type=Path, required=True)
    parser.add_argument("--wadi-config", type=Path, required=True)
    parser.add_argument("--dataset", choices=("all", "swat", "wadi"), default="all")
    parser.add_argument(
        "--pca-solver",
        choices=("full", "covariance_eigh", "auto"),
        default="full",
        help="full is the primary deterministic profile; alternatives are explicit audit arms",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    report_path = args.report or args.output_dir / "score_generation_report.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": _installed_version("pandas"),
            "scikit_learn": _installed_version("scikit-learn"),
        },
        "pca_solver": args.pca_solver,
    }
    gate = preflight(args.input_dir, args.dataset)
    report["preflight"] = gate
    if not gate["ready"]:
        report["status"] = "blocked_missing_or_mismatched_source_dataset"
        json_dump(report_path, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    if args.preflight_only:
        report["status"] = "ready_preflight_only"
        json_dump(report_path, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    swat_config = json.loads(args.swat_config.read_text(encoding="utf-8"))
    wadi_config = json.loads(args.wadi_config.read_text(encoding="utf-8"))
    expectations = _stream_expectations(contract)
    reports: list[dict[str, Any]] = []
    if args.dataset in {"all", "swat"}:
        data = load_swat(
            args.input_dir / EXPECTED_INPUTS["swat_normal"]["name"],
            args.input_dir / EXPECTED_INPUTS["swat_attack"]["name"],
            swat_config,
        )
        reports.append(generate_dataset("swat", data, args.output_dir, expectations, args.pca_solver))
    if args.dataset in {"all", "wadi"}:
        data = load_wadi(
            args.input_dir / EXPECTED_INPUTS["wadi_normal"]["name"],
            args.input_dir / EXPECTED_INPUTS["wadi_attack"]["name"],
            wadi_config,
        )
        reports.append(generate_dataset("wadi", data, args.output_dir, expectations, args.pca_solver))
    report["datasets"] = reports
    if all(x["all_exact"] for x in reports):
        report["status"] = "verified_exact"
        code = 0
    elif all(x["all_structural"] for x in reports):
        report["status"] = "structural_only_not_admissible_as_canonical"
        code = 3
    else:
        report["status"] = "failed_signature_validation"
        code = 4
    json_dump(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
