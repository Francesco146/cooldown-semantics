"""Conventions for the frozen score arrays and derived metadata."""
from __future__ import annotations

from pathlib import Path

import numpy as np

STREAM_SPECS = {
    "swat_pointwise": ("swat", "pointwise", 1, 1),
    "swat_windowed": ("swat", "windowed", 8, 64),
    "swat_pca_spe_corr": ("swat", "pca_spe_corr", 1, 1),
    "wadi_pointwise": ("wadi", "pointwise", 1, 1),
    "wadi_windowed": ("wadi", "windowed", 8, 64),
    "wadi_pca_spe_corr": ("wadi", "pca_spe_corr", 1, 1),
}
DATASETS = ("swat", "wadi")
PARTITIONS = ("nominal", "attack")
DETECTORS = ("pointwise", "windowed", "pca_spe_corr")
ARRAY_NAMES = [
    f"{dataset}_{partition}_{detector}.npy"
    for dataset in DATASETS
    for partition in PARTITIONS
    for detector in DETECTORS
]


def stream_axes(stream: str) -> tuple[str, str, int, int]:
    """Return ``(dataset, detector, stride, width)`` for a stream identifier."""
    return STREAM_SPECS[stream]


def load_score(arrays_dir: str | Path, stream: str, partition: str = "attack") -> np.ndarray:
    dataset, detector, _, _ = stream_axes(stream)
    return np.load(Path(arrays_dir) / f"{dataset}_{partition}_{detector}.npy")


def labels_from_cells(cells: list[dict], stream: str) -> np.ndarray:
    first = next(c for c in cells if c["stream"] == stream)
    labels = np.zeros(int(first["T_native"]), dtype=bool)
    for episode in first["episodes"]:
        labels[int(episode["start"]): int(episode["end"]) + 1] = True
    return labels
