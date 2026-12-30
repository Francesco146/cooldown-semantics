# Tested environments and resources

## Baseline and dataset-free workflows

`pyproject.toml` declares Python 3.11+ and `numpy>=1.24`. Optional scoring extras:
`pandas>=2.0`, `scikit-learn>=1.3`, `openpyxl>=3.1`.

| context | OS / hardware | Python | NumPy | Result |
|---|---|---|---|---|
| Artifact validation and dataset-free tests | macOS 15.8.3 arm64, 8 cores, 16 GiB | 3.15.2 | 2.5.5 | dataset-free suite passes in about 15 s |
| Earlier dataset-free check | clean environment | 3.13.5 | 2.3.5 | dataset-free checks passed |

## Recorded score-generation environment

numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, macOS arm64. On that environment all eight max-z
arrays matched retained arrays bit for bit except SWaT attack pointwise (relative 6e-18), and
PCA-SPE arrays matched within relative 3.4e-13. A different numeric stack may report
`structural_only` (exit 3) for PCA-SPE arrays; see `docs/REPRODUCE.md`.

A clean installation of the package in a fresh virtual environment (Python 3.15.2, NumPy 2.5.5,
no scoring extras) was tested: `pip install .` succeeds, `cooldown-verify` reports 15 checks
passed, and the `pca_spe` unit test is skipped because scikit-learn is absent.

## Learned-detector stage

Recorded environment: macOS Apple M1 (8 cores, 16 GiB), Python 3.13.18, TensorFlow 2.22.1,
Keras 3.16.0, NumPy 2.5.5, scikit-learn 1.10.0, pandas 3.1.2, python-calamine 0.11.0, gcc.
Exact lock: `experiments/learned_detectors/requirements-learned.txt`. CNN training 20 epochs
took 3,347 s on SWaT and 6,255 s on WADI on the recorded machine; AE runs are faster.

## Frozen-array workflow resource estimates

Recorded 8-core reference machine: calibration c=10 about 60 s; c=10 census about 663 s;
c=6 calibration about 420 s; c=6 census about 808 s; sweep about 1,039 s after calibration;
TR c=10 vulnerability about 150 s; independent verifier 28,670–29,942 full recomputations.
Peak memory is modest (about 46 MB for the single-stream benchmark; a few GB at most when
running the sweep with parallel workers).
