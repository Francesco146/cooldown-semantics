# Learned-detector workflow

The learned-detector stage evaluates an autoencoder (AE) and a CNN from the public code of Fung
et al. (ESORICS 2022), commit `30d4439b1716596564df27d8045e97e25d38cbd6`, MIT licence (upstream
code not redistributed). It uses the same SWaT/WADI records, channels (25 and 39), fit,
calibration and attack segments as the linear score pipeline.

## Protocol

- Architectures (unmodified classes): AE `AEED` nH=5, cf=2.5; CNN `ConvNN` units=32,
  history=200, layers=8, kernel=3.
- Training: batch 512, random 80/20 train/validation split (state 42), Adam, early stopping
  with patience 3. Primary seed 2021; AE sensitivity seeds 2022 and 2023; CNN primary only.
- Scoring: mean squared error per native sample. CNN predicts sample `t+1` from
  `t-200..t-1`; its score is placed at `t+1` and the first 201 samples of each segment have no
  score. Evaluation shifts episode coordinates by 201.
- Eventizer and calibration: `(d, g, m) = (2, 5, 2)`, `mu = 1`, duty cap 0.25, budgets
  0.1/0.2/0.5/1.0 events/hour, both candidate domains, lowest feasible threshold; `c=10`
  primary, `c=6` secondary.
- Every admissible single addition is tested. The protocol was fixed before training. The one
  logged deviation: both CNNs were capped at 20 epochs instead of up to 100 with early stopping,
  decided before any score or threshold was computed.

## Commands

Use a separate Python 3.13 environment and create output directories explicitly:

```bash
python3.13 -m venv .venv-learned
.venv-learned/bin/python -m pip install -r experiments/learned_detectors/requirements-learned.txt
git clone https://github.com/pwwl/ics-anomaly-detection.git <fung-repo>
git -C <fung-repo> checkout 30d4439b1716596564df27d8045e97e25d38cbd6
mkdir -p <data-npz-dir> <scores-dir> <work>/results/learned_detectors

.venv-learned/bin/python experiments/learned_detectors/prepare_data.py   --data-dir <itrust-data-dir> --out-dir <data-npz-dir>
.venv-learned/bin/python experiments/learned_detectors/train_detectors.py   <fung-repo> <data-npz-dir>/swat.npz <scores-dir>/swat_AE_2021.npz AE 2021
.venv-learned/bin/python experiments/learned_detectors/train_detectors.py   <fung-repo> <data-npz-dir>/wadi.npz <scores-dir>/wadi_AE_2021.npz AE 2021
.venv-learned/bin/python experiments/learned_detectors/train_detectors.py   <fung-repo> <data-npz-dir>/swat.npz <scores-dir>/swat_CNN_2021.npz CNN 2021
.venv-learned/bin/python experiments/learned_detectors/train_detectors.py   <fung-repo> <data-npz-dir>/wadi.npz <scores-dir>/wadi_CNN_2021.npz CNN 2021
# AE sensitivity seeds: repeat for swat/wadi AE 2022 and 2023

.venv-learned/bin/python experiments/learned_detectors/evaluate_all.py   --scores-dir <scores-dir> --cells results/metadata/cells.json   --out-csv <work>/results/learned_detectors/learned_detector_reproduction.csv   --out-summary <work>/results/learned_detectors/learned_detector_summary.json
```

Each training run also writes a `.keras` model next to the `.npz` output.

## Results (primary seed 2021, both datasets combined)

| detector | width | TR detected/certified | suppression vulnerable/detected | admitting settings |
|---|---:|---:|---:|---:|
| AE | 10 | 275/275 | 74/89 | 8/16 |
| AE | 6 | 275/275 | 103/119 | 8/16 |
| CNN | 10 | 267/267 | 74/91 | 6/16 |
| CNN | 6 | 267/267 | 96/114 | 6/16 |

AE sensitivity seeds (both datasets): seed 2022 TR 308/308 (`c=10`, `c=6`), suppression 116/140
and 92/118 (7 admitting settings); seed 2023 TR 313/313, suppression 92/118 and 94/149 (7/8
admitting settings). Two CNN settings per width (one on each testbed; quantile grid, `B=0.1`)
have no feasible threshold for at least one policy and are excluded from admitting-setting
counts. The qualitative finding holds across runs: TR certifies all
initial overlap detections and suppression loses a substantial share of initial detections in
settings admitting additions. Exact counts vary with retraining.

Reference populations supplied with the research record are kept separate in
`results/learned_detectors/learned_detector_reference.csv` (AE 259/259, CNN 278/278,
combined 537/537 TR certified; suppression 134/182 at `c=10`, 164/191 at `c=6`). They come from
a different training run than the primary reproduction above: the two sets of counts describe
different populations (and the reference file reports AE-only and combined rows separately), and
the sensitivity seeds are reported per seed rather than merged into a population.

## Evidence

- `results/learned_detectors/learned_detector_reproduction.csv` (128 per-setting rows).
- `results/learned_detectors/learned_detector_summary.json` (per-run summaries).
- `results/learned_detectors/learned_detector_reference.csv` (supplied reference, 64 rows).
- `tests/regression/verify_learned_detector_aggregates.py` checks aggregates and denominators.

Detector-input realizability is not extended to AE/CNN. Counts are retraining-dependent.
