# Research artifact for reviewer: alarm-cooldown policies in ICS anomaly detection

Artifact for a theoretical and empirical study of the cooldown step of an alarm eventizer in ICS
anomaly detection.

## Scientific objective

The study concerns how the cooldown step of an alarm eventizer — dilation `d`, gap merge `g`,
minimum length `m`, cooldown `c` — disposes of a stage interval whose gap from the last emitted
alarm is at most `c`: **coalescing**, **truncate-and-resume (TR)**, or **whole-event
suppression**. It characterizes
exact agreement and stability boundaries, sharp masking bounds, grouped-addition bounds and an
arbitrary-addition retention certificate for TR, threshold-selection fragility, and measurements
on SWaT and WADI score streams, including learned detectors and detector-input realizability.

This repository provides the scientific implementation, frozen configurations, immutable
reference results, independent validation implementations, synthetic tests, and reproduction
commands for the reported claims.

## Installation

Baseline functionality requires Python 3.11+ and NumPy only (`pyproject.toml`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The score generator additionally needs `pandas`, `scikit-learn`, and `openpyxl`
(`pip install -e ".[scoring]"`); without them the package still imports and the dataset-free
checks still pass, while the score-generation routines raise a message naming the extra and the
PCA-SPE unit test is skipped. The learned-detector stage uses a separate pinned environment
in `experiments/learned_detectors/requirements-learned.txt` (Python 3.13, TensorFlow); see
`docs/LEARNED_DETECTORS.md`. Tested environments are recorded in `docs/ENVIRONMENT.md`.

Installation provides three console scripts: `cooldown-verify` (dataset-free verification),
`cooldown-summary` (summary derived from the reference results) and `cooldown-generate-scores`
(score generation). They locate the artifact through `--root` / `--results-dir`, the
`COOLDOWN_ARTIFACT_ROOT` environment variable, or the current directory when it is an extracted
artifact root; they exit with status `2` and a message when the artifact root cannot be found.

## Quick verification (no datasets)

From the extracted artifact root:

```bash
bash scripts/verify.sh
# or, after installation:
cooldown-verify --root .
```

The script runs synthetic kernel and metric suites, independent-oracle checks, aggregate audits
of the distributed evidence, a synthetic pipeline test, and the expected-aggregate regression
check. It prints `PASS` / `FAIL` / `NOT RUN` per check and a summary derived from the reference
results (main-paper Tables 1–3 inputs, retention, learned detectors, cooldown sensitivity, and
realizability). Exit status: `0` all checks passed, `1` a discrepancy, `2` a check could not run.
`--log-dir <dir>` retains per-check logs. No iTrust data, score arrays, TensorFlow, or trained
weights are needed. The archive also ships `MANIFEST.sha256`; verify it with
`python scripts/check_manifest.py` (from the extracted root).

Measured runtime: about 15 seconds on macOS 15.8.3 arm64 with Python 3.15.2 and NumPy 2.5.5
(single process). A machine without NumPy exits with status `2` and a clear message.

## Three reproduction levels

1. **Dataset-free verification and aggregate reconstruction.** `bash scripts/verify.sh` and
   `python scripts/paper_summary.py`; commands and checked files are in `docs/REPRODUCE.md`.
2. **Computational verification with authorized frozen score arrays.** Provide the twelve
   `.npy` arrays and run the calibration, crossed-detection, census, retention and comparison
   scripts listed in `docs/REPRODUCE.md`, Workflow 2. Regenerated outputs are written outside
   the archived reference results. The realizability group needs the raw records as well and
   is documented under Level 3.
3. **Full reproduction from authorized source datasets.** Obtain the four official iTrust
   records, verify their SHA-256 digests, regenerate the score arrays, run Workflow 2 and the
   detector-input realizability commands; the learned-detector stage is separate. See
   `docs/REPRODUCE.md`, Workflow 3. The complete
   raw-record-to-results chain has not been executed in a single end-to-end pass for this
   release; components were validated separately, as stated there.

## Result-to-evidence mapping

| Reported result | Expected evidence | Where to verify |
|---|---|---|
| Eventizer and cooldown semantics; Figure 1 | Exact synthetic event lists, alarm-change algebra, metric oracle agreement | `bash scripts/verify.sh` (synthetic checks); `docs/METHODOLOGY.md` |
| Theorems, propositions, corollaries | Agreement over documented finite domains; explicit counterexamples; periodic family | `tests/unit/`, `experiments/retention/validate_grouped_addition_bounds.py`, `experiments/sensitivity/validate_periodic_tr.py`, `results/validation/periodic_tr_validation.json` |
| Table 1 — threshold selection order | Order of independently selected thresholds per width | `python scripts/paper_summary.py`; recompute via `experiments/calibration/` (`docs/REPRODUCE.md` Workflow 2) |
| Table 2 — detection at selected thresholds | Detected episode–setting pairs at each policy's selected threshold (overlap and strict); crossed-threshold counts are also recomputed | Summary; `results/detection/`; recompute via `experiments/detection/crossed_detection_c10.py` and `experiments/detection/crossed_detection_c6.py` |
| Table 3 — suppression vulnerability | Vulnerable/detected episode-setting pairs in settings admitting additions; in the 17 SWaT settings where suppression's attack-stream support density is at most 3.4% (7 at `c=10`, 10 at `c=6`): 8/30 at `c=10` and 12/49 at `c=6`; at thresholds met by fewer than 1% of nominal scores (nominal support density below 1%; 20 settings at `c=10`, 28 at `c=6`): 153/204 (75.0%) at `c=10` and 223/301 (74.1%) at `c=6`; separate attack-side duty at most 5%: 8/30 and 6/35 | Summary; `results/masking/`, `results/masking/selective_support_vulnerability.json`; `results/masking/c10_suppression_census.json`, `results/masking/c6_suppression_census.json`; recompute via `experiments/masking/census_suppression.py`, `experiments/masking/verify_suppression_census.py`, `experiments/masking/selective_support_vulnerability.py` |
| Alarm masking and TR retention | 606/606 TR pairs certified; `c=10` mean guaranteed native fraction 94.6% (complete native retention 440/606); at `c=10`, 517 pairs occur at attack-side duty above 50% and 89 pairs come from 16 SWaT settings with attack-stream support density at most 3.4% (89/89 certified, mean guaranteed native fraction 82.7%, complete native retention for 23); narrower attack-side duty at most 5% subset (14 settings): 61/61 certified, mean 81.7%, complete native retention for 11 | Summary; `results/retention/`, `results/detection/c10_crossed_detection.csv` (`attack_support_density`), `results/retention/retained_records.csv`; recompute via `experiments/retention/compute_retained_fractions.py`, `experiments/retention/verify_low_duty.py`, `experiments/retention/validate_retained_fractions.py` |
| Equal-selected-threshold comparisons | 120/159 (`c=10`) and 198/279 (`c=6`) suppression-vulnerable; TR/coalescing zero | Summary; recompute via `experiments/detection/verify_crossed_claims.py` |
| Detector-input realizability | 192 policy–setting configurations, 166 admitting additions, 27,652,384 admissible = realizable | Summary; `results/realizability/`; `experiments/realizability/verify_realizability_extended.py` (Level 3: needs the raw records) |
| Learned detectors | Primary population per width: 16 AE and 16 CNN settings, 30 feasible for all three policies; TR certifies all 542 initial overlap-detected episode–setting pairs; suppression loses detections in the settings admitting additions (148/180 at `c=10`, 199/233 at `c=6`); AE sensitivity seeds | Summary; `results/learned_detectors/`; `experiments/learned_detectors/`; `docs/LEARNED_DETECTORS.md` |
| Cooldown sensitivity | Per-width TR and suppression maxima and selection differences; expanded Corollary 2 sweep certificate certifies all initial TR overlap detections at `c=11,12,15` (606/606, 606/606, 609/609; suffix-only 605/606, 601/606, 595/609) | Summary; `results/sensitivity/`, `results/sensitivity/sweep_tr_certificate.json`; `experiments/sensitivity/cooldown_sweep.py`, `experiments/sensitivity/sweep_tr_certificate.py` |

Table numbers above follow the main paper. Additional result records are documented in
`docs/RESULTS.md`.

## Data availability and distributed evidence

The SWaT and WADI datasets are provided by iTrust, Centre for Research in Cyber Security,
Singapore University of Technology and Design, under separate terms of use. Neither the
original datasets nor the derived score arrays are distributed with this artifact, and the MIT
software license does not grant any rights over the iTrust datasets. Researchers must obtain
the datasets directly from iTrust and follow its terms of use, which require attributing
iTrust and SUTD in publications, informing iTrust of publications, not sharing the datasets
with others, and directing others to the official request procedure:
https://www.sutd.edu.sg/itrust/request-for-datasets/

The twelve derived baseline-detector score arrays (pointwise max-z, windowed max-z, PCA-SPE),
the separate learned AE/CNN score arrays, raw sensor records, trained weights, and
channel-level replacement values are likewise not included. Required input files and SHA-256 digests are in `docs/DATA.md` and
`configs/datasets/required_inputs.json`; the artifact provides preprocessing, scoring,
evaluation, and verification code to reproduce the experiments using authorized local copies
of the datasets.

The distributed reference evidence is derived: thresholds, aggregate and per-setting counts,
episode identifiers and boundaries, per-pair retention records, and baseline metadata. The
masking-census records omit witness positions and before/after alarm interval lists; the
cooldown-sweep records retain only the attaining addition index, its loss counts and the
affected episode identifier. Raw records, score arrays and weights are not included.
Authorized data holders can regenerate the omitted witness detail with
`experiments/masking/census_suppression.py`. See `docs/DATA.md` and `docs/PROVENANCE.md` for the
redistribution position.

The WADI nominal record used in all WADI streams is `WADI_14days.csv`, the 1,209,601-sample
14-day record (130 columns, 1 s interpolation; size and SHA-256 in `docs/DATA.md`). Shorter
WADI files circulate under similar names, so verify the digest, the row count (1,209,601 data
rows) and the header row before using a local copy.

## Documentation

- `docs/REPRODUCE.md` — exact commands for all three workflows.
- `docs/DATA.md` — datasets, digests, local inputs, redistributed and omitted records.
- `docs/METHODOLOGY.md` — scientific definitions, implementations, and module map.
- `docs/RESULTS.md` — result-to-evidence mapping and authoritative result locations.
- `docs/VALIDATION.md` — independent checks, finite validation domains, verification scope.
- `docs/ENVIRONMENT.md` — tested environments, dependencies, and resource estimates.
- `docs/PROVENANCE.md` — source versions, attribution, numerical and publication provenance.
- `docs/LEARNED_DETECTORS.md` — learned-detector protocol, deviation, commands, results.
- `docs/REALIZABILITY.md` — detector-input realizability method, results, scope.
- `reference/ATTRIBUTION.md` — attribution and licence notes.

## License

The original software and documentation are distributed under the MIT License (`LICENSE`).
Third-party software remains subject to its respective licenses, as documented in
`reference/ATTRIBUTION.md`; the iTrust datasets are subject to their own terms of use and are
not covered by this license (`docs/DATA.md`).

## Limitations

- Results concern the thresholded-output interface. Detector-input realizability addresses
  one-channel reachability at the detector input, not physical plausibility, process
  consistency, undetectability, or operational impact.
- Empirical masking censuses enumerate single additions only. The TR retention certificate and
  grouped-addition bounds cover arbitrary and grouped additions; no retention certificate is
  established for suppression.
- Six streams, 48 settings per width, fixed `(d, g, m) = (2, 5, 2)`, `mu = 1`, duty cap `0.25`,
  budgets `{0.1, 0.2, 0.5, 1.0}`. Proportions describe these cohorts, not deployment prevalence.
- The cooldown sweep is exploratory: subsampled domains, seven widths, no bound claimed outside
  the stable regime.
- Regenerated PCA-SPE arrays may differ at machine precision; `docs/REPRODUCE.md` explains
  bitwise versus scientific agreement.
- Learned-detector counts vary with retraining; the qualitative result is stable. Realizability
  is not extended to AE/CNN, and the complete raw-record pipeline was not executed end to end.
