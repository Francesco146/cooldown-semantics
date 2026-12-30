# Reproduction commands

Three reproduction levels are supported. Verification scripts use exit status `0` (passed),
`1` (discrepancy), `2` (NOT RUN: required external input absent).

## Level 1 — dataset-free verification

From the artifact root, with NumPy installed:

```bash
bash scripts/verify.sh
python scripts/paper_summary.py
python scripts/check_manifest.py   # archive integrity manifest
```

`scripts/verify.sh` runs the synthetic eventizer, alarm-change, metric, calibration-sweep,
TR, coalescing, and baseline-generator tests; the strict-credit regression; the crossed/equal
aggregate and learned-detector aggregate audits; periodic-family validation; the input-contract
check; the synthetic pipeline integration test; and the expected-aggregate regression test. It
prints a summary derived from the reference results. Use `--log-dir <dir>` to retain logs.

Individual checks can be run directly with `PYTHONPATH=src`, for example
`PYTHONPATH=src python tests/unit/test_events.py`.

If the package is installed (`pip install .`), the same entry points are available as
`cooldown-verify` and `cooldown-summary`. Run them from the extracted artifact root, or pass
`--root DIR` / `--results-dir DIR`, or set `COOLDOWN_ARTIFACT_ROOT`; without a locatable
artifact they exit with status `2` and a message. The dataset-free checks need only NumPy:
the PCA-SPE unit test is skipped when the optional scoring extras are not installed.

## Level 2 — computation from authorized frozen score arrays

Required local inputs: the twelve frozen `.npy` arrays in one directory `<arrays-dir>` (names
and SHA-256 in `docs/DATA.md`). The reference metadata is shipped under `results/metadata/`.
Write regenerated outputs under `<work>/results/...`, never into the archived `results/`.

### Calibration

```bash
python experiments/calibration/identify_baseline_policy.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --out <work>/results/calibration/baseline_policy_identification.json

python experiments/calibration/calibrate_suppression_c10.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --baseline-identification <work>/results/calibration/baseline_policy_identification.json   --out-dir <work>/results/calibration

python experiments/calibration/verify_calibration_c10.py   --arrays-dir <arrays-dir> --calibration <work>/results/calibration/c10_suppression_calibration.csv

python experiments/calibration/calibrate_three_policies_c6.py   --arrays-dir <arrays-dir>   --out-dir <work>/results/calibration --c 6 --out-prefix c6

python experiments/calibration/calibrate_three_policies_c6.py   --arrays-dir <arrays-dir>   --out-dir <work>/results/calibration --c 10 --out-prefix c10_common
```

The last command produces the common three-policy calibration at `c=10`
(`c10_common_three_policy_calibration.csv`), the threshold source for every `c=10` script below:
TR, coalescing and suppression each get their independently selected threshold. Its suppression
rows coincide with `c10_suppression_calibration.csv`. The thresholds stored in
`results/metadata/cells.json` and `results/metadata/matching_cell_summary.csv` are frozen
baseline records of the earlier calibration; they are not current threshold inputs.

### Crossed detection

```bash
python experiments/detection/crossed_detection_c10.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --calibration <work>/results/calibration/c10_common_three_policy_calibration.csv   --out-dir <work>/results/detection

python experiments/detection/crossed_detection_c6.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --calibration <work>/results/calibration/c6_three_policy_calibration.csv   --out-dir <work>/results/detection
```

`crossed_detection_c10.py` accepts the optional `--historical-matching-table
results/metadata/matching_cell_summary.csv`, which records agreement with the historical matching
table and the frozen `cells.json` thresholds in the `historical_comparison` block instead of
treating them as workflow references.

Optional native-workload annotation writes separate copies:
`experiments/detection/add_native_workload_metrics.py --arrays-dir <arrays-dir> --crossed-c10 ...
--crossed-c6 ... --census-c10 ... --census-c6 ... --out-dir <work>/results/detection`.

### Masking censuses

```bash
python experiments/masking/census_suppression.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --calibration <work>/results/calibration/c10_suppression_calibration.csv --c 10   --out <work>/results/masking/c10_suppression_census.json

python experiments/masking/verify_suppression_census.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json --c 10   --census <work>/results/masking/c10_suppression_census.json   --out <work>/results/masking/c10_census_verification.json

python experiments/masking/census_suppression.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --calibration <work>/results/calibration/c6_three_policy_calibration.csv --c 6 --policy supp   --out <work>/results/masking/c6_suppression_census.json

python experiments/masking/verify_suppression_census.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json --c 6   --census <work>/results/masking/c6_suppression_census.json   --out <work>/results/masking/c6_census_verification.json

python experiments/masking/census_tr_vulnerability.py   --arrays-dir <arrays-dir> --c 10   --calibration <work>/results/calibration/c10_common_three_policy_calibration.csv --policy tr   --out <work>/results/masking/c10_tr_vulnerability.json

python experiments/masking/census_tr_vulnerability.py   --arrays-dir <arrays-dir> --c 6   --calibration <work>/results/calibration/c6_three_policy_calibration.csv --policy tr   --out <work>/results/masking/c6_tr_vulnerability.json

python experiments/masking/census_coalescing_vulnerability.py   --arrays-dir <arrays-dir> --c6-calibration <work>/results/calibration/c6_three_policy_calibration.csv   --c6-crossed <work>/results/detection/c6_crossed_detection.csv   --c10-crossed <work>/results/detection/c10_crossed_detection.csv   --out-dir <work>/results/masking

python experiments/masking/suppression_vulnerable_alarm.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --census-dir results/masking   --widths 10,6   --out <work>/results/masking/suppression_vulnerable_alarm.json

python experiments/masking/selective_support_vulnerability.py   --out <work>/results/masking/selective_support_vulnerability.json
```

`experiments/masking/verify_suppression_census.py` does not require detailed witness records;
the public snapshot omits them. `experiments/masking/ruleset_census.py` optionally reproduces
the rule-set census from downloaded rule archives. `experiments/masking/suppression_vulnerable_alarm.py`
recomputes the baseline suppression alarms of every vulnerable overlap pair from the frozen
attack arrays and checks that a single alarm overlaps the episode, starting before the labeled
onset (209/209 at `c=10`, 270/270 at `c=6`). `experiments/masking/selective_support_vulnerability.py`
reads only the distributed calibration and suppression-census records and reproduces the
selective-threshold aggregate: nominal support density below 1% gives 153/204 (75.0%) at
`c=10` and 223/301 (74.1%) at `c=6`; the separate attack-side duty-at-most-5% grouping gives
8/30 at `c=10` and 6/35 at `c=6`.

### Retention, low duty, and comparisons

```bash
python experiments/retention/compute_retained_fractions.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --detection-dir <work>/results/detection --out-dir <work>/results/retention

python experiments/retention/validate_retained_fractions.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --crossed-dir <work>/results/detection   --retained-records <work>/results/retention/retained_records.json   --retained-aggregates <work>/results/retention/retained_aggregates.json   --suppression-status <work>/results/retention/suppression_status.json   --out <work>/results/retention/retained_validation.json

python experiments/retention/make_retention_tables.py   --aggregates <work>/results/retention/retained_aggregates.json   --out-dir <work>/results/retention/tables

python experiments/retention/verify_low_duty.py   --arrays-dir <arrays-dir>   --crossed <work>/results/detection/c10_crossed_detection.csv   --suppression-census <work>/results/masking/c10_suppression_census.json   --retained-records <work>/results/retention/retained_records.csv   --retained-aggregates <work>/results/retention/retained_aggregates.json   --out-dir <work>/results/retention/low_duty

python experiments/detection/compare_policies_c10.py   --suppression-census <work>/results/masking/c10_suppression_census.json   --crossed-detection <work>/results/detection/c10_crossed_detection.csv   --strict-flip-classification results/metadata/STRICT_FLIP_CLASSIFICATION.csv   --tr-vulnerability <work>/results/masking/c10_tr_vulnerability.json   --out-dir <work>/results/detection

python experiments/detection/compare_policies_c6.py --c 6   --supp <work>/results/masking/c6_suppression_census.json   --tr <work>/results/masking/c6_tr_vulnerability.json   --out-dir <work>/results/detection

python experiments/masking/reconcile_census_counts.py   --census <work>/results/masking/c10_suppression_census.json   --crossed <work>/results/detection/c10_crossed_detection.csv   --tr-comparison-json <work>/results/detection/c10_tr_comparison.json   --tr-comparison-csv <work>/results/detection/c10_tr_comparison.csv   --out <work>/results/masking/c10_census_reconciliation.json

python experiments/detection/reconcile_strict_matching.py   --results-dir <work>/results/detection --out <work>/results/detection/strict_matching_reconciliation.json

python experiments/detection/verify_crossed_claims.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --detection-dir <work>/results/detection --masking-dir <work>/results/masking   --out <work>/results/validation/dec2026_claims_verification.json
```

`reconcile_census_counts.py` reads `c10_tr_comparison.{csv,json}`, which `compare_policies_c10.py`
writes, so it runs after that command.

Grouped-addition and stability counterexample validation (synthetic finite domains only):

```bash
python experiments/retention/validate_grouped_addition_bounds.py --out <work>/results/retention/grouped_validation.json
python experiments/retention/verify_stability_counterexamples.py --out <work>/results/retention/assumption_counterexamples.json
```

### Cooldown sensitivity

```bash
python experiments/sensitivity/cooldown_sweep.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --out-dir <work>/results/sensitivity --reuse-calibration   --calibration-file results/sensitivity/sweep_calibration.json --workers 8

python experiments/sensitivity/verify_sweep.py   --arrays-dir <arrays-dir>   --sweep-json <work>/results/sensitivity/sweep_results.json   --sweep-csv <work>/results/sensitivity/sweep_results.csv   --out <work>/results/sensitivity/sweep_verification.json

python experiments/sensitivity/sweep_tr_certificate.py   --arrays-dir <arrays-dir> --cells results/metadata/cells.json   --sweep-calibration results/sensitivity/sweep_calibration.json   --widths 11,12,15 --out <work>/results/sensitivity/sweep_tr_certificate.json

python experiments/sensitivity/validate_periodic_tr.py   --out <work>/results/validation/periodic_tr_validation.json
```

`sweep_tr_certificate.py` applies the full Corollary 2 criterion at TR's selected thresholds
in the sweep: condition (a) a masking-immune suffix position, or condition (b) a position of a
stage interval together with the `c` score positions before it. It prints the certified overlap
detections per width (`c = 11`: 606/606, `c = 12`: 606/606, `c = 15`: 609/609) and records the
suffix-only certificate separately (`c = 11`: 605/606, `c = 12`: 601/606, `c = 15`: 595/609);
it also runs the `c = 10, 6` control, which reproduces 606/606 certified pairs at both widths.
Condition (b) certifies overlap retention only and does not add positions to the guaranteed
native fraction. `verify_sweep_tr_certificate.py` recomputes the recorded certificate counts
from the same sweep calibration, cells, and frozen arrays:

```bash
python experiments/sensitivity/verify_sweep_tr_certificate.py   --arrays-dir <arrays-dir> --certificate results/sensitivity/sweep_tr_certificate.json
```

### Detector-input realizability — see Level 3

Every realizability command except `nominal_domain_checks.py` reads the four raw iTrust
records (`--data-dir <itrust-data-dir>`), so this group is documented under Level 3.
`experiments/realizability/nominal_domain_checks.py --arrays-dir <arrays-dir> --out
<work>/results/realizability/section62_verification.json` needs only the frozen arrays.

## Level 3 — full reproduction from authorized source datasets

### 1. Obtain and verify the four official iTrust records

Obtain the records through the official iTrust/SUTD process and compare the SHA-256 digests
with `docs/DATA.md` and `configs/datasets/required_inputs.json`. Place them in
`<itrust-data-dir>` with the expected filenames. The generator refuses mismatched inputs
(exit `2`).

### 2. Regenerate the twelve baseline score arrays

```bash
pip install -e ".[scoring]"
mkdir -p <local-frozen>/arrays
python scripts/generate_scores.py   --input-dir <itrust-data-dir> --output-dir <local-frozen>/arrays   --contract configs/datasets/expected_empirical_artifacts.json   --swat-config configs/datasets/swat_config_frozen_v7.json   --wadi-config configs/datasets/wadi_config_frozen_v1_1.json
```

Exit statuses: `0` all arrays verified exact; `2` blocked preflight (missing/mismatched source);
`3` structural only (all signatures match, not all bitwise identical); `4` failed signature
validation. The generator writes its report beside the arrays.

**Bitwise versus scientific agreement.** On the recorded reference reproduction
(numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, macOS arm64), all eight max-z arrays matched
bit-for-bit except SWaT attack pointwise (relative difference 6e-18), and the four PCA-SPE
arrays matched within relative 3.4e-13. On another numeric platform PCA-SPE arrays can differ
at machine precision and the generator reports `structural_only` (exit 3). Compare the
regenerated arrays with retained ones using
`src/cooldown_semantics/detectors/array_comparison.py` when available, then run the frozen-input workflow and compare thresholds, counts, and
retention fractions with the archived reference results. A machine-precision difference that
leaves these aggregates unchanged is scientific agreement, not failure; a larger discrepancy or
changed counts requires investigation before any conclusion. Never weaken the generator gate or
overwrite the archived `results/`.

Place any additional frozen metadata (none beyond `results/metadata/`) with the arrays as expected
by the scripts: `--arrays-dir` is the only required local input for Level 2. The realizability
group moved here from Level 2 because it also reads the raw records:

```bash
python reference/fdi_check.py   --generator src/cooldown_semantics/detectors/baseline_scores.py   --configs-dir configs/datasets --data-dir <itrust-data-dir>   --results-dir results/detection   --out <work>/results/realizability/fdi_results.json

python experiments/realizability/verify_realizability_extended.py   --generator src/cooldown_semantics/detectors/baseline_scores.py   --configs-dir configs/datasets --data-dir <itrust-data-dir>   --results-dir results/detection --frozen-dir <arrays-dir>   --out <work>/results/realizability/fdi_results_extended.json

python experiments/realizability/verify_support_equality.py   --data-dir <itrust-data-dir> --frozen-dir <arrays-dir>   --out <work>/results/realizability/support_equality_verified.json

python experiments/realizability/nominal_domain_checks.py   --arrays-dir <arrays-dir> --out <work>/results/realizability/section62_verification.json

python experiments/realizability/nominal_variability_characterization.py   --data-dir <itrust-data-dir>   --fdi-results <work>/results/realizability/fdi_results_extended.json   --out <work>/results/realizability/nominal_and_pca.json
```

Only `nominal_domain_checks.py` runs without the raw records.

### 3. Learned-detector stage (separate environment)

The learned-detector stage does not use or replace the frozen baseline-detector score arrays.
The upstream Fung et al. implementation (MIT licence, commit
`30d4439b1716596564df27d8045e97e25d38cbd6`) is not redistributed. Use a separate Python 3.13
environment and create directories explicitly:

```bash
python3.13 -m venv .venv-learned
.venv-learned/bin/python -m pip install -r experiments/learned_detectors/requirements-learned.txt
git clone https://github.com/pwwl/ics-anomaly-detection.git <fung-repo>
git -C <fung-repo> checkout 30d4439b1716596564df27d8045e97e25d38cbd6
mkdir -p <data-npz-dir> <scores-dir> <work>/results/learned_detectors

.venv-learned/bin/python experiments/learned_detectors/prepare_data.py   --data-dir <itrust-data-dir> --out-dir <data-npz-dir>
.venv-learned/bin/python experiments/learned_detectors/train_detectors.py   <fung-repo> <data-npz-dir>/swat.npz <scores-dir>/swat_AE_2021.npz AE 2021
# ... repeat for wadi/AE/2021, swat/CNN/2021, wadi/CNN/2021 and AE seeds 2022/2023
.venv-learned/bin/python experiments/learned_detectors/evaluate_all.py   --scores-dir <scores-dir> --cells results/metadata/cells.json   --out-csv <work>/results/learned_detectors/learned_detector_reproduction.csv   --out-summary <work>/results/learned_detectors/learned_detector_summary.json
```

The recorded environment and the single logged deviation (20-epoch CNN cap) are in
`docs/LEARNED_DETECTORS.md`. Retrained counts vary; compare qualitative populations and the
archived reference CSV.

## Reproduction status

- Dataset-free workflow: tested on a clean extraction of the release candidate.
- Frozen-array workflow: components were verified against authorized local frozen arrays
  during preparation; not every expensive census was recomputed for this release. The
  archived reference results remain immutable.
- Full raw-record chain: not performed end to end for this release. The generator contract,
  frozen-input layout, and stage interfaces were tested separately (including a synthetic
  pipeline integration test).
