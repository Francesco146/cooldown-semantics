# Results, paper evidence, and reference outputs

## Authoritative result locations

| topic | directory |
|---|---|
| calibration (selected thresholds, feasibility evidence) | `results/calibration/` |
| detection (crossed-threshold tables, comparisons, workload annotation) | `results/detection/` |
| masking (suppression, TR and coalescing censuses; verification) | `results/masking/` |
| retention (per-pair fractions, aggregates, low duty, grouped bounds) | `results/retention/` |
| realizability (192-setting run, support equality, variability) | `results/realizability/` |
| learned detectors (primary/sensitivity CSV and summary) | `results/learned_detectors/` |
| sensitivity (sweep and verification) | `results/sensitivity/` |
| validation aggregates | `results/validation/` |
| derived metadata (cells, matching table, strict-flip classification) | `results/metadata/` |

## Supplementary reference records

These records support the tables above and are not read by `scripts/paper_summary.py`:

- `results/calibration/c10_common_three_policy_calibration.{csv,json}` — common three-policy
  calibration at `c=10`: selected index, threshold, event count, nominal duty, support
  density, feasibility and the infeasibility prefix of each candidate domain.
- `results/calibration/c10_calibration_before_after.csv` — old versus recomputed selected
  thresholds, exact-equality flags, selected indices and nominal-support changes.
- `results/calibration/c10_recalibration_comparison.json` — support-change counts by policy
  after the common recalibration, with the suppression-invariance and non-PCA
  TR/coalescing-invariance statements.
- `results/calibration/c10_threshold_map.json` — map from the common calibration to the
  previous crossed record: changed records, attack/nominal support changes, invariance note.
- `results/calibration/c10_tr_calibration.{csv,json}` — historical TR-only calibration at `c=10`
  whose thresholds match the frozen `cells.json`; the current `c=10` workflow takes its TR
  thresholds from the common three-policy calibration instead.
- `results/calibration/c6_three_policy_calibration.json` — JSON companion of the `c=6`
  calibration CSV: protocol parameters, settings and per-setting records.
- `results/detection/c6_tr_comparison.{csv,json}` — `c=6` TR versus suppression comparison:
  per-setting strata, thresholds, detected and vulnerable counts, totals and stratified
  aggregates.
- `results/masking/c10_coal_vulnerability.json`, `results/masking/c6_coal_vulnerability.json`
  — coalescing single-addition vulnerability census per setting at each cooldown.
- `results/masking/c10_vulnerability_invariance.json` — invariance checks of the attack-side
  censuses across the common recalibration (counts of mismatches and split groups).
- `results/masking/ruleset_census_summary.json` — aggregate census of public Suricata/ET and
  Wazuh rule sets (throttling directives, counts, digests of the source archives); reproduced
  by `experiments/masking/ruleset_census.py` from the downloaded rule archives.
- `results/masking/suppression_vulnerable_alarm.json` — alarm structure of the suppression-
  vulnerable overlap episode–setting pairs (209 at `c = 10`, 270 at `c = 6`): exactly one
  alarm overlaps the episode, starting before the labeled onset, for every pair (0 exceptions).
- `results/masking/selective_support_vulnerability.json` — suppression overlap vulnerability
  at thresholds with nominal support density below 1%: 20 settings at `c = 10` and 28 at
  `c = 6`; vulnerable/initially overlap-detected pairs are 153/204 (75.0%) and 223/301
  (74.1%). The separate attack-side duty-at-most-5% grouping gives 8/30 and 6/35; reproduced
  by `experiments/masking/selective_support_vulnerability.py` from the calibration and
  suppression-census records.
- `results/sensitivity/sweep_tr_certificate.json` — overlap detections certified by the
  expanded Corollary 2 criterion (masking-immune suffix or preceding-`c`-position condition)
  at TR's selected sweep thresholds (`c = 11`: 606/606, `c = 12`: 606/606, `c = 15`:
  609/609), with the suffix-only certificate reported separately under `suffix_only`
  (`c = 11`: 605/606, `c = 12`: 601/606, `c = 15`: 595/609) and the `c = 10, 6` control
  values (606/606 each).

## Deriving the paper summary

The summary is an aggregation of the archived reference evidence, not a re-execution of the
experiments; `docs/REPRODUCE.md` gives the commands that recompute the underlying records.

`python scripts/paper_summary.py` derives from the files above the values it reports: Table 1
threshold order, Table 2 detected pairs at selected thresholds, Table 3 suppression
vulnerability, crossed and equal-selected-threshold comparisons, TR/coalescing retained
fractions, the attack-side duty at most 5% low-duty record, learned-detector
primary/sensitivity populations, cooldown sensitivity maxima, and realizability aggregates.
The attack-stream support-density groupings and the selective-threshold counts are derived
from the frozen records: `results/detection/c10_crossed_detection.csv`
(`attack_support_density`), `results/retention/retained_records.csv`, and the suppression
census records (`support_density`, `baseline_duty_native`). The selective-threshold aggregate
is `results/masking/selective_support_vulnerability.json`, reproduced by
`experiments/masking/selective_support_vulnerability.py`; the sweep certificate
(`results/sensitivity/sweep_tr_certificate.json`) is regenerated from the sweep calibration
and frozen arrays by `experiments/sensitivity/sweep_tr_certificate.py`.
Expected values used only for regression are stored separately in
`tests/regression/expected_aggregates.json`.

## Key reported quantities (derived from the reference evidence)

Terminology: `attack-stream support density` is the fraction of attacked-stream scores meeting
the threshold (`attack_support_density` in `results/detection/`; `support_density` in the
suppression census); `nominal support density` is the fraction of nominal calibration scores
meeting the selected threshold (`support_density` in the calibration records); `attack-side
duty` is the fraction of native samples in the attacked stream covered by at least one
expanded alarm (`attack_duty_native` / `baseline_duty_native`).
`Complete native retention` means all originally covered native episode samples are guaranteed
to remain covered; the `guaranteed native fraction` of a pair is the share of its originally
covered native samples that masking-immune suffixes keep covered, counting each sample once
(the reported mean averages this per-pair fraction). The expanded Corollary 2 certificate also
certifies overlap retention through the preceding-`c`-position condition, which does not add
positions to the guaranteed native fraction. The nominal-support-density,
attack-stream-support-density and attack-side-duty groupings are distinct and are not
interchangeable.

- Table 1 order (`c=10`): TR vs coalescing 2/32/14, suppression vs TR 30/18/0, suppression vs
  coalescing 24/22/2; `c=6`: 2/39/7, 20/28/0, 16/32/0 (lower/equal/higher).
- Table 2 detected pairs (overlap and strict; the artifact summary also reports near-onset):
  `c=10` TR 606/156 (near-onset 606), coalescing 611/142 (611), suppression 850/73 (850);
  `c=6` TR 606/156 (606), coalescing 611/155 (611), suppression 779/99 (780). Suppression
  misses 114/606 at TR thresholds (`c=10`) and 44/606 (`c=6`).
- Table 3 suppression vulnerability in settings admitting additions: `c=10` 27 settings,
  overlap 209/283 (73.9%), strict 10/73 (13.7%), near-onset 204/283 (72.1%); `c=6` 34 settings,
  270/373 (72.4%), 6/99 (6.1%), 263/374 (70.3%). Across both widths, suppression's attack-stream
  support density is at most 3.4% in 17 SWaT settings (7 at `c=10`, 10 at `c=6`); in these 17,
  8/30 initially overlap-detected pairs at `c=10` and 12/49 at `c=6` (from 3 and 6 distinct
  episodes) are vulnerable. Restricting attack-side duty to at most 5% gives 8/30 and 6/35,
  respectively. At thresholds met by fewer than 1% of nominal scores (nominal support density
  below 1%; 20 settings at `c=10`, 28 at `c=6`), the vulnerable overlap share is 153/204
  (75.0%) at `c=10` and 223/301 (74.1%) at `c=6`
  (`results/masking/selective_support_vulnerability.json`). Source:
  `results/masking/c10_suppression_census.json`,
  `results/masking/c6_suppression_census.json` (`support_density`, `baseline_duty_native`),
  `results/detection/c10_crossed_detection.csv`, `results/detection/c6_crossed_detection.csv`.
- Equal-selected-threshold comparisons: 18 settings / 159 overlap detections / suppression
  vulnerable 120 / TR 0 at `c=10`; 28 / 279 / 198 / 0 at `c=6`.
- TR retention: 606/606 certified pairs at both widths; `c=10` complete native retention
  440/606 (72.6%), mean guaranteed native fraction 94.6%; `c=6` complete 606/606. At `c=10`,
  517 pairs occur at attack-side duty above 50% and the other 89 come from 16 SWaT settings
  with attack-stream support density at most 3.4%: 89/89 certified, mean guaranteed native
  fraction 82.7%, complete native retention for 23. The narrower attack-side duty at most 5%
  grouping (14 settings; `results/retention/low_duty_results.json`) is 61/61 certified, mean
  81.7%, complete native retention for 11. Coalescing complete 611/611 at both widths.
  Suppression initial detections in settings admitting additions: 283 perturbable / 567 vacuous
  at `c=10`, and 373 perturbable / 406 vacuous at `c=6`.
- Learned detectors (primary seed 2021, both datasets): TR certified 275/275 (AE) and 267/267
  (CNN), i.e. 542/542 at each cooldown width; suppression vulnerable/detected at `c=10` 74/89 (AE), 74/91 (CNN); at `c=6` 103/119,
  96/114. AE sensitivity seeds 2022/2023 reproduce the population qualitatively.
- Cooldown sensitivity: TR maxima `0, 0, 2, 4, 5, 11, 23` at `c = 5, 6, 8, 10, 11, 12, 15`;
  suppression maxima are thousands to hundreds of thousands of positions (see `results/sensitivity/`).
  At TR's selected sweep thresholds the expanded Corollary 2 certificate covers all initial
  TR overlap detections: 606/606 at `c = 11`, 606/606 at `c = 12` and 609/609 at `c = 15`;
  the suffix-only condition covers 605/606, 601/606 and 595/609 respectively
  (`results/sensitivity/sweep_tr_certificate.json`). The expanded certificate certifies
  overlap retention only and does not change the guaranteed native fractions above.
- Detector-input realizability: 192 settings in 24 groups, 166 admitting additions, 26
  full-support, 27,652,384 admissible = realizable, exact support equality, bitwise-identical
  rebuilt attack arrays.

The structured values are produced by `cooldown_semantics.summary.derive`; the regression test
checks them against the stored expected aggregates.

## Supported claims and scope

The artifact supports the theoretical statements (agreement, stability, sharp masking bounds,
grouped additions, TR retention certificate, threshold-selection fragility), the finite
validation domains and explicit witnesses, and the empirical results above. It does not claim:
suppression retention, extrapolation from single additions to arbitrary additions empirically,
prevalence of vulnerable settings over deployments, a policy ranking from strict matching
counts, unboundedness from the finite sweep, realizability for windowed/learned detectors or
multiple additions, or any operational security consequence.
