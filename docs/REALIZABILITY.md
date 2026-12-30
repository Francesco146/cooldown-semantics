# Detector-input realizability

## Question and method

For pointwise max-z and PCA-SPE streams, every single addition at the selected thresholds is
tested for reachability by changing one input channel at one sample to a value within its
fit-and-calibration range. For max-z, the maximum reachable standardized deviation is compared
with the threshold; for PCA-SPE the squared prediction error is convex in one coordinate, so
both range endpoints suffice. Windowed max-z is excluded because one native sample enters up to
eight windows and can produce several additions.

## Authoritative population and results

- SWaT and WADI; pointwise max-z and PCA-SPE; TR, coalescing and suppression; `c=6` and
  `c=10`; both candidate domains; all four budgets.
- **192 settings in 24 groups**; 166 settings admit at least one addition; 26 are full-support
  settings admitting none and are not evidence of realizability.
- **27,652,384 admissible and 27,652,384 realizable** addition-configuration pairs.
- Exact support equality at all 192 settings (0 position mismatches), and the independently
  rebuilt attack arrays are bitwise identical to the frozen arrays.
- On pointwise max-z, nonvacuous SWaT/WADI configurations have 2/25 and 1/39 qualifying
  channels; the 20/25 and 39/39 counts occur only in the 6 and 4 full-support configurations.

The historical narrower 128-setting TR/suppression verification produced 17,124,993 admissible
and 17,124,993 realizable additions with 102 settings nonvacuous and 26 full-support; its
reproduced aggregate matches the supplied reference except two diagnostic
`min_pca_residual_norm_sq` values at machine precision.

## Candidate-domain consistency

The original TR/coalescing PCA-SPE thresholds came from an earlier PCA-SPE array that differs
only at machine precision; candidate grids under the frozen and current NumPy are identical.
All non-PCA streams are unaffected. Ten near-equal threshold pairs occur only on PCA-SPE
published-grid settings, two of which change nominal support by 5 or 6 positions with no attack
support change. See `results/realizability/candidate_domain_comparison.csv`.

## Scope

This is input-channel reachability at the detector input, not physical plausibility, process
consistency, sensor dynamics, or operational undetectability. It excludes windowed streams,
multiple simultaneous additions, untested operating points, and learned detectors. The
pointwise result is supported by a small number of low-variability channels; see
`results/realizability/low_variability_channel_assessment.json`.

## Evidence and reproduction

- `results/realizability/fdi_results_extended.json` (authoritative 192-setting aggregate);
  `fdi_expected_extended.json` (expected fixture); `fdi_expected_128.json` and
  `fdi_reproduced_128.json` (historical 128-setting reference/reproduction).
- `results/realizability/support_equality_verification.json`,
  `section62_verification.json`, `nominal_variability_and_pca_characterization.json`,
  `numerical_comparison.json`, `pointwise_nonvacuous_characterization.json`.
- Commands: `experiments/realizability/verify_realizability_extended.py`,
  `verify_support_equality.py`, `nominal_domain_checks.py`,
  `nominal_variability_characterization.py`; supplied verifier `reference/fdi_check.py`.
