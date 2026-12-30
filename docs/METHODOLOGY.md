# Methodology and implementation

## Eventizer and cooldown policies

Positions are 0-indexed; intervals are inclusive `[a, b]`; a gap counts positions strictly
between intervals. The stage construction `S_{d,g,m}(X)` extracts maximal positive runs of the
thresholded support `X = {t : score_t >= threshold}`, extends each run by `d` on both sides
(clipped to the horizon), merges gaps of at most `g`, and removes intervals shorter than `m`.

Cooldown policies apply to stage intervals with cooldown width `c`:

- **coalescing**: extend the previous alarm when the gap is at most `c`;
- **whole-event suppression**: emit the first interval; discard a later interval when its gap
  from the last emitted alarm is at most `c` (a discarded interval does not move the anchor);
- **truncate-and-resume (TR)**: emit the suffix starting at `anchor + c + 1` when non-empty, with
  post-clip minimum suffix length `mu` (main experiments use `mu = 1`).

Main parameters: `(d, g, m) = (2, 5, 2)`, `c = 10` primary, `c = 6` smallest width at
which the policies can differ, duty cap `0.25`,
event budgets `{0.1, 0.2, 0.5, 1.0}` events/hour, six streams = SWaT/WADI ×
{pointwise max-z, windowed max-z (w=64, s=8), PCA-SPE} × two candidate domains (exhaustive
attainable thresholds and the 5,000-quantile published grid). Calibration selects the lowest
feasible candidate in ascending threshold order; feasibility is not assumed monotone.

## Score construction

Pointwise max-z is the maximum over channels of `|x - median_fit| / (1.4826 * MAD_fit + 1e-8)`.
Windowed max-z takes the maximum over 64 native samples at stride 8, assigned to window ends.
PCA-SPE standardises readings with fit means/standard deviations, retains at least 95% of fit
variance (`svd_solver="full"`), and scores each sample by squared prediction error. SWaT uses 25
continuous sensors; WADI retains 39 of 44 process-value channels with fit robust scale above
`1e-8`. SWaT/WADI partitions and preprocessing follow `configs/datasets/*_config_frozen_*.json`.

## Metrics and episode matching

Nominal metrics use score positions for duty and native-sample conversion
`[stride*a, stride*b + width - 1]` clipped to `T_native`, one interval per emitted score-index
event (never merged before matching). Episodes are maximal runs of attack labels (SWaT 35, WADI
14). Matching rules:

- **overlap**: some native alarm overlaps the episode;
- **strict post-onset**: some alarm starts at or after the episode onset and overlaps it;
- **near-onset**: some alarm overlaps the episode extended backward by `30` s.

Coverage loss is always differenced in the target space: score-index coverage for thresholds,
native coverage by expanding events. Attack-side duty is native alarm samples over native attack
partition length. All units are named explicitly (`score_index` vs `native`).

## Masking and retention

Single-addition censuses enumerate every admissible position outside the support and compute the
perturbed stage and emitted alarms. The reference implementation recomputes from scratch; the
production kernels use exact locality/resynchronisation and are validated against the reference
and independent oracles. TR retention is certified by masking-immune suffixes
`[a(I) + lambda, b(I)]`, `lambda = max(0, c - g - 1)`, which survive arbitrary additions at a
fixed threshold; an episode intersecting such a position retains overlap detection under
arbitrary additions. Corollary 2 also certifies overlap retention when an episode contains a
position of an original stage interval together with the `c` score positions before it; the
expanded certificate is the OR of both conditions, reported separately from the suffix-only
certificate in `results/sensitivity/sweep_tr_certificate.json`. The preceding-position
condition certifies binary overlap retention only and does not add positions to the guaranteed
native fraction. Native retained fractions compare guaranteed native coverage with baseline
native coverage per pair. Suppression at `c > g` has no established non-vacuous
arbitrary-addition coverage certificate and is reported by vacuity split without a retained
fraction. Grouped-addition bounds state that for a regular eventizer in the stable TR regime an
addition group inside one stage interval loses at most `lambda` positions, and a composition over
`k_min` blocks of length `L` loses at most `k_min * lambda`; explicit counterexamples verify
stability necessity.

## Detector-input realizability

For pointwise max-z and PCA-SPE, the check evaluates whether every admissible addition can be
reached by changing one input channel at one sample to a value within its fit-and-calibration
range. Pointwise reach is the maximum standardized deviation; PCA-SPE is convex in one
coordinate so both range endpoints suffice. Windowed streams and multiple simultaneous additions
are excluded.

## Learned detectors

An autoencoder (`AEED`, nH=5, cf=2.5) and a CNN (`ConvNN`, units=32, history=200, layers=8,
kernel=3) from Fung et al. (ESORICS 2022) are trained on the same fit segment as the linear
streams, scored by mean squared error per native sample, and evaluated with the same eventizer
and budgets. See `docs/LEARNED_DETECTORS.md`.

## Module map

| responsibility | implementation |
|---|---|
| eventizer and policies | `src/cooldown_semantics/eventizer/stage.py` |
| stage-locality and exact reference routines | `src/cooldown_semantics/eventizer/census_kernel.py` |
| suppression reference/fast census, TR, coalescing | `src/cooldown_semantics/eventizer/suppression_reference.py`, `suppression_fast.py`, `tr_census.py`, `coal_census.py` |
| candidate domains, sweep, selection | `src/cooldown_semantics/calibration/selection.py`, `sweep.py` |
| nominal/attack metrics, native coverage, episode matching | `src/cooldown_semantics/evaluation/harness_metrics.py`, `coverage.py` |
| baseline score generation and array comparison | `src/cooldown_semantics/detectors/baseline_scores.py`, `array_comparison.py` |
| learned-detector masking kernel | `src/cooldown_semantics/detectors/learned_masking.py` + `.c` |
| retention certificates and summaries | `src/cooldown_semantics/robustness/retention.py` |
| file/frozen-input helpers | `src/cooldown_semantics/io/` |
| independent reference oracles | `reference/independent_eventizer/` (`theory_checks.py`, `common.py`, `mask_reference.py`) |
| experiment orchestration | `experiments/{calibration,detection,masking,retention,realizability,learned_detectors,sensitivity}/` |
