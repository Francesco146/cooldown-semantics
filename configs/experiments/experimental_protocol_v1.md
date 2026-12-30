# Experimental protocol — systematic evaluation of whole-event suppression

This is the frozen record of the experimental protocol under which the reported measurements
were produced. Sections 2–3 fix the inputs, candidate domains, budgets, parameters and policy
definitions; the results in `results/` were obtained under them. Section 8 describes how outputs
were versioned. The protocol is shipped as provenance for the recorded experiments; the commands
that recompute the distributed records are in `docs/REPRODUCE.md`.

## 1. External validation package

- An independently written optimized suppression package (original archive `supp_kernel.zip`)
  was used during the research as an external validation reference and for the shared-vector and
  external-kernel comparisons. It is **not redistributed** with this artifact and its
  redistribution terms are unresolved; see `reference/ATTRIBUTION.md`.
- SHA-256 of the archive used: `b52dfe5e16911d8b43690f47eade161f2ca17ec021b103f95f89da7538407719`.
- Contents: a brute-force reference, an optimized kernel, 500 shared cases with vectors, a
  vector checker, tests, a vector generator and a benchmark.
- Shared vectors: 500 cases, 62,904 admissible additions, 47,940 additions with a non-empty
  change, 70 non-regular cases (`m > d+1`). Horizons: `T = 5..300`.
- The brute-force reference is the shared correctness oracle for those vectors; the optimized
  kernel was consulted only after the eventizer implementation here was written and tested.
- Because the package is not distributed, the shared-vector comparison cannot be re-executed
  from this archive. Recorded comparison aggregates remain in
  `results/masking/c10_external_comparison.json` and `results/masking/c6_external_comparison.json`.

## 2. Inputs

Frozen inputs are the six score streams and their configurations:

- SWaT: pointwise max-z, windowed max-z (stride 8, width 64), PCA-SPE.
- WADI: pointwise max-z, windowed max-z (stride 8, width 64), PCA-SPE.
- Nominal and attacked partitions, native episode labels and window mappings as used by the
  TR/coalescing experiments.
- Configurations: `configs/datasets/swat_config_frozen_v7.json`,
  `configs/datasets/wadi_config_frozen_v1_1.json`.
- 48 paired settings: six streams × two candidate domains × four budgets.
- Candidate domains: exhaustive attainable thresholds (including the empty-support
  representative) and the published 5,000-quantile grid (0.05–0.9999).
- Budgets: 0.1, 0.2, 0.5, 1.0 events/hour. Nominal duty cap: 0.25.
- Threshold selection: lowest feasible candidate; feasibility is not assumed monotone.

## 3. Policies and parameters

- Eventizer: `(d, g, m) = (2, 5, 2)`.
- Main experiment: `c = 10`. Boundary experiment: `c = 6`.
- Exploratory sweep: `c in {5, 6, 8, 10, 11, 12, 15}` with the other parameters unchanged.
- Policies:
  - TR: truncate-and-resume, `mu = 1` (every non-empty clipped suffix emitted).
  - Coalescing: join a later interval when its gap from the current alarm is at most `c`.
  - Suppression: emit `I_1`; discard a later interval when its gap from the last emitted alarm is
    at most `c`; a discarded interval does not move the anchor; an emitted interval moves the
    anchor to its right endpoint.
- Units: inclusive endpoints; gap counts positions strictly between intervals; native expansion
  for windowed streams as in the baseline harness.

## 4. Main experiment at c = 10

### 4.1 Independent suppression calibration

Calibrate suppression on all 48 settings with the inputs and rules in §2. Record, per setting:
selected threshold and candidate index, nominal event count and rate, nominal duty, constraint
satisfaction, candidate-domain size, and any missing/infeasible selection. Verify that each
selection is the lowest feasible candidate.

Reproduce the existing TR/coalescing selections before adding suppression; investigate any
discrepancy rather than overwriting it.

### 4.2 Three-policy crossed-threshold evaluation

For each setting, evaluate the 3 × 3 design: each policy at its own threshold and at the other
two policies' thresholds. Across 48 settings this is 432 logical policy–threshold evaluations
before deduplication of identical thresholds; logical identities are retained.

For each evaluation record episode status under overlap, strict post-onset and near-onset
matching, plus alarm count, duty, longest-alarm fraction, and nominal feasibility of the
threshold without recalibrating the evaluated policy. Report pairwise comparisons
TR/coalescing, TR/suppression and coalescing/suppression, separating independent-calibration,
common-threshold and threshold-change effects. Do not claim an additive decomposition. Retain the
18-setting published-aligned subset.

### 4.3 Exhaustive suppression one-addition census

For every suppression-selected attack support, hold the threshold fixed and evaluate every
admissible single addition `p` outside the support. Record per setting:

1. admissible additions and number evaluated;
2. maximum lost score-index coverage;
3. maximum lost native-sample coverage;
4. maximum lost coverage on labelled native attack samples;
5. baseline overlap- and strict-detected episodes;
6. episode–setting evaluations losing detection under at least one addition, by matching rule;
7. maximum number of previously detected episodes lost simultaneously by one addition;
8. witness counts and distinct addition positions;
9. representative reproducible witnesses attaining reported maxima;
10. baseline and representative perturbed workload.

Near-onset masking is supplementary. Keep maximum total native loss separate from maximum
labelled attack-sample loss, and vulnerable evaluations separate from simultaneous episode losses.
No suppression retention certificate is assumed. An exhaustive absence of single-addition losses
at `c = 10` establishes only the single-addition statement, not arbitrary-addition retention.

The distributed census records keep the aggregate and per-setting fields and carry a
`distribution_note`; detailed representative witness records (item 9, positions and alarm lists)
are omitted from the distributed snapshot and can be regenerated with
`experiments/masking/census_suppression.py` by authorized data holders.

### 4.4 Cross-validation

Compare the census with the external optimized census on frozen supports. Where feasible,
cross-check lost and gained score-index sets for every admissible addition in all 48 settings;
independently verify baseline emitted alarms, every reported maximum, every episode-loss witness,
representative zero-loss additions and native expansion. If a complete check is impractical,
document the actual scope; do not describe sampling as exhaustive.

## 5. Boundary experiment at c = 6

Repeat independent calibration and the exhaustive suppression census at `(2,5,2,6)` with the same
48-setting structure and domains. Recalibrate TR and coalescing at `c = 6`; do not reuse `c = 10`
thresholds. The scientific question is whether the theoretical possibility of masking under
suppression manifests on the finite measured streams. Use `c = 5` as an agreement sanity check; a
full census at `c = 5` is not required because the theory gives zero loss.

## 6. Exploratory sweep

Extend the existing sweep to suppression for `c in {5,6,8,10,11,12,15}`, preserving the
20,000-candidate cap for subsampled exhaustive domains and the unchanged quantile grid. Keep
subsampled results distinct from the full-domain `c = 10` and `c = 6` experiments. For each width
report pairwise threshold disagreements, maximum observed masking loss by policy, labelled
attack-coverage loss, episode-loss summaries where computed, evaluated settings/additions, and
calibration/masking cost.

Check the existing TR sweep at `c >= 11`: the stable-TR locality guarantee no longer applies.
Verify whether reported TR maxima are exact or qualify their search scope. The finite sweep
cannot establish horizon-unbounded masking; that follows from the theorem.

## 7. Validation stages

- **V1 — shared vectors:** census against all 500 cases and all 62,904 admissible additions;
  zero mismatches on admissible set, lost and gained score indices; duplicate detection;
  emitted-interval comparison where available. Include the 70 non-regular cases. (Requires the
  external package and vectors, which are not distributed.)
- **V2 — independent tests:** different seeds/configurations; exhaustive small horizons;
  empty/full supports, horizon clipping, minimum-length boundaries, new/extended/merged intervals,
  filtered short blocks, suppression with unchanged anchor, long suppression chains,
  resynchronisation, no-resynchronisation, long alarms becoming suppressed, `c` below/at/above `g`.
  Compare exact emitted intervals and coverage differences, not only maxima.
- **V3 — native and episode metrics:** synthetic labels/window mappings; compare against complete
  recomputation for score/native loss, labelled-attack intersection, overlap/strict/near-onset
  episode losses, and cases where another alarm preserves detection. Check strict ⇒ overlap and
  overlap ⇒ near-onset for detection status.
- **V4 — theory invariants:** `c <= g` agreement; suppression zero loss at `c <= g`; at `c = g+1`
  TR zero loss while suppression can lose; coalescing monotone; stable TR bound. Invariants
  supplement, not replace, brute-force agreement.
- **V5 — performance:** benchmark on representative measured streams; record runtime, memory,
  stage counts, density and propagation lengths. Do not sample the main census for performance.

## 8. Outputs and change control

Measured outputs were recorded per experiment and later consolidated into `results/` by topic,
where they are kept as immutable reference evidence. Existing verified results and frozen inputs
are not overwritten: every script in this artifact takes its output location as a required
argument, so regenerated outputs are written to a directory of the caller's choosing. Any change
to this protocol was recorded as a dated amendment; the frozen values in §§2–3 are not changed
silently.
