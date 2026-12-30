# Validation and independent checks

## Dataset-free checks (run by `bash scripts/verify.sh`)

- `tests/unit/test_events.py`: production suppression event census vs full recomputation,
  random cases.
- `tests/unit/test_alarm_changes.py`: removed/added/modified classification and coverage
  algebra vs independent mask reference.
- `tests/unit/test_metrics.py`: metric layer vs per-position independent oracle, synthetic
  phenomena, and (when arrays are supplied) sampled measured supports.
- `tests/unit/test_calibration_sweep.py`: incremental policy-aware sweep vs canonical
  evaluator for three policies and several cooldowns.
- `tests/unit/test_tr_census.py`: TR resynchronising kernel vs canonical `apply_policy`.
- `tests/unit/test_coal_census.py`: coalescing identity, exhaustive small horizons, targeted
  cases, matching rules, native coverage.
- `tests/unit/test_independent_oracles.py`: the independent masking oracles in
  `reference/independent_masking_verifier/` agree with the canonical package (candidate domains
  bitwise, coalescing monotonicity at every admissible position) and reject an injected fault.
- `tests/unit/test_baseline_scores.py`: score-construction unit tests.
- `tests/regression/test_sweep_episode_matching.py`: coverage-preserving strict-credit loss.
- `tests/regression/verify_crossed_aggregates.py`: crossed/equal-threshold, low-duty and
  selective-threshold aggregate consistency.
- `tests/regression/verify_learned_detector_aggregates.py`: architecture-specific learned
  populations and denominators.
- `experiments/sensitivity/validate_periodic_tr.py`: exact TR kernel vs the proof's periodic
  family; legacy one-successor kernel understates it.
- `tests/integration/test_input_contract.py`: input, configuration, metadata, documentation and
  script contract.
- `tests/integration/test_pipeline_synthetic.py`: deterministic small-fixture pipeline across
  eventizer, calibration, metrics, census, coverage and infeasible calibration.
- `tests/regression/test_expected_aggregates.py`: derived aggregates vs recorded expected values.

## Independent implementations preserved

- `reference/independent_eventizer/theory_checks.py`: independent eventizer/policy reference
  and finite exhaustive/witness checks.
- `reference/independent_eventizer/common.py`: independent standard-library eventizer/policies
  used by grouped-addition and counterexample validations.
- `reference/independent_eventizer/mask_reference.py`: position-by-position oracle for native
  coverage and episode rules; tested against the production metric layer.
- `reference/fdi_check.py`: supplied detector-input verifier (unchanged algorithm; explicit
  input paths), plus the extended verifier and support-equality procedure under
  `experiments/realizability/`.
- `experiments/retention/validate_retained_fractions.py`: independent re-implementation for
  retained fractions and native sample unions; it does not import the package's coverage layer.
- `experiments/sensitivity/verify_sweep_tr_certificate.py`: recomputes the recorded expanded
  and suffix-only sweep certificate counts from the sweep calibration, metadata cells, and
  twelve frozen attack score arrays.
- `reference/independent_masking_verifier/`: independently written masking-census oracles.
  `coal_monotone.py` checks exact coverage-inclusion monotonicity at every admissible
  position; `census_contract.py` recomputes the four census objectives per position and
  reconstructs witnesses; `quantile_oracle.py` is a pure-Python candidate-domain oracle
  checked bitwise against NumPy. `negative_scan.py`, `audit_witness.py` and `preflight.py`
  form the exhaustive negative-claim scanner. It pins the full witness-bearing census
  record and the authorized frozen arrays, which are not distributed; its recorded verdict
  is `results/masking/independent_negative_claims.json`.

## Recorded validation evidence

- `results/masking/masking_census_envelope.json`: per-cell TR single-addition census evidence.
- `results/masking/independent_negative_claims.json`: independent exhaustive negative-claim
  verification record (48 cells; no overlap detection loss; windowed native maxima 24).
- `results/masking/c10_census_verification.json`, `c6_census_verification.json`,
  `c10_census_reconciliation.json`, `results/retention/retained_independent_validation.json`,
  `results/validation/periodic_tr_validation.json`, `results/sensitivity/sweep_verification.json`.
- `results/masking/selective_support_vulnerability.json`: selective nominal-support-density
  (<1%) suppression vulnerability (153/204 at `c=10`, 223/301 at `c=6`) and the separate
  attack-side duty-at-most-5% grouping (8/30, 6/35).
- `results/sensitivity/sweep_tr_certificate.json`: expanded Corollary 2 sweep certificate
  (606/606, 606/606, 609/609 at `c=11,12,15`) with suffix-only counts (605/606, 601/606,
  595/609).
- `results/detection/matching_independent_audit.json`: recorded independent matching audit.
- `results/validation/dec2026_claims_verification.json`: crossed and
  equal-selected-threshold recomputation record.

## Scope and limitations of verification

- Finite checks are regression evidence, not proofs of all-horizon statements.
- The local census verifier enumerates all admissible additions through the production kernel,
  rebuilds the admissible set independently, and recomputes all additions that fail the
  start-preserving-growth invariant; additions satisfying the invariant are confirmed on a
  deterministic sample.
- The public census records omit detailed representative witness positions/alarm lists; the
  verifier checks aggregate maxima, vulnerable episode sets, witness counts and simultaneous
  losses where witness detail is unavailable. The full witness-bearing record is not part of
  this release candidate; it can be regenerated from the frozen arrays with
  `experiments/masking/census_suppression.py`.
- The vendored external suppression package that produced the shared-vector/external-kernel
  comparison in the research record is not redistributed because its redistribution terms are
  unresolved. Those recorded comparison outputs remain as provenance; because the package and
  its shared vectors are not distributed, that shared-vector oracle test cannot be re-executed
  from this archive and is not part of the dataset-free suite.
- Frozen-array verification requires authorized local arrays; the public suite audits the
  distributed evidence without recomputing from arrays.
