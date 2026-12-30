# Provenance, attribution, and numerical notes

## Source records and versions

- SWaT/WADI official releases from iTrust/SUTD; digests in `docs/DATA.md`.
- Frozen SWaT configuration `configs/datasets/swat_config_frozen_v7.json`; frozen WADI
  configuration `configs/datasets/wadi_config_frozen_v1_1.json`; empirical artifact contract
  `configs/datasets/expected_empirical_artifacts.json`.
- Baseline score generator: `src/cooldown_semantics/detectors/baseline_scores.py` (canonical
  implementation; identical in behaviour to the recorded generator).
- Eventizer/calibration semantics: `src/cooldown_semantics/eventizer/` and
  `src/cooldown_semantics/calibration/`, preserving inclusive endpoints, gap convention, anchor
  rules, and all evaluated parameters.

## Numerical provenance

- Thresholds, support densities, episode identities, denominators and floating-point values in
  `results/` are the recorded values; only file locations and the omission of detailed witness
  fields differ from the original run records.
- Where an archived record stores the SHA-256 of a distributed input file, the digest was
  recomputed against the distributed file when path and digest metadata were normalised. No
  numerical value in any record changed; only path and digest metadata were normalised.
- In `results/metadata/PRE_SWEEP_FIX_CHECKSUMS.json`, the two calibration entries
  `calibration_c10` and `calibration_c6` were refreshed after the protocol path was normalised.
  Comparing the distributed files with the preserved December 27 candidate tree showed that the
  only difference is the `/protocol` field (`suppression/EXPERIMENTAL_PROTOCOL_v1.md` became
  `configs/experiments/experimental_protocol_v1.md`); all scientific values are unchanged. The
  refreshed SHA-256 values are
  `4551abe78e044b86f3cb536582542324b2ab3e5e92b18719dbd97e03edbbe00f` and
  `6ac24518900cd4562a52e02a78a5a39ee2bc1ae2c9d0c3d0b35e1971b138c519` (previously
  `1d41413251609e7be5ae37b717ccbc92f8a96e7ea4656cb4966e7193c5790be4` and
  `932681222cae5fea2b6f8045d6a9ca43a29d61d9a46d0a165b52cdb3046b6797`).
- Regenerated PCA-SPE arrays can differ at machine precision across numerical stacks; the
  generator reports `structural_only` rather than silently accepting them. The recorded
  reference reproduction and comparison procedure are in `docs/REPRODUCE.md` and
  `results/realizability/numerical_comparison.json`.
- Recorded candidate/language environment and dependency notes are in `docs/ENVIRONMENT.md`.

## Attribution and licences

- Original artifact code and documentation: MIT (`LICENSE`). Third-party components remain
  subject to their respective rights holders' licences and attribution (see
  `reference/ATTRIBUTION.md`). The iTrust datasets and derived score arrays are not covered by
  this licence and are not distributed (`docs/DATA.md`).
- Upstream learned-detector implementation (Fung et al., ESORICS 2022): MIT; not
  redistributed, pinned commit documented in `docs/LEARNED_DETECTORS.md`; licence text in
  `experiments/learned_detectors/UPSTREAM_LICENSE`.
- `reference/fdi_check.py` is a supplied independent verifier; its algorithm is preserved.
- Independent reference implementations (`theory_checks.py`, `common.py`, `mask_reference.py`)
  and their recorded evidence are preserved separately from the production package.
- The independent optimized suppression package used during the research for shared-vector and
  external-kernel comparison is **not redistributed** because its redistribution terms are not
  established. The recorded comparison outputs (`results/masking/c10_external_comparison.json`,
  `c6_external_comparison.json`) are provenance evidence; no public test claims that comparison
  passes here. See `reference/ATTRIBUTION.md`.

## Distributed-evidence and disclosure note

The public release candidate includes derived aggregate/per-setting scientific records and
omits detailed representative witness records for the masking censuses (addition positions and
before/after alarm interval lists), raw datasets, score arrays, learned weights, and
channel-level replacement values. The cooldown-sweep records retain only an attaining addition
index, loss counts and an affected episode identifier. The iTrust SWaT/WADI source datasets and
the derived score arrays cannot be redistributed and are not included. The licence terms of the
datasets do not extend to the derived aggregate records included here.

Path strings recorded in archived result files were normalised to the distributed layout, and
digests stored for distributed inputs were recomputed against the distributed files. The
transformation is metadata-only: every scientific value is unchanged, and every workflow takes
its inputs through explicit command-line arguments.
