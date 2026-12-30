# Attribution and licence notes

- Original artifact implementation and documentation: MIT License (`LICENSE`). Third-party
  components remain subject to their respective rights holders' terms and attribution.
- Upstream learned-detector code (Fung et al., ESORICS 2022) is MIT licensed; its code is not
  redistributed. The licence text is retained in `experiments/learned_detectors/UPSTREAM_LICENSE`.
  Pinned commit: `30d4439b1716596564df27d8045e97e25d38cbd6`.
- `reference/fdi_check.py` is a supplied independent detector-input verifier, preserved as an
  independent reference algorithm.
- `reference/independent_eventizer/` preserves independently written reference implementations
  used as oracles: `theory_checks.py`, `common.py`, `mask_reference.py`. These are intentionally
  separate from the production package.
- `reference/independent_masking_verifier/` preserves independently written masking-census
  oracles and the exhaustive negative-claim scanner; they do not import the production
  implementation for the operation they check.
- An independent optimized suppression package was used during the research for shared-vector
  and external-kernel comparisons. It is **not redistributed** in this public release candidate
  because its redistribution terms are unresolved. Recorded comparison aggregates remain in
  `results/masking/c10_external_comparison.json` and `results/masking/c6_external_comparison.json`
  as provenance; because the package and its shared vectors are not distributed, the
  shared-vector comparison cannot be re-executed from this archive.
- SWaT and WADI datasets are provided by iTrust, Centre for Research in Cyber Security,
  Singapore University of Technology and Design, under their own terms of use; neither the
  datasets nor the derived score arrays are redistributed, and the MIT licence does not grant
  rights over them. Researchers must obtain the datasets through the official iTrust request
  procedure (https://www.sutd.edu.sg/itrust/request-for-datasets/);
  see `docs/DATA.md`.
