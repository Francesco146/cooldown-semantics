#!/usr/bin/env python3
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:  # scikit-learn belongs to the optional scoring extras
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

from cooldown_semantics.detectors.baseline_scores import (
    assess_signature,
    canonical_header,
    pca_spe,
    preflight,
    raw_sha256,
    robust_maxz,
    windowed_max,
)


class ScoreConstructionTests(unittest.TestCase):
    def test_wadi_header_canonicalisation(self):
        self.assertEqual(
            canonical_header(r"\\HOST\LOG_DATA\SUTD_WADI\LOG_DATA\2_LT_001_PV "),
            "2_LT_001_PV",
        )

    def test_robust_maxz_formula(self):
        fit = np.array([[0.0, 10.0], [1.0, 12.0], [2.0, 14.0]])
        part = np.array([[2.0, 10.0]])
        scores, meta = robust_maxz(fit, part)
        expected = max(1 / (1.4826 + 1e-8), 2 / (2.9652 + 1e-8))
        self.assertAlmostEqual(scores[0][0], expected)
        self.assertGreater(meta["min_scale"], 0)

    def test_window_end_indexing(self):
        pointwise = np.arange(20, dtype=float)
        got = windowed_max(pointwise, window=4, stride=3)
        np.testing.assert_array_equal(got, [3.0, 6.0, 9.0, 12.0, 15.0, 18.0])

    @unittest.skipUnless(HAVE_SKLEARN, "scikit-learn (scoring extra) not installed")
    def test_pca_spe_full_is_deterministic(self):
        rng = np.random.default_rng(20261013)
        fit = rng.normal(size=(200, 5))
        part = rng.normal(size=(40, 5))
        left, meta_left = pca_spe(fit, [part], solver="full", variance=0.8)
        right, meta_right = pca_spe(fit, [part], solver="full", variance=0.8)
        np.testing.assert_array_equal(left[0], right[0])
        self.assertEqual(meta_left["n_components"], meta_right["n_components"])

    def test_signature_requires_hash_for_exact(self):
        arr = np.array([1.0, 2.0, 2.0])
        sig = {
            "length": 3,
            "distinct": 2,
            "finite": True,
            "sha256_file": "0" * 64,
            "sha256_raw_c_order": raw_sha256(arr),
        }
        expected = {
            "length": 3,
            "distinct": 2,
            "manifest_sha256_prefix": raw_sha256(arr)[:32],
        }
        self.assertEqual(assess_signature(sig, expected)["status"], "verified_exact")
        expected["manifest_sha256_prefix"] = hashlib.sha256(b"other").hexdigest()[:32]
        self.assertEqual(assess_signature(sig, expected)["status"], "structural_only")

    def test_preflight_reports_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = preflight(Path(tmp), "all")
            self.assertFalse(out["ready"])
            self.assertEqual(len(out["inputs"]), 4)


if __name__ == "__main__":
    unittest.main()
